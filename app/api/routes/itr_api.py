"""
ITR ONLY -- one call that verifies an Income Tax Return acknowledgement and returns its fields (2026-12-23).

    POST /api/v1/itr/verify-extract     multipart: file=<ITR-V / acknowledgement: PDF, JPG, PNG or WEBP>
    GET  /api/v1/itr/health             OCR engine ready? the flags in force (no token needed, no document data)

The same shape and rules as POST /api/v1/pan/verify-extract, over the ITR reader LOS already uses
(app/agents/financial -> app/agents/itr): one read, verification first, fields only when the return passes.

    status   VERIFIED      acknowledgement number, PAN, name, year and income read; the tax figures add up -> fields
             REVIEW        an ITR, but something needs a person: a value not read, figures that differ (fields withheld)
             REJECTED      not an ITR, unreadable, or a value no genuine return can carry (fields withheld)
             NOT_VERIFIED  ITR_API_VERIFY=false: the verdict is not applied; fields returned as read

ONE CORE, THREE DOORS, as the PAN: itr_verify_extract_bytes() is used by this HTTP route, the MCP tool
`itr.verify_extract` (app/mcp/server.py) and the orchestration agent `itr_agent` (app/orchestration/registry.py) -- the
same verify-first rule and the same flags everywhere.

The API says whether the document is readable and consistent. It does not ask the Income Tax portal whether the return
was filed, and it does not detect a well-made forgery.

SERVER FLAGS (environment, read per request; .env.example):
    ITR_API_VERIFY           true   verification gates the fields
    ITR_API_EXTRACT          true   false = verdict only, no fields for anyone
    ITR_API_AUTH             true   false = no token asked -- honoured ONLY when ENVIRONMENT is not production
    ITR_API_MAX_CONCURRENT   2      ITR reads at the same time (more wait up to 20 s, then 503 BUSY + Retry-After)
    ITR_API_TIMEOUT_S        120    a read that takes longer -> 504 TIMEOUT (a scanned bundle is several OCR pages)
    ITR_API_RATE_PER_MIN     60     requests per caller per minute (0 = off; then 429 RATE_LIMITED)

Every answer carries request_id (header X-Request-ID); a caller's own X-Request-ID is echoed as client_request_id. One
audit line per request -- never a name, a PAN, an amount or the document.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import logging
import re
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, Security, UploadFile
from fastapi.security import HTTPAuthorizationCredentials

from app.api.routes.pan_api import _flag, _number, _open_pdf, _production
from app.observability.doc_timing import note_stages, timed_route
from app.security.access import require_any_scope
from app.security.auth import bearer_scheme, require_jwt

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/itr", tags=["ITR"], route_class=timed_route("ITR"))
_SCOPES = require_any_scope("itr:verify", "documents:write", "upload_document", write=True)

MAX_UPLOAD_BYTES = 40 * 1024 * 1024          # as /financial/*: a scanned bundle is larger than an ID card
MAX_PDF_PAGES = 60                           # a real bundle has up to 10; a book is not a return
_QUEUE_WAIT_S = 20.0
_CACHE_SECONDS = 300.0                       # same file + caller + options answered from memory (tests set 0)
_CACHE_ENTRIES = 128
_CLIENT_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")

_FIELDS = ("acknowledgement_number", "pan_number", "name", "assessment_year", "form_number", "filing_date",
           "filed_under_section", "status_of_taxpayer", "total_income", "current_year_business_loss",
           "net_tax_payable", "total_tax_and_interest_payable", "taxes_paid", "tax_payable_or_refundable")
_REQUIRED = {"acknowledgement_number": "ACKNOWLEDGEMENT_NUMBER_NOT_FOUND", "pan_number": "PAN_NOT_FOUND",
             "name": "NAME_NOT_FOUND", "assessment_year": "ASSESSMENT_YEAR_NOT_FOUND",
             "total_income": "TOTAL_INCOME_NOT_FOUND"}
#: the reader's own findings (financial/agent.py _itr_sanity, _other_pans) -> a stable code
_FINDINGS = (("is not a valid assessment year", "ASSESSMENT_YEAR_INVALID"),
             ("has not begun", "ASSESSMENT_YEAR_IN_FUTURE"),
             ("is after today", "FILING_DATE_IN_FUTURE"),
             ("before assessment year", "FILING_DATE_BEFORE_ASSESSMENT_YEAR"),
             ("digits, not 15", "ACKNOWLEDGEMENT_NUMBER_NOT_15_DIGITS"),
             ("other PAN(s)", "ANOTHER_PAN_IN_DOCUMENT"))
_MESSAGES = {
    "NOT_AN_ITR": "This is not an Income Tax Return acknowledgement: upload the ITR-V / acknowledgement page.",
    "DOCUMENT_UNREADABLE": "The document could not be read: upload the original PDF or a clear scan of the whole page.",
    "OCR_UNAVAILABLE": "Scanned ITRs cannot be read on this server right now; upload the original PDF.",
    "TAX_FIGURES_MISMATCH": "The tax figures on the acknowledgement do not add up; a person must check the document.",
    "ANOTHER_PAN_IN_DOCUMENT": "The document carries more than one PAN; a person must check the pages.",
}


def auth_required() -> bool:
    """ITR_API_AUTH=false switches the token check off -- never in production (then it stays on, and is logged)."""
    if _flag("ITR_API_AUTH", True):
        return True
    if _production():
        logger.warning("ITR_API_AUTH=false ignored: ENVIRONMENT is production, the ITR API keeps its token check")
        return True
    return False


def _caller(credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme)) -> dict:
    if not auth_required():
        return {"sub": "itr-api-auth-off"}
    return _SCOPES(require_jwt(credentials))


def _refuse(http: int, code: str, message: str, request_id: str, retry_after: int | None = None) -> HTTPException:
    headers = {"X-Request-ID": request_id, **({"Retry-After": str(retry_after)} if retry_after else {})}
    return HTTPException(http, detail={"code": code, "request_id": request_id, "message": message}, headers=headers)


# ---------------------------------------------------------------------------------------------------------------------
# load control and the short memory of answers
# ---------------------------------------------------------------------------------------------------------------------

_SLOTS: dict[int, asyncio.Semaphore] = {}
_RATE: dict[str, list[float]] = {}
_RATE_LOCK = threading.Lock()
_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _slots() -> asyncio.Semaphore:
    size = int(_number("ITR_API_MAX_CONCURRENT", 2, 1))
    if size not in _SLOTS:
        _SLOTS.clear()
        _SLOTS[size] = asyncio.Semaphore(size)
    return _SLOTS[size]


def _rate_limited(subject: str) -> bool:
    limit = int(_number("ITR_API_RATE_PER_MIN", 60, 0))
    if limit <= 0:
        return False
    now = time.monotonic()
    with _RATE_LOCK:
        recent = [t for t in _RATE.get(subject, []) if now - t < 60.0]
        blocked = len(recent) >= limit
        if not blocked:
            recent.append(now)
        _RATE[subject] = recent
        if len(_RATE) > 10_000:
            for key in [k for k, v in _RATE.items() if not v or now - v[-1] >= 60.0]:
                _RATE.pop(key, None)
    return blocked


def _cache_key(subject: str, data: bytes, *options: Any) -> str | None:
    if _CACHE_SECONDS <= 0:
        return None
    return hashlib.sha256(subject.encode() + b"\0" + data + b"\0" + repr(options).encode()).hexdigest()


def _cache_get(key: str | None) -> dict | None:
    if key is None:
        return None
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if not hit or time.monotonic() - hit[0] > _CACHE_SECONDS:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        return copy.deepcopy(hit[1])


def _cache_put(key: str | None, body: dict) -> None:
    if key is None:
        return
    now = time.monotonic()
    with _CACHE_LOCK:
        for old in [k for k, v in _CACHE.items() if now - v[0] > _CACHE_SECONDS]:
            _CACHE.pop(old, None)                      # personal data is not kept past its few minutes
        _CACHE[key] = (now, copy.deepcopy(body))
        while len(_CACHE) > _CACHE_ENTRIES:
            _CACHE.popitem(last=False)


def _audit(request_id: str, subject: str, status: str, reasons: list, started: float, cached: bool) -> None:
    logger.info("itr_api request_id=%s caller=%s status=%s reasons=%s ms=%d cached=%s", request_id, subject[:64],
                status, ",".join(str(r) for r in reasons)[:200], int((time.perf_counter() - started) * 1000), cached)


# ---------------------------------------------------------------------------------------------------------------------
# the file
# ---------------------------------------------------------------------------------------------------------------------

def _usable_file(data: bytes, filename: str, password: str | None, request_id: str) -> tuple[bytes, str]:
    """(bytes, suffix) the reader may open, or a coded refusal. The suffix follows the CONTENT, not the name."""
    from app.security import upload_gate

    try:
        data = _open_pdf(data, password, request_id)
    except HTTPException as exc:                        # the PAN route's codes; its message speaks of an e-PAN
        code = exc.detail.get("code") if isinstance(exc.detail, dict) else ""
        message = ("The PDF password is not correct." if code == "PDF_PASSWORD_WRONG" else
                   "This PDF is password-protected. Send its password in `password` (an ITR-V's is the PAN in small "
                   "letters followed by the date of birth, DDMMYYYY) or upload an unprotected copy.")
        raise _refuse(exc.status_code, code or "PDF_PASSWORD_REQUIRED", message, request_id) from None
    gate = upload_gate.check(data, filename, limit=MAX_UPLOAD_BYTES, identity=True)
    if not gate.allowed:
        http = 415 if gate.code in {"UNSUPPORTED_FILE_TYPE", "FILE_SIGNATURE_MISMATCH"} else 422
        raise _refuse(http, gate.code, gate.message, request_id)
    unreadable = _refuse(422, "UNREADABLE_FILE", "The file could not be opened; upload the original PDF or a clear "
                                                 "photo.", request_id)
    if data[:1024].find(b"%PDF-") != -1:
        import pymupdf

        try:
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                pages = doc.page_count
        except Exception:  # noqa: BLE001 - any parser error is the same answer
            raise unreadable from None
        if pages < 1:
            raise unreadable
        if pages > MAX_PDF_PAGES:
            raise _refuse(422, "TOO_MANY_PAGES", f"The PDF has {pages} pages; the most accepted is {MAX_PDF_PAGES}.",
                          request_id)
        return data, ".pdf"
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            kind = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(str(image.format))
            image.load()
    except Exception:  # noqa: BLE001
        raise unreadable from None
    if kind is None:
        raise _refuse(415, "UNSUPPORTED_FILE_TYPE", "Upload a PDF, JPG, PNG or WEBP.", request_id)
    return data, kind


def _read_itr(data: bytes, suffix: str) -> tuple[Any, bool]:
    """BLOCKING (OCR thread): (the financial agent's ITR result, whether the page shows an ITR at all). The temporary
    copy is deleted here, so it goes away even when the caller stopped waiting."""
    from app.agents.financial import process_financial_document
    from app.agents.financial.agent import _FIRST_PAGE_RAW, _scanned_itr
    from app.agents.financial.schemas import FinancialDocumentType, FinancialStatus

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(data)
    path = handle.name
    try:
        result = process_financial_document(path, FinancialDocumentType.ITR)
        detail = result.detail or {}
        shows_itr = (result.document_type is FinancialDocumentType.ITR
                     and result.status is not FinancialStatus.UNSUPPORTED)
        if (shows_itr and result.status is not FinancialStatus.FAILED and detail.get("source_kind") == "SCANNED"
                and not detail.get("acknowledgement_number") and not detail.get("form_number")):
            # A SCAN IS NOT JUDGED BY ITS TITLE in the reader: a scanned Form 16 or salary slip came back as a poorly
            # read ITR. With neither an acknowledgement number nor a form number, its first page must look like one.
            shows_itr = _scanned_itr(path)
        return result, shows_itr
    finally:
        _FIRST_PAGE_RAW.pop(path, None)
        Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# the verdict
# ---------------------------------------------------------------------------------------------------------------------

def _as_date(value: Any) -> date | None:
    try:
        return value if isinstance(value, date) else date.fromisoformat(str(value))
    except ValueError:
        return None


def _judge(result: Any, shows_itr: bool) -> tuple[str, list[str], dict[str, Any], dict[str, str]]:
    """(status, reason codes, fields, checks). The reader's `verified` decides VERIFIED; this names every reason and
    never turns an unread value into a failure."""
    from app.agents.financial.agent import _itr_sanity
    from app.agents.financial.schemas import FinancialStatus

    if result.status is FinancialStatus.REQUIRES_OCR:
        return "REVIEW", ["OCR_UNAVAILABLE"], {}, {"document_is_itr": "NOT_CHECKED"}
    if result.status is FinancialStatus.FAILED:
        return "REJECTED", ["DOCUMENT_UNREADABLE", "RETAKE_REQUIRED"], {}, {"document_readable": "FAIL"}
    if not shows_itr:
        return "REJECTED", ["NOT_AN_ITR"], {}, {"document_readable": "PASS", "document_is_itr": "FAIL"}

    detail = result.detail or {}
    values = {**{name: detail.get(name) for name in _FIELDS}, "pan_number": result.pan, "name": result.name}
    missing = [code for name, code in _REQUIRED.items() if values.get(name) in (None, "")]
    impossible, doubtful = _itr_sanity(SimpleNamespace(
        assessment_year=values["assessment_year"], filing_date=_as_date(values["filing_date"]),
        acknowledgement_number=values["acknowledgement_number"]))
    found = " | ".join([*impossible, *doubtful, str(result.verification_note or "")])
    findings = [code for text, code in _FINDINGS if text in found]
    figures = str(detail.get("reconciliation") or "NOT_ATTEMPTED")
    arithmetic = {"RECONCILED": [], "MISMATCH": ["TAX_FIGURES_MISMATCH"]}.get(figures, ["TAX_FIGURES_NOT_READ"])
    reasons = findings + missing + arithmetic

    if result.verified is False or impossible:
        status = "REJECTED"
    elif result.verified is True and not reasons:
        status = "VERIFIED"
    else:
        status, reasons = "REVIEW", reasons or ["MANUAL_REVIEW"]
    bad_year = {"ASSESSMENT_YEAR_INVALID", "ASSESSMENT_YEAR_IN_FUTURE"} & set(findings)
    bad_date = {"FILING_DATE_IN_FUTURE", "FILING_DATE_BEFORE_ASSESSMENT_YEAR"} & set(findings)
    read = lambda name: "PASS" if values.get(name) not in (None, "") else "REVIEW"  # noqa: E731
    checks = {
        "document_readable": "PASS", "document_is_itr": "PASS",
        "acknowledgement_number": "REVIEW" if "ACKNOWLEDGEMENT_NUMBER_NOT_15_DIGITS" in findings
        else read("acknowledgement_number"),
        "pan_number": read("pan_number"), "name": read("name"), "total_income": read("total_income"),
        "assessment_year": "FAIL" if bad_year else read("assessment_year"),
        "filing_date": "FAIL" if bad_date else ("PASS" if values.get("filing_date") else "NOT_CHECKED"),
        "tax_figures_add_up": {"RECONCILED": "PASS", "MISMATCH": "REVIEW"}.get(figures, "NOT_CHECKED"),
        "single_pan": "REVIEW" if "ANOTHER_PAN_IN_DOCUMENT" in findings else "PASS",
    }
    return status, reasons, values, checks


async def itr_verify_extract_bytes(data: bytes, filename: str = "itr.pdf", *, extract: bool = True,
                                   include_checks: bool = True, mask: bool = False, subject: str = "internal",
                                   request_id: str | None = None,
                                   password: str | None = None) -> tuple[dict[str, Any], bool]:
    """THE ONE CORE: verify first, fields only behind a pass, the server flags applied. Returns (answer, cached);
    raises HTTPException with a coded detail for a refusal."""
    from app.agents.document_agent.ocr import run_ocr

    request_id = request_id or f"itr_{uuid.uuid4().hex}"
    if not data:
        raise _refuse(400, "EMPTY_FILE", "The uploaded file is empty.", request_id)
    if len(data) > MAX_UPLOAD_BYTES:
        raise _refuse(413, "FILE_TOO_LARGE", f"Maximum {MAX_UPLOAD_BYTES // 2**20} MB.", request_id)
    verify_on = _flag("ITR_API_VERIFY", True)
    extract_on = _flag("ITR_API_EXTRACT", True) and extract
    data, suffix = await asyncio.to_thread(_usable_file, data, filename or "itr.pdf", password, request_id)
    key = _cache_key(subject, data, extract_on, include_checks, mask, verify_on)
    hit = _cache_get(key)
    if hit is not None:
        hit.update(request_id=request_id, cached=True)
        return hit, True

    slots = _slots()
    try:
        await asyncio.wait_for(slots.acquire(), timeout=_QUEUE_WAIT_S)
    except asyncio.TimeoutError:
        raise _refuse(503, "BUSY", "The ITR service is busy; retry in a few seconds.", request_id, 5) from None
    started = time.perf_counter()
    # THE SLOT BELONGS TO THE READ, NOT TO THE CALLER: an OCR thread cannot be stopped, so after a timeout (or a caller
    # that hung up) the slot is freed when the read really ends -- else timeouts would let more and more reads pile up
    work = asyncio.ensure_future(run_ocr(_read_itr, data, suffix))

    def _ended(done: "asyncio.Future") -> None:
        slots.release()
        if not done.cancelled():
            done.exception()                                   # looked at, so asyncio does not log the document's trace
    work.add_done_callback(_ended)
    try:
        result, shows_itr = await asyncio.wait_for(asyncio.shield(work), timeout=_number("ITR_API_TIMEOUT_S", 120, 1))
    except asyncio.TimeoutError:
        raise _refuse(504, "TIMEOUT", "The ITR could not be read in time; upload the original PDF or only the "
                                      "acknowledgement page.", request_id) from None

    note_stages({"read_ms": getattr(result, "processing_ms", None) or 0.0})
    verdict, reasons, values, checks = _judge(result, shows_itr)
    status = "NOT_VERIFIED" if (not verify_on and values) else verdict
    fields = None
    if values and extract_on and status in ("VERIFIED", "NOT_VERIFIED"):
        fields = {name: values.get(name) for name in _FIELDS}
        if mask:
            from app.api.doc_flags import mask_fields

            fields = mask_fields(fields)
    message = next((_MESSAGES[r] for r in reasons if r in _MESSAGES), None) if verify_on else None
    body: dict[str, Any] = {
        **({"message": message} if message else {}),
        "request_id": request_id,
        "status": status,
        "document_type": "ITR" if values else "UNKNOWN",
        "fields": fields,
        "reason_codes": reasons if (verify_on or not values) else [],
        "checks": checks if (include_checks and verify_on) else {},
        "source": (result.detail or {}).get("source_kind") if values else None,       # DIGITAL (text) | SCANNED (OCR)
        "time_ms": round((time.perf_counter() - started) * 1000, 1),
        "options": {"extract": extract_on, "include_checks": include_checks, "mask": mask, "verify": verify_on,
                    "auth": auth_required()},
    }
    try:
        from app.core import extraction_confidence

        name = extraction_confidence.Signal(present=bool(values.get("name")))
        body["confidence"] = extraction_confidence.confidence("ITR", status=verdict, name=name, checks=checks,
                                                              reasons=reasons)
    except Exception:  # noqa: BLE001 - an explanation only; the verdict stands without it
        logger.debug("ITR confidence block unavailable", exc_info=True)
    body["cached"] = False
    _cache_put(key, body)
    return body, False


async def itr_verify_extract_audited(data: bytes, filename: str, *, subject: str, request_id: str | None = None,
                                     extract: bool = True, mask: bool = False,
                                     password: str | None = None) -> dict[str, Any]:
    """The core for the IN-PROCESS doors (orchestrator, MCP): the same answer as HTTP and the same audit line; a refusal
    is raised as the HTTPException the core gave. No rate limit: these callers are the LOS itself, not the internet."""
    request_id = request_id or f"itr_{uuid.uuid4().hex}"
    started = time.perf_counter()
    try:
        body, cached = await itr_verify_extract_bytes(data, filename, extract=extract, mask=mask, subject=subject,
                                                      request_id=request_id, password=password)
    except HTTPException as exc:
        code = exc.detail.get("code") if isinstance(exc.detail, dict) else str(exc.detail)
        _audit(request_id, subject, f"HTTP_{exc.status_code}", [code], started, False)
        raise
    except Exception as exc:
        _audit(request_id, subject, "HTTP_500", ["INTERNAL_ERROR"], started, False)
        logger.error("itr core failed request_id=%s type=%s", request_id, type(exc).__name__,
                     exc_info=not _production())
        raise
    _audit(request_id, subject, body["status"], body["reason_codes"], started, cached)
    return body


@router.get("/health", summary="ITR API readiness (no token, no document data)")
def itr_health() -> dict[str, Any]:
    ready = False
    try:
        from app.agents.document_agent.ocr import get_engine
        from app.agents.itr.extract import ocr_enabled

        ready = bool(ocr_enabled()) and get_engine() is not None
    except Exception:  # noqa: BLE001 - reported as not ready, never raised
        ready = False
    return {"status": "ok" if ready else "degraded", "ocr_ready": ready,
            "flags": {"verify": _flag("ITR_API_VERIFY", True), "extract": _flag("ITR_API_EXTRACT", True),
                      "auth": auth_required(), "max_concurrent": int(_number("ITR_API_MAX_CONCURRENT", 2, 1)),
                      "timeout_s": int(_number("ITR_API_TIMEOUT_S", 120, 1)),
                      "rate_per_min": int(_number("ITR_API_RATE_PER_MIN", 60, 0))}}


@router.post("/verify-extract", summary="Verify an ITR acknowledgement and extract its fields (one call)")
async def verify_extract_itr(request: Request, response: Response,
                             file: UploadFile = File(..., description="ITR-V / acknowledgement: PDF, JPG, PNG, WEBP"),
                             extract: bool = Form(True, description="false = verdict only, no fields"),
                             include_checks: bool = Form(True, description="false = leave out the checks"),
                             mask: bool = Form(False, description="Mask the PAN, name and other personal values"),
                             password: str | None = Form(None, description="Password of a protected PDF (an ITR-V's is "
                                                                           "the PAN in small letters + date of birth "
                                                                           "DDMMYYYY)"),
                             claims: dict = Depends(_caller)) -> dict[str, Any]:
    started = time.perf_counter()
    request_id = f"itr_{uuid.uuid4().hex}"
    response.headers["X-Request-ID"] = request_id
    client_id = (request.headers.get("x-request-id") or "").strip()
    client_id = client_id if _CLIENT_ID.match(client_id) else ""
    if client_id:
        response.headers["X-Client-Request-ID"] = client_id
    subject = str((claims or {}).get("sub") or "anonymous")
    try:
        if _rate_limited(subject):
            raise _refuse(429, "RATE_LIMITED", "Too many ITR requests; retry in a minute.", request_id, 60)
        chunks, size = [], 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise _refuse(413, "FILE_TOO_LARGE", f"Maximum {MAX_UPLOAD_BYTES // 2**20} MB.", request_id)
            chunks.append(chunk)
        body, cached = await itr_verify_extract_bytes(
            b"".join(chunks), file.filename or "itr.pdf", extract=extract, include_checks=include_checks, mask=mask,
            subject=subject, request_id=request_id, password=password)
    except HTTPException as exc:
        code = exc.detail.get("code") if isinstance(exc.detail, dict) else str(exc.detail)
        _audit(request_id, subject, f"HTTP_{exc.status_code}", [code], started, False)
        raise
    except Exception as exc:  # noqa: BLE001 - never internals to the caller; the type only in the log (no document text)
        logger.error("itr_api unexpected failure request_id=%s type=%s", request_id, type(exc).__name__,
                     exc_info=not _production())
        _audit(request_id, subject, "HTTP_500", ["INTERNAL_ERROR"], started, False)
        raise _refuse(500, "INTERNAL_ERROR", "The ITR could not be processed; retry, or contact support with this "
                                             "request_id.", request_id) from None
    if client_id:
        body["client_request_id"] = client_id
    _audit(request_id, subject, body["status"], body["reason_codes"], started, cached)
    return body


__all__ = ["router", "auth_required", "itr_health", "itr_verify_extract_bytes", "itr_verify_extract_audited"]
