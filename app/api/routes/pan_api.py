"""
PAN ONLY -- one call that verifies a PAN card and returns its fields (2026-10-16; flags + load control 2026-12-22).

    POST /api/v1/pan/verify-extract     multipart: file=<PAN image or PDF>

For a partner who should be able to read PANs and nothing else: the document type is fixed to PAN (a licence, a
voter ID or anything else is REJECTED as the wrong document), and the route accepts the narrow scope `pan:verify`
so that partner's token opens no other API. It is a thin front over the same engine as /api/v1/document-agent
(operation EXTRACT, expected_type PAN): one OCR read, verification first, fields only when the PAN passes.

    status   VERIFIED      the card is a readable PAN, the number is well-formed, the checks passed -> fields returned
             REVIEW        readable but something needs a person (fields withheld)
             REJECTED      not a PAN, or a check failed (fields withheld)
             NOT_VERIFIED  PAN_API_VERIFY=false: the verdict is not applied; fields returned as read

SERVER FLAGS (environment, read per request; .env.example) -- only what changes behaviour in production:
    PAN_API_VERIFY           true   verification gates the fields (VERIFIED -> fields; anything else -> none)
    PAN_API_EXTRACT          true   false = verdict only, no fields for anyone
    PAN_API_AUTH             true   false = no token asked -- honoured ONLY when ENVIRONMENT is not production
    PAN_API_MAX_CONCURRENT   4      PAN reads at the same time (more wait up to 20 s, then 503 BUSY + Retry-After)
    PAN_API_TIMEOUT_S        60     a read that takes longer -> 504 TIMEOUT
    PAN_API_RATE_PER_MIN     60     requests per caller per minute (0 = off) -> 429 RATE_LIMITED + Retry-After
Fixed (not flags): the same file from the same caller with the same options within 5 minutes is answered from
memory without a second OCR (at most 256 answers, memory only, never disk).

ONE CORE, THREE DOORS: pan_verify_extract_bytes() is used by this HTTP route, the MCP tool `pan.verify_extract`
(app/mcp/server.py) and the orchestration agent `pan_agent` (app/orchestration/registry.py) -- the same verify-first
rule and the same flags everywhere.

PRODUCTION BEHAVIOUR: every answer carries request_id (header X-Request-ID); a caller's own X-Request-ID is echoed as
client_request_id; an unexpected failure is a 500 INTERNAL_ERROR with the request_id and no internals; one audit line
per request (request_id, caller, status, reasons, ms, cached) -- never a name, a PAN number or the image.
    GET  /api/v1/pan/health     OCR engine ready? the flags in force (no token needed, no document data)
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, Security, UploadFile
from fastapi.security import HTTPAuthorizationCredentials

from app.observability.doc_timing import note_stages, timed_route
from app.security.access import require_any_scope
from app.security.auth import bearer_scheme, require_jwt

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/pan", tags=["PAN"], route_class=timed_route("PAN"))
_SCOPES = require_any_scope("pan:verify", "documents:write", "upload_document", write=True)
_FIELDS = ("pan_number", "name", "father_name", "date_of_birth")
_STATUS = {"SUCCESS": "VERIFIED", "REVIEW": "REVIEW", "REJECTED": "REJECTED", "FAILED": "REJECTED"}
_UNREADABLE_FILE = {"PDF_PROCESSING_ERROR", "PDF_RENDER_FAILED", "IMAGE_DECODE_FAILED", "FILE_READ_FAILED"}
_CHECK_REASON = {"signature_not_blank": "SIGNATURE_MISSING", "photo_present": "PHOTO_MISSING",
                 "face_present": "PHOTO_MISSING"}
_SMALL_SIDE_PX = 500
_PRODUCTION = {"production", "prod"}
_QUEUE_WAIT_S = 20.0          # wait for a free slot, then 503 BUSY
_CACHE_SECONDS = 300.0        # same file + caller + options answered from memory (0 disables; tests set it)
_CACHE_ENTRIES = 256


# ---------------------------------------------------------------------------------------------------------------------
# flags (environment, read per request)
# ---------------------------------------------------------------------------------------------------------------------

def _flag(name: str, default: bool = True) -> bool:
    value = (os.getenv(name) or "").strip().lower()
    if not value:
        return default
    return value not in {"0", "false", "no", "off"}


def _number(name: str, default: float, low: float) -> float:
    try:
        return max(low, float((os.getenv(name) or "").strip() or default))
    except ValueError:
        return default


def _production() -> bool:
    return (os.getenv("ENVIRONMENT") or "").strip().lower() in _PRODUCTION


def auth_required() -> bool:
    """PAN_API_AUTH=false switches the token check off -- never in production (then it stays on, and is logged)."""
    if _flag("PAN_API_AUTH", True):
        return True
    if _production():
        logger.warning("PAN_API_AUTH=false ignored: ENVIRONMENT is production, the PAN API keeps its token check")
        return True
    return False


def _caller(credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme)) -> dict:
    """The token check (a valid JWT with a PAN scope -- exactly as before) unless PAN_API_AUTH turns it off outside
    production."""
    if not auth_required():
        return {"sub": "pan-api-auth-off"}
    return _SCOPES(require_jwt(credentials))


# ---------------------------------------------------------------------------------------------------------------------
# load control: a bounded number of reads at once, a bounded wait, a bounded read
# ---------------------------------------------------------------------------------------------------------------------

_SLOTS: dict[int, asyncio.Semaphore] = {}


def _slots() -> asyncio.Semaphore:
    size = int(_number("PAN_API_MAX_CONCURRENT", 4, 1))
    if size not in _SLOTS:
        _SLOTS.clear()
        _SLOTS[size] = asyncio.Semaphore(size)
    return _SLOTS[size]


_RATE: dict[str, list[float]] = {}
_RATE_LOCK = threading.Lock()


def _rate_limited(subject: str) -> bool:
    """True when this caller has used PAN_API_RATE_PER_MIN requests in the last 60 s (a sliding window, in memory)."""
    limit = int(_number("PAN_API_RATE_PER_MIN", 60, 0))
    if limit <= 0:
        return False
    now = time.monotonic()
    with _RATE_LOCK:
        recent = [t for t in _RATE.get(subject, []) if now - t < 60.0]
        if len(recent) >= limit:
            _RATE[subject] = recent
            return True
        recent.append(now)
        _RATE[subject] = recent
        if len(_RATE) > 10_000:                       # a bounded table: drop callers idle for a minute
            for key in [k for k, v in _RATE.items() if not v or now - v[-1] >= 60.0]:
                _RATE.pop(key, None)
    return False


_CACHE: "OrderedDict[str, tuple[float, dict]]" = OrderedDict()
_CACHE_LOCK = threading.Lock()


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
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), copy.deepcopy(body))
        while len(_CACHE) > _CACHE_ENTRIES:
            _CACHE.popitem(last=False)


_CLIENT_ID = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def _audit(request_id: str, subject: str, status: str, reasons: list, started: float, cached: bool) -> None:
    """One line per request -- never a name, a PAN number or the image."""
    logger.info("pan_api request_id=%s caller=%s status=%s reasons=%s ms=%d cached=%s", request_id, subject[:64],
                status, ",".join(str(r) for r in reasons)[:200], int((time.perf_counter() - started) * 1000), cached)


async def pan_verify_extract_audited(data: bytes, filename: str, *, subject: str, request_id: str | None = None,
                                     extract: bool = True, mask: bool = False,
                                     password: str | None = None) -> dict[str, Any]:
    """The core for the IN-PROCESS doors (orchestrator, MCP): the same answer as HTTP and the same audit line; a
    refusal is raised as the HTTPException the core gave (each door maps it). No rate limit here: these callers are
    the LOS itself, not the internet."""
    request_id = request_id or f"pan_{uuid.uuid4().hex}"
    started = time.perf_counter()
    try:
        body, cached = await pan_verify_extract_bytes(data, filename, extract=extract, mask=mask, subject=subject,
                                                      request_id=request_id, password=password)
    except HTTPException as exc:
        code = exc.detail.get("code") if isinstance(exc.detail, dict) else str(exc.detail)
        _audit(request_id, subject, f"HTTP_{exc.status_code}", [code], started, False)
        raise
    except Exception:
        _audit(request_id, subject, "HTTP_500", ["INTERNAL_ERROR"], started, False)
        logger.exception("pan core failed request_id=%s", request_id)
        raise
    _audit(request_id, subject, body.get("status", ""), body.get("reason_codes") or [], started, cached)
    return body


async def pan_engine_envelope(data: bytes, filename: str, *, request_id: str, operation: str = "EXTRACT",
                              include_detail: bool = False, include_signals: bool = True) -> dict[str, Any]:
    """FOR THE LOS FLOW (pan_agent, envelope mode): the Document Agent envelope LOS's KYC and readiness read, with the
    PAN core's decisions applied -- a multi-page PDF's quick look and page choice, a PAN plus another document in one
    file in REVIEW (MULTIPLE_DOCUMENTS_IN_IMAGE, nothing extracted). The same slots and timeout as every other door.
    Raises HTTPException (busy / timeout / unusable file) like the core."""
    if not data:
        raise HTTPException(400, detail={"code": "EMPTY_FILE", "request_id": request_id,
                                         "message": "The uploaded file is empty."})
    slots = _slots()
    try:
        await asyncio.wait_for(slots.acquire(), timeout=_QUEUE_WAIT_S)
    except asyncio.TimeoutError:
        raise HTTPException(503, detail={"code": "BUSY", "request_id": request_id,
                                         "message": "The PAN service is busy; retry in a few seconds."})
    started = time.perf_counter()
    try:
        out, other_document = await asyncio.wait_for(
            _pan_read(data, filename or "pan.jpg", request_id, operation=operation,
                      include_detail=include_detail, include_signals=include_signals),
            timeout=_number("PAN_API_TIMEOUT_S", 60, 1) + 5)
    except asyncio.TimeoutError:
        raise HTTPException(504, detail={"code": "TIMEOUT", "request_id": request_id,
                                         "message": "The PAN could not be read in time; retry with a clearer photo."})
    finally:
        slots.release()
    if other_document and (out.get("document") or {}).get("type") == "PAN" and out.get("status") != "REJECTED":
        out = _decided(_two_documents(), "PAN", "MULTIPLE_DOCUMENTS_IN_IMAGE",
                       "The file holds more than one document: upload the PAN card alone.", request_id)
    codes = (out.get("verification") or {}).get("reason_codes") or []
    _audit(request_id, "los", str(out.get("status") or ""), list(codes), started, False)
    return out


@router.get("/health", summary="PAN API readiness (no token, no document data)")
def pan_health() -> dict[str, Any]:
    ready = False
    try:
        from app.agents.document_agent.ocr import get_engine

        ready = get_engine() is not None
    except Exception:  # noqa: BLE001 - reported as not ready, never raised
        ready = False
    return {"status": "ok" if ready else "degraded", "ocr_ready": ready,
            "flags": {"verify": _flag("PAN_API_VERIFY", True), "extract": _flag("PAN_API_EXTRACT", True),
                      "auth": auth_required(), "max_concurrent": int(_number("PAN_API_MAX_CONCURRENT", 4, 1)),
                      "timeout_s": int(_number("PAN_API_TIMEOUT_S", 60, 1)),
                      "rate_per_min": int(_number("PAN_API_RATE_PER_MIN", 60, 0))}}


def _another_document(out: dict) -> bool:
    """A read page that is a DIFFERENT document (an Aadhaar, a DL...): the engine says DOCUMENT_TYPE_MISMATCH. A cover
    letter or a blank page says DOC_CLASS_UNRECOGNISED / RETAKE_REQUIRED instead -- skipped, not a second document."""
    if (out.get("document") or {}).get("type") == "PAN":
        return False
    return "DOCUMENT_TYPE_MISMATCH" in ((out.get("verification") or {}).get("reason_codes") or [])


_PDF_PAGES = 5               # a multi-page PDF: pages read to find the PAN when the whole file is not one


def _open_pdf(data: bytes, password: str | None, request_id: str) -> bytes:
    """A password-protected PDF opened in memory (its unprotected copy is returned and checked like any upload); any
    other file is returned as it came. The password is never logged."""
    if data[:5] != b"%PDF-":
        return data
    try:
        import pymupdf
    except ImportError:                                   # no PDF library: the engine judges the file as before
        return data
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:  # noqa: BLE001 - a broken PDF is the engine's to report (UNREADABLE_FILE)
        return data
    try:
        if not doc.needs_pass:
            return data
        if not password:
            raise HTTPException(422, detail={"code": "PDF_PASSWORD_REQUIRED", "request_id": request_id,
                                             "message": "This PDF is password-protected. Send its password in "
                                                        "`password` (an e-PAN's is the date of birth, DDMMYYYY) or "
                                                        "upload an unprotected copy."})
        if not doc.authenticate(password):
            raise HTTPException(422, detail={"code": "PDF_PASSWORD_WRONG", "request_id": request_id,
                                             "message": "The PDF password is not correct."})
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_NONE, garbage=1)
    finally:
        doc.close()


def _pdf_single_pages(data: bytes) -> list[bytes]:
    """Pages 2.._PDF_PAGES of a PDF, each as its own one-page PDF ([] for anything else or a one-page PDF)."""
    if data[:5] != b"%PDF-":
        return []
    try:
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.page_count < 2:
                return []
            out = []
            for index in range(1, min(doc.page_count, _PDF_PAGES)):
                one = pymupdf.open()
                one.insert_pdf(doc, from_page=index, to_page=index)
                out.append(one.tobytes())
                one.close()
            return out
    except Exception:  # noqa: BLE001 - the whole PDF's answer stands
        return []


_TRIAGE_SIDE = 1400          # a page rendered for the quick look: long side in pixels


def _triage_pdf(data: bytes) -> list[tuple[str, bytes]] | None:
    """Pages 1.._PDF_PAGES of a 2+ page PDF, each OCR'd ONCE at a modest size and classified: [(label, one-page PDF)]
    with label PAN / OTHER (another identity document: a licence, a voter card, a passport, an Aadhaar number) / NONE.
    None for anything else or on any failure (the full path decides)."""
    if data[:5] != b"%PDF-":
        return None
    try:
        import numpy as np
        import pymupdf

        from app.agents.document_agent.classify import classify, other_documents
        from app.agents.document_agent.ocr import get_engine
        from app.agents.document_agent.schemas import DocumentType

        from app.agents.document_agent.pdf_source import text_usable
        from app.agents.document_agent.schemas import OCRToken

        engine = get_engine()

        def page_tokens(page) -> list:
            # A DIGITAL PDF (an e-PAN, an e-Aadhaar) carries its text: read for free; a scan is OCR'd once
            lines = []
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    text = " ".join(span.get("text", "") for span in line.get("spans", [])).strip()
                    if text:
                        x0, y0, x1, y1 = line["bbox"]
                        lines.append(OCRToken(text=" ".join(text.split()), confidence=1.0, x0=x0, y0=y0, x1=x1, y1=y1))
            if text_usable(lines):
                return lines
            zoom = _TRIAGE_SIDE / max(1.0, max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
            return engine.read_array(np.ascontiguousarray(array), upright=True)[0]

        out = []
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.page_count < 2:
                return None
            count = min(doc.page_count, _PDF_PAGES)
            pages = [doc[i] for i in range(count)]
            # one page after another: the OCR already uses every core (measured 2026-12-22: 3 pages at once was SLOWER)
            all_tokens = [page_tokens(page) for page in pages]
            for index, tokens in enumerate(all_tokens):
                kind, _confidence = classify(tokens)
                others = other_documents(tokens, kind)
                label = ("PAN" if kind is DocumentType.PAN else
                         "OTHER" if kind is not DocumentType.UNKNOWN or others else "NONE")
                one = pymupdf.open()
                one.insert_pdf(doc, from_page=index, to_page=index)
                out.append((label if not (label == "PAN" and others) else "PAN+OTHER", one.tobytes()))
                one.close()
        return out
    except Exception:  # noqa: BLE001 - the full path decides
        logger.debug("pdf triage failed", exc_info=True)
        return None


def _too_small(data: bytes) -> bool:
    """An image whose shorter side is under 500 px (a PDF is never 'too small' here)."""
    try:
        import io

        from PIL import Image

        if data[:5] == b"%PDF-":
            return False
        with Image.open(io.BytesIO(data)) as im:
            return min(im.size) < _SMALL_SIDE_PX
    except Exception:  # noqa: BLE001 - an unreadable image is judged by the agent, not here
        return False


@router.post("/verify-extract", summary="Verify a PAN card and extract its fields (one call)")
async def verify_extract_pan(request: Request, response: Response,
                             file: UploadFile = File(..., description="PAN image or PDF"),
                             extract: bool = Form(True, description="false = verdict only, no fields"),
                             include_checks: bool = Form(True, description="false = leave out the checks"),
                             mask: bool = Form(False, description="Mask the PAN number and names in the fields"),
                             password: str | None = Form(None, description="Password of a protected PDF (an "
                                                                           "e-PAN's is the date of birth, DDMMYYYY)"),
                             claims: dict = Depends(_caller)) -> dict[str, Any]:
    started = time.perf_counter()
    request_id = f"pan_{uuid.uuid4().hex}"
    response.headers["X-Request-ID"] = request_id
    client_id = (request.headers.get("x-request-id") or "").strip()
    client_id = client_id if _CLIENT_ID.match(client_id) else ""
    if client_id:
        response.headers["X-Client-Request-ID"] = client_id
    subject = str((claims or {}).get("sub") or "anonymous")
    if _rate_limited(subject):
        _audit(request_id, subject, "HTTP_429", ["RATE_LIMITED"], started, False)
        raise HTTPException(429, detail={"code": "RATE_LIMITED", "request_id": request_id,
                                         "message": "Too many PAN requests; retry in a minute."},
                            headers={"Retry-After": "60", "X-Request-ID": request_id})
    try:
        body, cached = await _verify_extract(request_id, response, file, extract, include_checks, mask, subject,
                                             password)
    except HTTPException as exc:
        code = exc.detail.get("code") if isinstance(exc.detail, dict) else str(exc.detail)
        _audit(request_id, subject, f"HTTP_{exc.status_code}", [code], started, False)
        raise
    except Exception:  # noqa: BLE001 - never internals to the caller; the log keeps the trace (no document data in it)
        logger.exception("pan_api unexpected failure request_id=%s", request_id)
        _audit(request_id, subject, "HTTP_500", ["INTERNAL_ERROR"], started, False)
        raise HTTPException(500, detail={"code": "INTERNAL_ERROR", "request_id": request_id,
                                         "message": "The PAN could not be processed; retry, or contact support "
                                                    "with this request_id."})
    if client_id:
        body["client_request_id"] = client_id
    _audit(request_id, subject, body.get("status", ""), body.get("reason_codes") or [], started, cached)
    return body


async def _verify_extract(request_id: str, response: Response, file: UploadFile, extract: bool,
                          include_checks: bool, mask: bool, subject: str,
                          password: str | None = None) -> tuple[dict[str, Any], bool]:
    from app.agents.document_agent.workflow import MAX_UPLOAD_BYTES

    chunks, size = [], 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, detail={"code": "FILE_TOO_LARGE", "request_id": request_id,
                                             "message": f"Maximum {MAX_UPLOAD_BYTES // 2**20} MB."})
        chunks.append(chunk)
    if not size:
        raise HTTPException(400, detail={"code": "EMPTY_FILE", "request_id": request_id,
                                         "message": "The uploaded file is empty."})
    data = b"".join(chunks)
    return await pan_verify_extract_bytes(data, file.filename or "pan.jpg", extract=extract,
                                          include_checks=include_checks, mask=mask, subject=subject,
                                          request_id=request_id, password=password)



def _two_documents() -> str:
    """The status of a file holding the PAN and another document: REVIEW (owner 2026-12-23), or REJECTED with
    DOCUMENT_MULTIPLE_DOCUMENTS_VERDICT=FAIL -- the one switch every identity slot uses."""
    from app.agents.document_agent.workflow import _multiple_documents_verdict

    return "REVIEW" if _multiple_documents_verdict("REVIEW") == "REVIEW" else "REJECTED"


def _decided(status: str, doc_type: str, code: str, message: str, request_id: str) -> dict[str, Any]:
    """An answer the PDF quick look settled without a full read, in the Document Agent's envelope shape."""
    return {"request_id": request_id, "status": status, "document": {"type": doc_type, "category": "IDENTITY",
                                                                     "supported": True},
            "extraction": None, "kyc": None, "summary": "", "processing": {},
            "verification": {"status": "REVIEW" if status == "REVIEW" else "FAIL", "checks": {"single_document": "FAIL"} if code.startswith("MULTIPLE")
                             else {"matches_requested_class": "FAIL"}, "reason_codes": [code]},
            "errors": [{"code": code, "message": message}]}


async def _pan_read(data: bytes, filename: str, request_id: str, *, operation: str = "EXTRACT",
                    include_detail: bool = True, include_signals: bool = True) -> tuple[dict[str, Any], bool]:
    """THE PAN READ shared by every door: a multi-page PDF's quick look, the page chosen, the page search; returns
    (the Document Agent envelope, another document seen in the file). Raises asyncio.TimeoutError / ValueError."""
    from app.agents.document_agent.workflow import process_document

    other_document = False
    deadline = time.monotonic() + _number("PAN_API_TIMEOUT_S", 60, 1)
    pages = await asyncio.to_thread(_triage_pdf, data) if data[:5] == b"%PDF-" else None
    labels = [label for label, _ in pages or []]
    out = None
    if any(label.startswith("PAN") for label in labels) and (
            "OTHER" in labels or "PAN+OTHER" in labels):
        # THE QUICK LOOK SETTLES IT: a PAN and another document in one file -- refused without a full read
        other_document = True
        out = _decided(_two_documents(), "PAN", "MULTIPLE_DOCUMENTS_IN_IMAGE",
                       "The file holds more than one document: upload the PAN card alone.", request_id)
    elif labels and "OTHER" in labels and not any(label.startswith("PAN") for label in labels):
        # ANOTHER DOCUMENT AND NO PAN anywhere (an Aadhaar PDF in the PAN slot): the wrong document, said at once
        out = _decided("REJECTED", "UNKNOWN", "DOCUMENT_TYPE_MISMATCH", "This is not a PAN card.", request_id)
    elif "PAN" in labels:
        # one PAN page among blank / covering pages: only that page is read in full
        page = next(one for label, one in pages if label == "PAN")
        out = await asyncio.wait_for(
            process_document(file_bytes=page, filename="page.pdf", operation=operation, requested_class="PAN",
                             request_id=request_id, include_detail=include_detail,
                                 include_signals=include_signals), timeout=max(1.0, deadline - time.monotonic()))
    if out is None:
        out = await asyncio.wait_for(
            process_document(file_bytes=data, filename=filename or "pan.jpg",
                             operation=operation, requested_class="PAN", request_id=request_id, include_detail=include_detail,
                                 include_signals=include_signals),
            timeout=max(1.0, deadline - time.monotonic()))
    first_type = str((out.get("document") or {}).get("type") or "UNKNOWN")
    # the quick look DECIDED (a PAN page, or another document) -> no second search; it saw nothing -> search
    decided = any(label.startswith("PAN") or label == "OTHER" for label in labels)
    if first_type != "PAN" and not decided:
        # A MULTI-PAGE PDF WHOSE FIRST PAGE IS NOT THE CARD (a covering letter, a blank scan in front): pages
        # 2..5 one by one, the first that is a PAN answers; none -> the whole file's answer stands. ANOTHER ID
        # DOCUMENT in the same file (Aadhaar page 1, PAN page 2) is two documents in one slot -> REJECTED below.
        if _another_document(out):
            other_document = True
        for page in _pdf_single_pages(data):
            left = deadline - time.monotonic()
            if left <= 1.0:
                break
            again = await asyncio.wait_for(
                process_document(file_bytes=page, filename="page.pdf", operation=operation,
                                 requested_class="PAN", request_id=request_id, include_detail=include_detail,
                                 include_signals=include_signals), timeout=left)
            page_type = str((again.get("document") or {}).get("type") or "UNKNOWN")
            if page_type == "PAN":
                out = again
                break
            if _another_document(again):
                other_document = True
    return out, other_document


async def pan_verify_extract_bytes(data: bytes, filename: str = "pan.jpg", *, extract: bool = True,
                                   include_checks: bool = True, mask: bool = False, subject: str = "internal",
                                   request_id: str | None = None,
                                   password: str | None = None) -> tuple[dict[str, Any], bool]:
    """THE ONE CORE (HTTP route, MCP tool, orchestration agent): verify first, fields only behind a pass, the server
    flags applied. Returns (answer, cached). Raises HTTPException with a coded detail for a refusal (empty / too large
    / unusable / unreadable file, busy, timeout) -- each door turns it into its own error shape."""
    from app.agents.document_agent.workflow import MAX_UPLOAD_BYTES, process_document

    request_id = request_id or f"pan_{uuid.uuid4().hex}"
    if not data:
        raise HTTPException(400, detail={"code": "EMPTY_FILE", "request_id": request_id,
                                         "message": "The uploaded file is empty."})
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, detail={"code": "FILE_TOO_LARGE", "request_id": request_id,
                                         "message": f"Maximum {MAX_UPLOAD_BYTES // 2**20} MB."})
    data = _open_pdf(data, password, request_id)
    verify_on = _flag("PAN_API_VERIFY", True)
    extract_on = _flag("PAN_API_EXTRACT", True) and extract
    key = _cache_key(subject, data, extract_on, include_checks, mask, verify_on)
    hit = _cache_get(key)
    if hit is not None:
        # THE SAME FILE AGAIN (a retry, a double click): the answer it got, without a second OCR read
        hit["request_id"] = request_id
        hit["cached"] = True
        return hit, True

    slots = _slots()
    try:
        await asyncio.wait_for(slots.acquire(), timeout=_QUEUE_WAIT_S)
    except asyncio.TimeoutError:
        raise HTTPException(503, detail={"code": "BUSY", "request_id": request_id,
                                         "message": "The PAN service is busy; retry in a few seconds."},
                            headers={"Retry-After": "5", "X-Request-ID": request_id})
    try:
        out, other_document = await _pan_read(data, filename or "pan.jpg", request_id)
    except asyncio.TimeoutError:
        raise HTTPException(504, detail={"code": "TIMEOUT", "request_id": request_id,
                                         "message": "The PAN could not be read in time; retry with a clearer photo."})
    except ValueError as exc:                               # the upload gate / an unsupported file
        raise HTTPException(422, detail={"code": str(exc).split(":", 1)[0][:60] or "INVALID_DOCUMENT",
                                         "request_id": request_id, "message": "The file is not a usable document."})
    finally:
        slots.release()

    note_stages(out.get("processing"))                     # the document agent's stage timings, for the timing log
    error_codes = {str(e.get("code")) for e in out.get("errors") or [] if isinstance(e, dict)}
    if error_codes & _UNREADABLE_FILE:
        # A file that could not be opened at all (a broken PDF): a bad upload, said as one -- not a verdict.
        raise HTTPException(422, detail={"code": "UNREADABLE_FILE", "request_id": request_id,
                                         "message": "The file could not be opened; upload a clear photo or PDF."})
    verification = out.get("verification") or {}
    status = _STATUS.get(str(out.get("status")), "REVIEW")
    reasons = list(verification.get("reason_codes") or [])
    if status != "VERIFIED" and not reasons:
        # a REVIEW from a failed element check (no signature / no photo on the card) carries no reason code of its
        # own (2026-12-16): the failed checks ARE the reason -- never an empty list beside a non-VERIFIED status
        failed = [name for name, value in (verification.get("checks") or {}).items() if str(value).upper() == "FAIL"]
        reasons = [_CHECK_REASON.get(name, f"{name.upper()}_FAILED") for name in failed] or ["MANUAL_REVIEW"]
    if status == "REVIEW" and "MULTIPLE_DOCUMENTS_IN_IMAGE" not in reasons and (
            {"REQUIRED_FIELD_MISSING", "IDENTIFIER_NOT_FOUND"} & set(reasons)):
        # FOR THIS API a PAN missing a printed value -- or its number -- is refused, not parked: a cut photo (the top
        # half of a card is one) or an unreadable one -- the partner re-uploads. Fields are withheld either way.
        status = "REJECTED"
    message = None
    if other_document and (out.get("document") or {}).get("type") == "PAN":
        # PAN + ANOTHER DOCUMENT IN ONE PDF: one document per slot -- a person looks, nothing extracted
        status, reasons = _two_documents(), ["MULTIPLE_DOCUMENTS_IN_IMAGE"]
        message = "The file holds more than one document: upload the PAN card alone."
    small = status != "VERIFIED" and "DOC_CLASS_UNRECOGNISED" in reasons and _too_small(data)
    if status != "VERIFIED" and ("DOC_ILLEGIBLE" in reasons or small or (
            "DOC_CLASS_UNRECOGNISED" in reasons and "RETAKE_REQUIRED" in reasons)):
        # NOTHING COULD BE READ IS NOT "THE WRONG DOCUMENT" (2026-12-17, a 295 x 424 scan whose PAN was 138 px wide:
        # the answer told the user "this is not the document that was asked for"). Said as what it is -- an image
        # too small / unclear to read -- with a retake, never as a document mismatch.
        small = small or _too_small(data)
        reasons = (["IMAGE_TOO_SMALL"] if small else []) + ["IMAGE_UNREADABLE", "RETAKE_REQUIRED"]
        status = "REJECTED"
        message = ("The image is too small to read: upload a clearer photo where the PAN card fills most of the frame."
                   if small else "The image could not be read: upload a clear, well-lit photo of the whole PAN card.")

    if message is None and status == "REJECTED" and "PAN_CARD_INCOMPLETE" in reasons:
        # A CUT CARD said as one (2026-12-22): which part is missing does not matter to the customer -- the whole card.
        # ONE code (owner: "extra code hatao"): what the cut made unreadable (the number, the identity) is not reported
        # beside it
        reasons = ["PAN_CARD_INCOMPLETE"]
        message = "Only part of the PAN card is in the photo: upload a photo of the whole card, all four edges visible."
    elif message is None and status == "REJECTED" and "DOCUMENT_TYPE_MISMATCH" in reasons:
        message = "This is not a PAN card: upload the PAN card."
    elif message is None and status != "VERIFIED" and "MULTIPLE_DOCUMENTS_IN_IMAGE" in reasons:
        message = "The file holds more than one document: upload the PAN card alone."

    verdict = status
    if not verify_on:
        # VERIFICATION SWITCHED OFF (PAN_API_VERIFY=false): the verdict does not gate the fields; a page that is not
        # a PAN at all, or that could not be read, still returns none (there is nothing to return)
        readable = (out.get("document") or {}).get("type") == "PAN" and "IMAGE_UNREADABLE" not in reasons
        status = "NOT_VERIFIED" if readable else verdict
    gate_open = status == "VERIFIED" or status == "NOT_VERIFIED"
    fields = ((out.get("extraction") or {}).get("fields") or {}) if (gate_open and extract_on) else {}
    if mask and fields:
        from app.api.doc_flags import mask_fields

        fields = mask_fields({name: fields.get(name) for name in _FIELDS})
    body: dict[str, Any] = {
        **({"message": message} if message else {}),
        "request_id": request_id,
        "status": status,
        "document_type": (out.get("document") or {}).get("type"),
        "fields": {name: fields.get(name) for name in _FIELDS} if fields else None,
        "reason_codes": reasons if verify_on else [],
        "checks": (verification.get("checks") or {}) if (include_checks and verify_on) else {},
        "time_ms": (out.get("processing") or {}).get("total_ms"),
        "options": {"extract": extract_on, "include_checks": include_checks, "mask": mask,
                    "verify": verify_on, "auth": auth_required()},
    }
    try:
        from app.core import extraction_confidence

        body["confidence"] = extraction_confidence.from_pan(out, verdict)
    except Exception:  # noqa: BLE001 - the confidence block is an explanation; the verdict stands without it
        logger.debug("PAN confidence block unavailable", exc_info=True)
    body["cached"] = False
    _cache_put(key, body)
    return body, False


__all__ = ["router", "auth_required", "pan_health", "pan_verify_extract_bytes", "pan_verify_extract_audited",
           "pan_engine_envelope"]
