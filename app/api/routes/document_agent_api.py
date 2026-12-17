from __future__ import annotations

from fastapi import Depends as _Depends
from app.security.access import require_any_scope as _require_any_scope

from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status

from app.agents.document_agent.workflow import MAX_UPLOAD_BYTES, process_document


router = APIRouter(
    prefix="/document-agent",
    tags=["Document Agent"],
)


# What callers actually send for the document they expect -> the class name the verifier compares. Before this a
# genuine PAN uploaded with expected_type=PAN_CARD was REJECTED as DOCUMENT_TYPE_MISMATCH: "PAN_CARD" was compared
# to "PAN" as a different document (2026-10-15).
_EXPECTED_ALIASES = {
    "PAN_CARD": "PAN", "PANCARD": "PAN", "PAN_NUMBER": "PAN",
    "DL": "DRIVING_LICENCE", "DRIVING_LICENSE": "DRIVING_LICENCE", "DRIVINGLICENCE": "DRIVING_LICENCE",
    "DRIVINGLICENSE": "DRIVING_LICENCE", "LICENCE": "DRIVING_LICENCE", "LICENSE": "DRIVING_LICENCE",
    "VOTER": "VOTER_ID", "VOTERID": "VOTER_ID", "VOTER_CARD": "VOTER_ID", "VOTER_ID_CARD": "VOTER_ID",
    "EPIC": "VOTER_ID", "ELECTION_CARD": "VOTER_ID", "ELECTOR_ID": "VOTER_ID", "ELECTION_ID": "VOTER_ID",
    "PASSPORT_CARD": "PASSPORT",
}


def _expected_type(raw: str | None, request_id: str) -> str | None:
    """The caller's expected type, normalised: an alias -> its class; a class or a checklist slot as is; a wildcard
    or nothing -> None; anything else -> 422 naming the accepted values (a bad request, never a wrong document)."""
    import re

    from app.agents.verification.basic import DocumentClass
    from app.agents.verification import slots

    if raw is None or not raw.strip():
        return None
    value = re.sub(r"_+", "_", re.sub(r"[\s\-/.]+", "_", raw.strip().upper())).strip("_")
    if value in slots.WILDCARDS:
        return None
    value = _EXPECTED_ALIASES.get(value, value)
    # the Expected Document Master's DocClass codes (VID, PAY_SLIP, DRIVING_LICENSE ...) -- 2026-12-09
    from app.agents.verification.taxonomy import doc_class_alias

    from app.services.doc_feature_flags import enabled as _flag

    if _flag("DOC_EXPECTED_MASTER_ENABLED"):
        value = doc_class_alias(value) or value
    classes = {c.value for c in DocumentClass if c.value != "UNKNOWN"}
    accepted = classes | set(slots._slot_map())
    if value not in accepted:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"request_id": request_id, "error": "UNKNOWN_EXPECTED_TYPE",
                    "message": f"expected_type '{raw[:40]}' is not a document type this service knows.",
                    "accepted": sorted(classes) + ["AUTO"]},
        )
    return value


_QUEUE_CODES = {"DOCUMENT_QUEUED_FOR_PROCESSING", "DOCUMENT_REQUIRES_OCR"}
_NO_QUEUE_TAIL = ("This API keeps no queue: nothing is read in the background. Upload it to the LOS case, where it "
                  "is queued and read in full, or send a shorter statement / the digital PDF.")
_NO_QUEUE_TEXT = ("This statement is too long (or a scan too large) to read within one call of this API. "
                  + _NO_QUEUE_TAIL)


def _no_queue_here(out: dict) -> None:
    """THIS ROUTE QUEUES NOTHING (2026-12-14). The reader's own words promise "queued and read in full in the
    background" -- true on the LOS case upload (store/ingest.py submits the OCR job), false here: a 104-page statement
    sent to this API was told it would be read and nothing ever was. The reason code stays (callers branch on it);
    the sentences say what actually happens."""
    ver = out.get("verification") or {}
    if not (set(ver.get("reason_codes") or []) & _QUEUE_CODES):
        return
    if isinstance(ver.get("reasons"), list):
        ver["reasons"] = [_NO_QUEUE_TEXT]
    errors = []
    for e in out.get("errors") or []:
        msg = str(e.get("message", "")) if isinstance(e, dict) else ""
        if "queued" in msg.lower() or "background" in msg.lower():
            # keep what the reader found ("Stopped after page 4 of 104: ..."), replace only the queue promise
            cut = min([i for i in (msg.find("It has been queued"), msg.find("it is queued"), msg.find("It is queued"),
                                   msg.find("has been queued")) if i > 0] or [0])
            e = {**e, "message": (msg[:cut].rstrip() + " " + _NO_QUEUE_TAIL) if cut else _NO_QUEUE_TEXT}
        errors.append(e)
    out["errors"] = errors


@router.post(
    "",
    summary="Process a document",
    dependencies=[_Depends(_require_any_scope('documents:write', 'upload_document', write=True))],
    description=(
        "Single entry point for document OCR, classification, "
        "extraction, verification and future KYC processing."
    ),
)
async def process_document_api(
    response: Response,
    file: UploadFile = File(...),
    operation: str = Form(default="VERIFY", description="VERIFY = verdict only; EXTRACT = verdict + fields"),
    expected_type: str | None = Form(default=None, description="PAN / DRIVING_LICENCE / VOTER_ID / PASSPORT "
                                                                "/ AUTO (detected)"),
    include_checks: bool = Form(default=True, description="false = leave out the per-check detail"),
    include_signals: bool = Form(default=True, description="false = leave out the quality / OCR signals"),
    mask: bool = Form(default=False, description="Mask ID numbers, names, address and DOB in the fields and "
                                                 "drop the raw OCR evidence"),
):
    request_id = f"req_{uuid4().hex}"

    operation = operation.strip().upper()

    if operation not in {"VERIFY", "EXTRACT"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="operation must be VERIFY or EXTRACT.",
        )

    from app.services.doc_feature_flags import operation_disabled

    refused = operation_disabled(operation, request_id)
    if refused is not None:
        raise refused

    expected_type = _expected_type(expected_type, request_id)

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "request_id": request_id,
                "error": "FILENAME_REQUIRED",
                "message": "A document filename is required.",
            },
        )

    try:
        # BOUNDED READ: the size cap is enforced while reading, so a 2 GB body is refused just past the cap
        # instead of being held in memory whole before the check.
        chunks: list[bytes] = []
        read = 0
        while chunk := await file.read(1024 * 1024):
            read += len(chunk)
            chunks.append(chunk)
            if read > MAX_UPLOAD_BYTES:
                break
        data = b"".join(chunks)

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "request_id": request_id,
                "error": "FILE_READ_FAILED",
                "message": "Unable to read the uploaded document.",
            },
        ) from exc

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "request_id": request_id,
                "error": "EMPTY_FILE",
                "message": "The uploaded document is empty.",
            },
        )

    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={
                "request_id": request_id,
                "error": "FILE_TOO_LARGE",
                "message": "Maximum supported file size is 25 MB.",
            },
        )

    # THE COMMON UPLOAD GATE (2026-12-09, DEF-05): the bytes must be the format they claim -- a corrupt PDF, a PDF
    # that launches JavaScript, a renamed executable or a script polyglot is refused here (4xx), as on
    # /extract-document and /financial, instead of reaching OCR and coming back HTTP 200 "FAILED".
    from app.security import upload_gate

    from app.services.doc_feature_flags import enabled as _flag

    _gate_on = _flag("DOC_AGENT_UPLOAD_GATE_ENABLED")
    verdict = upload_gate.check(data, file.filename or "", limit=MAX_UPLOAD_BYTES, identity=True) if _gate_on else None
    if verdict is not None and not verdict.allowed:
        raise HTTPException(
            status_code={"EMPTY_FILE": 400, "FILE_TOO_LARGE": 413, "AV_SCAN_UNAVAILABLE": 503}.get(verdict.code, 422),
            detail={"request_id": request_id, "error": verdict.code, "message": verdict.message},
        )

    try:
        out = await process_document(
            file_bytes=data,
            filename=file.filename,
            operation=operation,
            requested_class=expected_type,
            request_id=request_id,
            include_detail=include_checks,
            include_signals=include_signals,
        )
        if mask and isinstance(out, dict) and isinstance(out.get("extraction"), dict):
            from app.api.doc_flags import mask_fields

            mask_fields(out["extraction"].get("fields"))
        out_opts = {"operation": operation, "include_checks": include_checks,
                    "include_signals": include_signals, "mask": mask}
        if isinstance(out, dict):
            out["options"] = out_opts
            _no_queue_here(out)
            # A PDF (or image) THAT COULD NOT BE OPENED (2026-12-09, DEF-05): a "%PDF" header over broken bytes passes the
            # upload gate and fails in the renderer -- answered 422 (the same body), not 200, like a corrupt image
            if _gate_on and out.get("status") == "FAILED" and any(
                    isinstance(e, dict) and e.get("code") in ("PDF_PROCESSING_ERROR", "IMAGE_DECODE_FAILED") for e in out.get("errors") or []):
                response.status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
        return out

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "request_id": request_id,
                "error": "INVALID_DOCUMENT_REQUEST",
                "message": str(exc),
            },
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "request_id": request_id,
                "error": "DOCUMENT_PROCESSING_FAILED",
                "message": "Document processing failed unexpectedly.",
            },
        ) from exc



