"""
Unified Document Agent workflow.

Public workflow:

    upload
        -> document preparation
        -> OCR / classification
        -> identity OR financial routing
        -> extraction
        -> structural verification
        -> unified result

Design principles
-----------------
1. The API exposes one stable document-processing contract.
2. Identity-document extraction reuses the same OCR tokens for verification.
3. Financial processing remains delegated to the existing Financial Agent.
4. Existing specialised extractors are not reimplemented here.
5. KYC/Name Match is intentionally left as a future workflow stage.
6. Agent-specific implementation details never become part of the public
   response contract.

Execution model
---------------
Everything below the async entry point is synchronous and runs on the document
executor, never on the event loop. OCR itself is handed to the serialised OCR
worker. Recognition, PDF rasterisation and pypdf parsing all block for
seconds at a time; running them inline made a single upload stall every other
request on the process, readiness probes included.

Multi-page PDFs
---------------
Each page is recognised and extracted on its own and the per-page results are
combined with pipeline.merge_results(). Token coordinates are page-local, so
concatenating pages into one token list put page three's text at page one's
coordinates -- labels matched values from the wrong side of the document, and
the signature-ink check measured one page's caption against another page's
pixels.
"""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from app.agents.document_agent import pipeline, preprocess
from app.agents.document_agent.ocr import (
    get_engine,
    get_render_executor,
    run_document,
    submit_ocr,
)
from app.agents.document_agent.schemas import (
    DocumentExtractionResult,
    DocumentStatus,
    DocumentType,
    OCRToken,
)
from app.agents.financial.agent import (
    process_financial_document,
)
from app.agents.financial.schemas import (
    FinancialDocumentType,
    FinancialResult,
)
from app.agents.verification.basic import (
    DocumentClass,
    QuickVerification,
    classify as classify_document_class,
    quick_verify_from_tokens,
)

logger = logging.getLogger(__name__)


MAX_UPLOAD_BYTES = 25 * 1024 * 1024

ALLOWED_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".pdf",
}

DEFAULT_MAX_PDF_PAGES = 4

VALID_OPERATIONS = {"VERIFY", "EXTRACT"}


def _int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()

    if not raw:
        return default

    try:
        return int(raw)
    except ValueError:
        return default


def max_pdf_pages() -> int:
    """How many pages of a PDF are read before the rest is ignored."""

    return max(1, _int_env("DOCUMENT_MAX_PDF_PAGES", DEFAULT_MAX_PDF_PAGES))


def pdf_render_dpi() -> int:
    """Rasterisation resolution for identity PDFs."""

    return max(72, _int_env("DOCUMENT_PDF_DPI", 300))


def escalation_enabled() -> bool:
    """
    Whether a disappointing OCR pass is retried with contrast and rotation.

    On by default: it is what makes a sideways phone photo or a faint
    photocopy readable. Switch off where a hard latency budget matters more
    than recovering poor scans.
    """

    return (
        os.getenv("DOCUMENT_AGENT_ESCALATION", "true") or "true"
    ).strip().lower() == "true"


def verification_enabled_for(document_class: DocumentClass) -> bool:
    """
    Whether structural verification runs for this document class.

    Delegates to the Verification Agent so one switch governs the whole
    service: VERIFICATION_ENABLED globally, VERIFICATION_ENABLED_<CLASS> per
    class. Configuration lives with the agent that owns the decision rather
    than being re-read here.

    Turning verification OFF does NOT open the extraction gate. EXTRACT
    requires a verification PASS, and a class that is not verified cannot
    produce one, so it returns a SKIPPED verdict and a null extraction. That
    is deliberate: a silent bypass would hand out fields from a document
    nothing had checked, which is exactly what the gate exists to prevent.
    """

    from app.agents.verification.agent import enabled_for

    return enabled_for(document_class.value)


# ---------------------------------------------------------------------------
# Document classification mapping
#
# One table per relationship. These were previously spelled out inline at each
# call site, so the same mapping existed in several places and could drift.
# ---------------------------------------------------------------------------

_CLASS_TO_TYPE: dict[DocumentClass, DocumentType] = {
    DocumentClass.PAN: DocumentType.PAN,
    DocumentClass.DRIVING_LICENCE: DocumentType.DRIVING_LICENCE,
    DocumentClass.VOTER_ID: DocumentType.VOTER_ID,
    DocumentClass.PASSPORT: DocumentType.PASSPORT,
}

_TYPE_TO_CLASS: dict[DocumentType, DocumentClass] = {
    document_type: document_class
    for document_class, document_type in _CLASS_TO_TYPE.items()
}

_IDENTITY_CLASSES = set(_CLASS_TO_TYPE)

_CLASS_TO_FINANCIAL_TYPE: dict[DocumentClass, FinancialDocumentType] = {
    DocumentClass.BANK_STATEMENT: FinancialDocumentType.BANK_STATEMENT,
    DocumentClass.ITR: FinancialDocumentType.ITR,
    DocumentClass.SALARY_SLIP: FinancialDocumentType.SALARY_SLIP,
    DocumentClass.SALE_DEED: FinancialDocumentType.SALE_DEED,
}

_FINANCIAL_CLASSES = set(_CLASS_TO_FINANCIAL_TYPE)
#: ID cards: page 1 of such a PDF is often a phone photo -> auto-oriented like one (2026-12-16)
_ID_CARD_CLASSES = frozenset({"PAN", "DRIVING_LICENCE", "VOTER_ID", "PASSPORT", "AADHAAR"})

# Classes this service recognises but deliberately never extracts.
#
# Aadhaar is verified through the external verification service. Reading the
# card here would mean holding Aadhaar numbers this system has no reason to
# hold, so there is no Aadhaar extractor and there must not be one: the
# document is classified, reported as requiring external verification, and
# left alone.
_EXTERNAL_ONLY_CLASSES = {DocumentClass.AADHAAR}


def _validate_filename(filename: str) -> None:
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type: {suffix or 'unknown'}"
        )


def _document_class_to_category(
    document_class: DocumentClass,
) -> str | None:
    if document_class in _IDENTITY_CLASSES:
        return "IDENTITY"

    if document_class in _FINANCIAL_CLASSES:
        return "FINANCIAL"

    return None


# ---------------------------------------------------------------------------
# OCR evidence helpers
# ---------------------------------------------------------------------------

def _compact_text(tokens) -> str:
    """
    Alphanumeric-only OCR text, matching what the verification classifier
    builds internally.

    The workflow used to keep every alphanumeric character, including
    Devanagari, while the verifier stripped down to A-Z0-9. The two therefore
    classified the SAME tokens from different text, so routing and
    verification could disagree about what the document was.
    """

    raw = " ".join(
        str(getattr(token, "text", "") or "")
        for token in tokens
    ).upper()

    return re.sub(r"[^A-Z0-9]", "", raw)


def _compact_layer_text(text: str) -> str:
    """The same normalisation, for a PDF text layer."""

    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def _mean_confidence(tokens) -> float:
    if not tokens:
        return 0.0

    return round(
        sum(float(getattr(token, "confidence", 0.0) or 0.0) for token in tokens)
        / len(tokens),
        4,
    )


# A page that produced this much text was recognised perfectly well; it is
# simply not an identity document, and neither contrast nor rotation will turn
# a dense page of a bank statement into one. Identity cards are sparse -- real
# samples here yield 7 to 20 regions, while full scanned pages yield 31 to 119
# -- so the count separates "unreadable" from "readable but not an ID".
DENSE_PAGE_TOKENS = 30


def _document_resolved(
    operation: str,
    result: DocumentExtractionResult,
) -> bool:
    """
    Whether the identity pipeline has everything this operation needs.

    VERIFY only reports class, legibility and identifier format, so an
    identified document is already everything it can use. EXTRACT needs every
    required field present and valid.
    """

    if result.document_type is DocumentType.UNKNOWN:
        return False

    if operation == "VERIFY":
        return True

    return result.status is DocumentStatus.SUCCESS


def _escalation_satisfied(
    recognition: pipeline.Recognition,
) -> bool:
    """
    Whether another OCR pass could still change the answer.

    Two things this deliberately does NOT escalate on, both measured against
    the real sample set:

    An already-identified document. Re-reading one with contrast or rotation
    did not recover a single additional field (3->3, 3->3, 4->4, 4->4), so
    escalating on incomplete REQUIRED fields spent two to three seconds per
    partial document for nothing. It also means VERIFY and EXTRACT now do
    identical OCR work, so the two cannot reach different verdicts about the
    same file.

    A dense but unidentified page. A scanned bank statement page reads
    perfectly (48 to 119 regions at 0.86+ confidence); it is simply not an
    identity document, and no contrast or rotation will make it one.

    What it DOES escalate -- a sparse, unidentified page -- is the case that
    pays: a Voter ID photographed sideways goes from UNKNOWN with no fields to
    VOTER_ID with four.
    """

    if recognition.result.document_type is not DocumentType.UNKNOWN:
        return True

    # A DOCUMENT THIS SERVICE NEVER EXTRACTS (Aadhaar: external verification only) is recognised on the first pass
    # and stops there. It used to look "unreadable" to the identity extractor (which has no Aadhaar fields) and paid
    # for every recovery pass and all three rotations -- measured 10.2 s, live, to answer "not handled here".
    if _external_only(recognition.tokens):
        return True

    return len(recognition.tokens) >= DENSE_PAGE_TOKENS


def _part_of_a_pan(recognition, requested_class: str | None) -> bool:
    """A PAN was asked for and the first pass shows, CLEARLY READ, only PART of one: no further pass can add the
    missing half, so none runs (2026-10-16, live: half cards took 3.8-9.9 s -- every recovery pass and rotation --
    to reach the REJECTED they always reach). Only on an upright, legible first read (at least four lines, mean
    confidence 0.75, most boxes wider than tall), so a blurred or sideways genuine card keeps every recovery pass.
      * the card is incomplete by the PAN verifier's own measure (a left half: GOVT. OF INDIA missing)
      * no PAN header and not classified PAN (a right or bottom half -- the INCOME TAX DEPARTMENT side is gone)
      * classified PAN, no date anywhere, and the text runs into the bottom of the frame (a top half)"""
    if (requested_class or "").strip().upper() != "PAN":
        return False
    from app.agents.verification.basic import _PAN_DATE, _PAN_LEFT_HEADER, pan_card_incomplete

    tokens = [t for t in recognition.tokens if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
    image = recognition.image
    if len(tokens) < 4 or image is None:
        return False
    mean_confidence = sum(float(t.confidence or 0) for t in tokens) / len(tokens)
    wide = sum((t.x1 - t.x0) > 1.5 * (t.y1 - t.y0) for t in tokens) / len(tokens)
    if mean_confidence < 0.75 or wide < 0.6:
        return False
    if pan_card_incomplete(tokens, image.size):
        return True
    raw = " ".join(str(t.text or "") for t in tokens)
    compact = re.sub(r"[^A-Z]", "", raw.upper())
    try:
        document_class, _score = classify_document_class(_compact_text(tokens), raw.upper())
    except Exception:  # noqa: BLE001 - unsure: the normal escalation decides
        return False
    if document_class is not DocumentClass.PAN:
        return not (_PAN_LEFT_HEADER.search(compact) or "आयकर" in raw)
    return not _PAN_DATE.search(raw) and max(t.y1 for t in tokens) >= 0.85 * image.height


def _another_card_than_requested(recognition, requested_class: str | None) -> bool:
    """The caller asked for one card and the first pass clearly shows ANOTHER identity card: the answer is the type
    mismatch whatever more passes would read, so none run. Measured 2026-10-16: a driving licence sent to the PAN
    API took 4.1 s (five passes over a licence) to be rejected. Clearly = the classifier names an identity class with
    its full threshold, OR the card extractor identified that same class on this pass (two independent readers
    agree -- dl1, a small licence, scores 0.3 on captions yet is plainly a licence); an unsure page keeps the normal
    escalation."""
    from app.agents.verification import slots

    wanted = (requested_class or "").strip().upper()
    if not wanted or wanted in slots.WILDCARDS:
        return False
    tokens = recognition.tokens
    try:
        document_class, score = classify_document_class(
            _compact_text(tokens), " ".join(str(getattr(t, "text", "") or "") for t in tokens).upper())
    except Exception:  # noqa: BLE001 - unsure: the normal escalation decides
        return False
    if document_class not in _IDENTITY_CLASSES:
        return False
    extractor_agrees = _type_value(recognition.result.document_type) == document_class.value
    if score < _CLEAR_CLASS_SCORE and not extractor_agrees:
        return False
    return not slots.satisfies(wanted, document_class.value)


# The classifier score above which a page is clearly that card (its captions, not a guess).
_CLEAR_CLASS_SCORE = 0.6


def _external_only(tokens) -> bool:
    """Whether the page's own captions name a class handled only by the external service (no field is read)."""
    try:
        document_class, _score = classify_document_class(
            _compact_text(tokens), " ".join(str(getattr(t, "text", "") or "") for t in tokens).upper())
    except Exception:  # noqa: BLE001 - unsure: the normal escalation decides
        return False
    return document_class in _EXTERNAL_ONLY_CLASSES


def _recognise_on_worker(image, **kwargs) -> "pipeline.Recognition | None":
    """pipeline.recognise with the engine of the OCR worker thread this runs on."""
    return pipeline.recognise(get_engine(), image, **kwargs)


def extract_pdf_pages(path: str, max_pages: int = 4) -> DocumentExtractionResult:
    """
    AN IDENTITY PDF AS EXTRACTION ONLY (the /extract-document contract): each page from its text layer when that
    layer is usable and completes the card, otherwise OCR of the page's card region (pdf_source); pages merged in
    order, and which source read which page is listed in the warnings ("pdf_pages=1:native_text,2:ocr").
    Blocking -- callers run it off the event loop.
    """
    from app.agents.document_agent import pdf_source

    total = pdf_source.page_count(path)
    results: list[DocumentExtractionResult] = []
    trace: list[str] = []
    carried: DocumentType | None = None
    for number in range(1, min(total, max_pages) + 1):
        native = _native_recognition(path, number, carried)
        if native is not None and (pipeline._is_complete(native.result) or (number > 1 and carried is not None)):
            recognition, source = native, "native_text"
        else:
            image = _render_pdf_page(path, number)
            if image is None:
                trace.append(f"{number}:unreadable")
                continue
            recognition = submit_ocr(_recognise_on_worker, image, force_type=carried,
                                     escalate=(number == 1) and escalation_enabled(), rotate=False)
            source = "ocr"
        if recognition is None or recognition.result is None:
            trace.append(f"{number}:empty")
            continue
        trace.append(f"{number}:{source}")
        results.append(recognition.result)
        if carried is None and recognition.result.document_type is not DocumentType.UNKNOWN:
            carried = recognition.result.document_type
    if not results:
        return DocumentExtractionResult(document_type=DocumentType.UNKNOWN, status=DocumentStatus.FAILED,
                                        errors=["OCR returned no text. Image may be blank or unreadable."],
                                        warnings=["pdf_pages=" + ",".join(trace)] if trace else [])
    merged = results[0] if len(results) == 1 else pipeline.merge_results(results)
    merged.warnings.append("pdf_pages=" + ",".join(trace))
    return merged


def _recognise(
    image,
    *,
    force_type: DocumentType | None = None,
    escalate: bool = True,
    rotate: bool = True,
    requested_class: str | None = None,
) -> pipeline.Recognition | None:
    """
    Run recognition on the serialised OCR worker.

    Extraction and verification both consume the Recognition that comes back,
    so they always agree on which image variant and which tokens were used.
    """

    # THE ENGINE IS RESOLVED ON THE OCR WORKER (2026-11-27 audit). It was taken here, on the document thread,
    # which always returned the one process-wide engine -- every request shared one ONNX session while the
    # per-worker engines built and warmed at start-up sat idle. Resolved inside the OCR task, each worker uses
    # its own engine (ocr.get_engine), as the pool was designed to.
    return submit_ocr(
        _recognise_on_worker,
        image,
        force_type=force_type,
        accept=_escalation_satisfied,
        final=lambda recognition: (_external_only(recognition.tokens)
                                   or _another_card_than_requested(recognition, requested_class)
                                   or _part_of_a_pan(recognition, requested_class)),
        escalate=escalate and escalation_enabled(),
        rotate=rotate,
    )


# ---------------------------------------------------------------------------
# Response envelope
#
# Every path returns through here so the public shape cannot drift between
# the image route, the PDF route and the failure routes.
# ---------------------------------------------------------------------------

def _type_value(document_type: Any) -> str:
    if document_type is None:
        return "UNKNOWN"

    return (
        document_type.value
        if hasattr(document_type, "value")
        else str(document_type)
    )


class Timings:
    """
    Per-stage wall-clock, in milliseconds.

    Carried through a request so the public response can report where the time
    actually went. Without it "the request took four seconds" is untriageable:
    a slow rasterisation and a slow recogniser look identical from outside.
    """

    __slots__ = ("ocr_ms", "classification_ms", "verification_ms",
                 "extraction_ms", "kyc_ms", "_started")

    def __init__(self) -> None:
        self.ocr_ms = 0.0
        self.classification_ms = 0.0
        self.verification_ms = 0.0
        self.extraction_ms = 0.0
        self.kyc_ms = 0.0
        self._started = time.perf_counter()

    def total_ms(self) -> float:
        return (time.perf_counter() - self._started) * 1000

    def as_dict(self) -> dict[str, float]:
        return {
            "ocr_ms": round(self.ocr_ms, 2),
            "classification_ms": round(self.classification_ms, 2),
            "verification_ms": round(self.verification_ms, 2),
            "extraction_ms": round(self.extraction_ms, 2),
            "kyc_ms": round(self.kyc_ms, 2),
            "total_ms": round(self.total_ms(), 2),
        }


def _timed(timings: "Timings", attribute: str, function, *args, **kwargs):
    """Run `function`, adding its wall-clock to one Timings field."""
    started = time.perf_counter()
    try:
        return function(*args, **kwargs)
    finally:
        elapsed = (time.perf_counter() - started) * 1000
        setattr(timings, attribute, getattr(timings, attribute) + elapsed)


def _envelope(
    *,
    request_id: str,
    status: str,
    document_type: Any,
    category: str | None,
    supported: bool,
    extraction: dict[str, Any] | None,
    verification: dict[str, Any] | None,
    ocr_status: str,
    ocr_confidence: float,
    classification_status: str,
    classification_confidence: float,
    errors: list[dict[str, Any]],
    timings: Timings | None = None,
    kyc: dict[str, Any] | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    """
    The one public response shape.

    `processing` carries BOTH the per-stage millisecond timings that are the
    canonical contract AND the original ocr/classification status-and-
    confidence objects. The latter are redundant for new callers but existing
    ones read them, so they stay: adding keys is backwards compatible,
    removing them is not.
    """
    processing: dict[str, Any] = {
        "ocr": {
            "status": ocr_status,
            "confidence": ocr_confidence,
        },
        "classification": {
            "status": classification_status,
            "confidence": classification_confidence,
        },
    }
    processing.update((timings or Timings()).as_dict())

    envelope: dict[str, Any] = {
        "request_id": request_id,
        "status": status,
        "document": {
            "type": _type_value(document_type),
            "category": category,
            "supported": supported,
        },
        "extraction": extraction,
        "verification": verification,
        # Populated by the LOS flow, which is the only caller holding more
        # than one document. A single document has nothing to cross-check.
        "kyc": kyc,
        "summary": summary if summary is not None else "",
        "processing": processing,
        "errors": errors,
    }

    if summary is None:
        from app.agents.los.summary import build_summary

        # DETERMINISTIC, ALWAYS. This runs once PER DOCUMENT, inside the
        # document executor, and the LOS flow throws the result away -- it
        # writes its own summary over the whole application. Letting it
        # consult the model made a five-document application issue six
        # blocking model calls and discard five of them, for a sentence no
        # client ever saw. The application-level summary in
        # app/agents/los/flow.py is the one that may use the model.
        envelope["summary"], _source = build_summary(envelope, use_llm=False)

    return envelope


def _requested_class_mismatch(
    requested_class: str | None,
    detected: Any,
) -> str | None:
    """
    The caller's asserted type, when it disagrees with what was found.

    Returns the normalised requested type on a mismatch and None otherwise --
    including when nothing was asserted, or when the assertion is a value this
    service does not recognise, which is a bad request rather than a wrong
    document and is refused at the API boundary.
    """
    wanted = (requested_class or "").strip().upper()
    if not wanted or wanted in {"AUTO", "ANY"}:
        return None
    try:
        DocumentClass(wanted)
    except ValueError:
        return None
    return None if wanted == _type_value(detected) else wanted


def _type_mismatch_response(
    *,
    request_id: str,
    detected: Any,
    requested: str,
    classification_confidence: float,
    ocr_confidence: float,
    timings: "Timings | None" = None,
) -> dict[str, Any]:
    """
    The caller sent a document of the wrong type.

    One definition, so the identity and financial routes cannot disagree
    about what a mismatch means. Extraction is null and no specialist ran:
    the document may be perfectly valid, but it is not the one that was
    asked for, and running its extractor would release fields against a slot
    the caller did not request.
    """
    return _envelope(
        request_id=request_id,
        status="REJECTED",
        document_type=detected,
        category=None,
        supported=True,
        extraction=None,
        verification={
            "status": "FAIL",
            "checks": {"matches_requested_class": "FAIL"},
            "reason_codes": [DOCUMENT_TYPE_MISMATCH],
        },
        ocr_status="SUCCESS",
        ocr_confidence=ocr_confidence,
        classification_status="SUCCESS",
        classification_confidence=classification_confidence,
        errors=[{
            "code": DOCUMENT_TYPE_MISMATCH,
            "message": (
                f"Expected {requested} but the document was identified as "
                f"{_type_value(detected)}."
            ),
        }],
        timings=timings,
    )


def _unreadable(
    *,
    request_id: str,
    code: str,
    message: str,
    timings: "Timings | None" = None,
) -> dict[str, Any]:
    """The shared shape for a document that produced no usable evidence."""

    return _envelope(
        request_id=request_id,
        status="FAILED",
        document_type=DocumentType.UNKNOWN,
        category=None,
        supported=False,
        extraction=None,
        verification={
            "status": "FAIL",
            "checks": {
                "document_legible": "FAIL",
            },
        },
        ocr_status="FAILED",
        ocr_confidence=0.0,
        classification_status="FAILED",
        classification_confidence=0.0,
        errors=[
            {
                "code": code,
                "message": message,
            }
        ],
        timings=timings,
    )


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _serialise_extraction(
    result: DocumentExtractionResult,
) -> dict[str, Any]:
    """
    Convert the internal document extraction model into the public
    extraction.fields contract.

    Internal field metadata such as OCR confidence and validation remains
    available to the workflow but the outer API contract stays stable.
    """
    fields: dict[str, Any] = {}

    for name, field in (
        result.fields or {}
    ).items():
        value = getattr(
            field,
            "value",
            None,
        )

        if value is not None:
            fields[name] = value

    # HOW WELL EACH FIELD WAS READ, for consumers that need to weigh the
    # value rather than just use it -- KYC folds it into its confidence
    # figure. Kept on a sibling key so `fields` stays exactly the published
    # contract, and NOT published itself: app/agents/los/response.py copies
    # only `fields` onto the response.
    #
    # This is the extractor's own field confidence, not OCR data. No token,
    # box or raw OCR string is exposed here or anywhere downstream of it.
    quality: dict[str, float] = {}
    for name, field in (result.fields or {}).items():
        if getattr(field, "value", None) is None:
            continue
        confidence = getattr(field, "confidence", None)
        if confidence is None:
            continue
        try:
            quality[name] = round(float(confidence), 4)
        except (TypeError, ValueError):
            continue

    payload: dict[str, Any] = {"fields": fields}
    if quality:
        payload["field_quality"] = quality
    return payload


#: The verification layer's internal name for a wrong document type, and the
#: name the API publishes. Renamed at the boundary rather than inside the
#: verifier: DOC_CLASS_MISMATCH describes a document CLASS, which is this
#: service's word, while a client asked for a document TYPE.
_PUBLIC_REASON_CODES = {"DOC_CLASS_MISMATCH": "DOCUMENT_TYPE_MISMATCH"}

#: The caller uploaded the wrong document. Published so a client can tell
#: "this is not the document you asked me for" apart from "this document is
#: unreadable" -- they need different things from the applicant.
DOCUMENT_TYPE_MISMATCH = "DOCUMENT_TYPE_MISMATCH"


def _serialise_identity_verification(
    result: QuickVerification,
    *,
    tokens: list[Any] | None = None,
    quality_report: Any = None,
    extracted_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    The public verification block for an identity document.

    NOW CARRIES SCORE AND CONFIDENCE. It did not, and the fields were
    simply absent from every PAN, licence, passport and voter ID -- the
    reusable scoring framework existed and was wired to the bank-statement
    path only, so a reviewer triaging identity documents had a verdict and
    nothing to rank by.

    `status` IS UNCHANGED AND STILL COMES FROM THE GATES. The scoring
    module returns a verdict of its own and it is deliberately discarded:
    the structural gates in basic.py and the post-extraction rules in
    rules.py decide, exactly as before, and a second opinion computed here
    could only ever disagree with them. The numbers describe the verdict;
    they do not participate in reaching it.
    """
    checks = {
        check.name: (
            "PASS"
            if check.passed
            else "FAIL"
        )
        for check in result.checks
    }

    payload: dict[str, Any] = {
        "status": result.status,
        "checks": checks,
        # Previously dropped here. The verifier recorded exactly why it
        # failed and this serialiser kept only the verdict, so a client was
        # told FAIL with no reason -- including for a document type mismatch,
        # which is the one failure the caller can actually fix.
        #
        # Only on a verdict that is NOT a pass. A passing document also
        # accumulates advisory notes ("SIGNATURE_CAPTION_MISSING"), and
        # publishing those would put reason codes on a clean document, where
        # they read as problems rather than as the diagnostics they are.
        "reason_codes": (
            [
                _PUBLIC_REASON_CODES.get(code, code)
                for code in (result.reason_codes or [])
            ]
            if result.status != "PASS"
            else []
        ),
    }

    payload.update(_identity_score(
        document_class=str(getattr(result.document_class, "value",
                                   result.document_class)),
        verification=result,
        tokens=tokens,
        quality_report=quality_report,
        extracted_fields=extracted_fields,
        passing=result.status == "PASS",
    ))

    return payload


def _identity_score(
    *,
    document_class: str,
    verification: QuickVerification,
    tokens: list[Any] | None,
    quality_report: Any,
    extracted_fields: dict[str, Any] | None,
    passing: bool,
) -> dict[str, Any]:
    """
    The two numbers, and the image-quality notes that explain a non-pass.

    Never raises: a document must not fail to return because a score could
    not be computed. A missing score is reported as absent, which is what
    it was before this existed.
    """
    try:
        from app.agents.verification import identity_checks, rules, scoring

        required = rules._required_fields(document_class)
        aliases = rules._field_aliases(document_class)
        fields = extracted_fields or {}

        # Resolved through the SAME alias map the required-field rule
        # uses. Scoring a field as missing that the rule counts as present
        # would put the score and the verdict at odds on the very document
        # the alias exists for.
        resolved = {
            name: rules._resolve_field(name, fields, aliases)
            for name in required
        }

        assessment = scoring.assess(
            document_class,
            identity_checks.checks_for(
                verification,
                required_fields=required,
                extracted_fields=resolved,
            ),
        )
        published = assessment.public()

        confidence = identity_checks.confidence_for(
            published["verification_confidence"],
            tokens=tokens,
            quality_report=quality_report,
            required_fields=required,
            extracted_fields=resolved,
        )

        block: dict[str, Any] = {
            "verification_score": published["verification_score"],
            "verification_confidence": confidence,
        }

        # IMAGE-QUALITY NOTES ONLY ON A NON-PASS. A passing document
        # carrying DOCUMENT_IMAGE_BLURRY reads as a problem with it, when
        # the blur was recovered and every field validated. These make a
        # REVIEW actionable; they do not annotate success.
        if not passing:
            evidence_codes = identity_checks.evidence_reason_codes(
                quality_report)
            evidence_reasons = identity_checks.evidence_reasons(quality_report)
            if evidence_codes:
                block["evidence_reason_codes"] = evidence_codes
            if evidence_reasons:
                block["reasons"] = evidence_reasons

        return block

    except Exception:  # pragma: no cover - scoring must never break a read
        logger.exception("Identity verification scoring failed")
        return {}


#: per document type: (published key, where it is read from on the FinancialResult)
_PRINTED = {
    "SALARY_SLIP": (("net_pay", "signals.monthly_net_salary"), ("gross_pay", "signals.monthly_gross_salary"),
                    ("pay_period", "detail.pay_period"), ("total_deductions", "detail.total_deductions")),
    "ITR": (("assessment_year", "detail.assessment_year"), ("form_number", "detail.form_number"),
            ("acknowledgement_number", "detail.acknowledgement_number"), ("filing_date", "detail.filing_date"),
            ("total_income", "signals.declared_annual_income"), ("taxes_paid", "detail.taxes_paid")),
    "BANK_STATEMENT": (("closing_balance", "signals.closing_balance"),),
    "SALE_DEED": (("article_type", "detail.article_type"),
                  ("registration_reference", "detail.registration_reference"),
                  # the parties and the property, AS PRINTED -- the property-ownership check reads the buyers
                  # (the current owners) against the application (kyc_gate.property_ownership_match, 2026-10-11)
                  ("buyer_names", "detail.buyer_names"), ("seller_names", "detail.seller_names"),
                  ("property_type", "detail.property_type"), ("district", "detail.district"),
                  ("pin_code", "detail.pin_code")),
}


def _printed_fields(result: FinancialResult) -> dict[str, Any]:
    """The values PRINTED on a financial document (see the call site), never derived analysis."""
    out: dict[str, Any] = {}
    kind = getattr(result.document_type, "value", str(result.document_type))
    for key, where in _PRINTED.get(kind, ()):
        source, _, name = where.partition(".")
        container = result.signals.model_dump(mode="json") if source == "signals" else (result.detail or {})
        value = container.get(name) if isinstance(container, dict) else None
        if value not in (None, "", [], {}):
            out[key] = value
    return out


def _serialise_financial_extraction(
    result: FinancialResult,
    include_detail: bool = True,
    include_signals: bool = True,
) -> dict[str, Any]:
    """
    Keep the unified public contract while preserving all financial
    document-specific fields under extraction.fields.

    `detail` is the specialist parser's full output -- every transaction row
    on a bank statement, which runs to megabytes. It is the one genuinely
    large thing in this response, so callers that want it ask for it.
    """
    fields: dict[str, Any] = {}

    # Explicit normalised fields.
    explicit = {
        "pan": result.pan,
        "name": result.name,
        "account_number_masked":
            result.account_number_masked,
        "employer_name":
            result.employer_name,
        "period_start":
            result.period_start,
        "period_end":
            result.period_end,
        "signals":
            result.signals.model_dump(
                mode="json"
            ),
        # Derived evidence for a later risk engine: counts, sums and minima
        # over the statement's own rows. Absent unless the document supports
        # it. The rows themselves stay in `detail`, which this path does not
        # request.
        "evidence": result.evidence,
        # WHAT THE STATEMENT EVIDENCES ABOUT INCOME, and no more than
        # that. Never a salary figure: this says credits of a similar
        # size arrived in several months, and whether the bank itself
        # labelled them payroll. Financial analysis, so it travels with
        # `signals` and `evidence` and is withheld from FOS with them.
        "income_evidence": result.income_evidence,
    }

    # INCOME ANALYSIS IS A LATER STAGE'S OUTPUT.
    #
    # `signals` carries average monthly credit, net salary and total
    # credits/debits; `evidence` carries derived aggregates for a risk
    # engine. Both are financial ANALYSIS, and a FOS response must not
    # contain them -- the FOS stage verifies that a statement is a readable,
    # coherent document, and has no authority to say anything about income.
    #
    # The credit stage asks for them by leaving this on, which is the
    # default, so /api/v1/los/process is unchanged.
    if not include_signals:
        explicit.pop("signals", None)
        explicit.pop("evidence", None)
        explicit.pop("income_evidence", None)

    for key, value in explicit.items():
        if value is not None:
            fields[key] = value

    # THE SAME VALUE, UNDER THE NAME A READER LOOKS FOR.
    #
    # On a bank statement `name` IS the account holder -- it is called
    # `name` because that is the key cross-document identity reads, so
    # one field serves both. But a caller opening the response looks
    # for "account_holder", finds nothing, and concludes the holder
    # was not extracted; that happened in review.
    #
    # AN ALIAS, NOT A SECOND SOURCE. It is copied from `name` at the
    # point of publication, so the two can never disagree, and it is
    # absent for exactly the statements whose holder is absent.
    # MIRRORED WHENEVER `name` IS PUBLISHED, with no condition of its
    # own. A rule like "copy it when it is non-empty" is a second
    # decision about what counts as a holder, and the two fields would
    # then disagree in exactly the cases where somebody is looking
    # closely.
    if (result.document_type is FinancialDocumentType.BANK_STATEMENT
            and "name" in fields):
        fields["account_holder_name"] = fields["name"]

    # WHAT IS PRINTED ON THE DOCUMENT, at every stage (2026-10-06). A salary
    # slip's net and gross pay, an ITR's assessment year, acknowledgement and
    # total income, a statement's closing balance are the document's own
    # contents -- read, not computed -- and "what does my salary slip say?"
    # showed only the employee and employer names. They are released behind
    # the same verification gate as every other field. Derived ANALYSIS
    # (average monthly credit, total credits/debits, evidence, income evidence)
    # stays with `signals` above and stays withheld from FOS.
    for key, value in _printed_fields(result).items():
        if value not in (None, "", [], {}):
            fields.setdefault(key, value)

    # Document-specific parser output remains nested rather than changing
    # the outer API contract.
    if result.detail and include_detail:
        fields["detail"] = result.detail

    return {
        "fields": fields,
    }


def _serialise_financial_verification(
    result: FinancialResult,
) -> dict[str, Any]:
    """
    The financial verdict, and what it does NOT establish.

    A reconciled statement or a payslip whose arithmetic holds has passed
    INTEGRITY checks. That is not evidence the bank or the employer issued
    it, and nothing here can check that. The verdict therefore carries its
    scope, `authenticity: NOT_ESTABLISHED` and `issuer_verified: false` --
    the same statement every identity document has always carried -- and
    under REQUIRE_EXTERNAL a PASS becomes REVIEW, because the evidence that
    policy asks for does not exist here. See verification/authenticity.py.
    """
    from app.agents.verification import authenticity

    payload = _financial_verdict(result)
    document_type = str(
        getattr(result.document_type, "value", result.document_type) or ""
    ).upper()
    status, codes = authenticity.cap(
        document_type, payload.get("status"), payload.get("reason_codes") or [])
    if status != payload.get("status"):
        # `checks.financial_integrity` keeps the integrity result: the
        # document DID pass its integrity checks. Only the verdict moves,
        # because the verdict is being asked for more than integrity.
        payload["status"] = status
        payload["reason_codes"] = codes
        payload.setdefault("reasons", []).append(
            "No issuer source is configured, so this document cannot be "
            "confirmed as genuinely issued; it needs review.")
    payload.update(authenticity.scope(document_type or "FINANCIAL"))
    return payload


def _financial_verdict(
    result: FinancialResult,
) -> dict[str, Any]:
    """
    The financial verdict, WITH ITS REASONS.

    This used to return a status and a `checks` dict and nothing else -- no
    reason codes at all, because the key did not exist on this path. Every
    bank statement that did not pass therefore came back as:

        verification: REVIEW
        reason_codes: []

    A field officer was told a document needed review and nothing about what
    to do with it. The verdict was usually right; it was simply unexplained,
    and an unexplained REVIEW is one nobody can act on or appeal.

    The verdict itself is unchanged where the evidence is conclusive: a
    reconciliation that demonstrably fails is still a hard gate to FAIL. What
    changed is that an INCONCLUSIVE result now says so, in a sentence a field
    officer can read, with a code a queue can route on.
    """
    from app.agents.verification import financial_checks, scoring

    document_type = str(
        getattr(result.document_type, "value", result.document_type) or ""
    ).upper()

    # A verifier that supplied no named evidence of its own -- ITR and
    # salary slips do not -- is scored from the NORMALISED result instead.
    #
    # THE VERDICT IS UNCHANGED. It is still derived from `verified`,
    # exactly as before, and the scoring module's own status is discarded:
    # these documents produced this verdict before scoring existed and
    # they must produce it after. What is new is that they now carry the
    # two numbers and a reason code, which they did not.
    if not result.verification_checks:
        status = "REVIEW"
        if result.verified is True:
            status = "PASS"
        elif result.verified is False:
            status = "FAIL"

        checks: dict[str, Any] = {"financial_integrity": status}
        if result.verification_note:
            checks["note"] = result.verification_note

        payload: dict[str, Any] = {"status": status, "checks": checks}

        derived = scoring.assess(
            document_type or "FINANCIAL_DOCUMENT",
            financial_checks.checks_for(result),
        )
        published = derived.public()
        payload["verification_score"] = published["verification_score"]
        payload["verification_confidence"] = financial_checks.confidence_for(
            published["verification_confidence"], result,
        )

        if status != "PASS":
            # The derived codes are more specific than the blanket
            # VERIFICATION_INCONCLUSIVE this used to emit for everything:
            # they distinguish a scan awaiting OCR from an unreadable file
            # from an integrity check that ran and failed.
            payload["reason_codes"] = (
                published["reason_codes"] or ["VERIFICATION_INCONCLUSIVE"]
            )
            payload["reasons"] = published["reasons"] or [
                "This document needs review because its verification could "
                "not be completed."
            ]
        return payload

    assessment = scoring.assess(
        # The document's OWN type, not BANK_STATEMENT. Hardcoding the one
        # type that had evidence meant per-type weights configured for any
        # other could never take effect -- a configuration surface that
        # silently did nothing.
        document_type or "BANK_STATEMENT",
        [
            scoring.Check(
                name=c.get("name", ""),
                outcome=c.get("outcome", scoring.Outcome.UNKNOWN),
                weight=float(c.get("weight", 1.0)),
                reason_code=c.get("reason_code"),
                reason=c.get("reason"),
                hard_gate=bool(c.get("hard_gate")),
                gate_verdict=c.get("gate_verdict", scoring.FAIL),
            )
            for c in result.verification_checks
        ],
    )

    published = assessment.public()
    return {
        "status": assessment.status,
        "checks": {"financial_integrity": assessment.status},
        "verification_score": published["verification_score"],
        "verification_confidence": published["verification_confidence"],
        "reason_codes": published["reason_codes"],
        "reasons": published["reasons"],
    }


def _required_invalid(extraction) -> list[str]:
    """The REQUIRED fields of an extraction that were read but failed validation (2026-12-04 audit, VERIFY parity)."""
    try:
        from app.agents.document_agent import pipeline as _pipeline
        from app.agents.document_agent.schemas import ValidationStatus as _VS

        return [name for name, (_v, required) in _pipeline._spec_for(extraction).items()
                if required and (f := extraction.fields.get(name)) is not None and f.validation is _VS.INVALID]
    except Exception:  # noqa: BLE001 - nothing known about the fields: no downgrade from here
        return []


def _identity_status(
    *,
    verification: QuickVerification,
    extraction: DocumentExtractionResult | None,
) -> str:
    """Resolve the public status for an identity-document workflow."""

    verification_status = getattr(
        verification.status,
        "value",
        verification.status,
    )

    if verification_status == "FAIL":
        return "REJECTED"

    if verification_status == "REVIEW":
        return "REVIEW"

    if extraction is None:
        return "SUCCESS"

    extraction_status = getattr(
        extraction.status,
        "value",
        extraction.status,
    )

    if extraction_status == "SUCCESS":
        return "SUCCESS"

    if extraction_status == "PARTIAL":
        return "PARTIAL"

    return "REJECTED"


def _overall_status_identity(
    extraction: DocumentExtractionResult,
    verification: QuickVerification,
) -> str:
    """
    Resolve the public workflow status.

    SUCCESS:
        Extraction and verification are usable.

    REVIEW:
        Document is potentially valid but evidence is incomplete or uncertain.

    REJECTED:
        Structural verification failed.

    FAILED:
        Processing itself failed.
    """
    if verification.status == "FAIL":
        return "REJECTED"

    if extraction.status is DocumentStatus.FAILED:
        return "FAILED"

    if (
        verification.status == "REVIEW"
        or extraction.status
        is DocumentStatus.PARTIAL
    ):
        return "REVIEW"

    return "SUCCESS"


def _overall_status_financial(
    result: FinancialResult,
) -> str:
    if result.status.value == "FAILED":
        return "FAILED"

    if result.status.value == "UNSUPPORTED":
        return "REJECTED"

    if (
        result.status.value == "PARTIAL"
        or result.status.value == "REQUIRES_OCR"
    ):
        return "REVIEW"

    if result.verified is False:
        return "REJECTED"

    if result.verified is None:
        return "REVIEW"

    return "SUCCESS"


# ---------------------------------------------------------------------------
# Financial workflow
# ---------------------------------------------------------------------------

def _financial_response(
    path: str,
    *,
    document_class: DocumentClass,
    classification_confidence: float,
    operation: str,
    request_id: str,
    ocr_status: str,
    ocr_confidence: float,
    timings: "Timings | None" = None,
    include_detail: bool = True,
    include_signals: bool = True,
    requested_class: str | None = None,
) -> dict[str, Any]:
    """
    Delegate financial extraction to the existing Financial Agent.

    This workflow deliberately does not reimplement bank statement, ITR,
    salary slip or sale deed extraction. Those remain owned by their
    specialised parsers; this function only routes and normalises.

    THE EXPECTED-TYPE CHECK LIVES HERE, not at the four call sites that reach
    this function -- one image route and three PDF routes. It was previously
    at none of them: a bank statement uploaded against expected_types=PAN came
    back REVIEW with no reason code, telling the caller the document was
    uncertain when in fact they had sent the wrong one. Enforcing it at the
    single point every route passes through is what stops the four from
    drifting apart again.
    """

    timings = timings or Timings()

    # Before the parser runs, so the wrong specialist never executes and no
    # fields are released against a slot the caller did not ask for.
    mismatch = _requested_class_mismatch(requested_class, document_class)
    if mismatch is not None:
        return _type_mismatch_response(
            request_id=request_id,
            detected=document_class,
            requested=mismatch,
            classification_confidence=classification_confidence,
            ocr_confidence=ocr_confidence,
            timings=timings,
        )

    financial_result = _timed(
        timings, "extraction_ms",
        process_financial_document,
        path,
        document_type=_CLASS_TO_FINANCIAL_TYPE.get(document_class),
    )

    verification = _serialise_financial_verification(
        financial_result
    )

    # VERIFY never exposes extraction, and EXTRACT exposes it only behind a
    # verification PASS -- the same gate the identity route applies.
    extraction: dict[str, Any] | None = None

    if operation == "EXTRACT" and verification["status"] == "PASS":
        extraction = _serialise_financial_extraction(
            financial_result,
            include_detail=include_detail,
            include_signals=include_signals,
        )

    return _envelope(
        request_id=request_id,
        status=_overall_status_financial(financial_result),
        document_type=document_class,
        category="FINANCIAL",
        supported=(
            financial_result.status.value != "UNSUPPORTED"
        ),
        extraction=extraction,
        verification=verification,
        ocr_status=ocr_status,
        ocr_confidence=ocr_confidence,
        classification_status="SUCCESS",
        classification_confidence=classification_confidence,
        errors=_financial_reasons(financial_result),
        timings=timings,
    )


def _financial_reasons(
    financial_result: FinancialResult,
) -> list[dict[str, str]]:
    """
    Structured reasons for a financial outcome.

    Previously only `errors` were surfaced. A scanned statement produces no
    errors -- it produces a WARNING saying it has no text layer and needs to
    be routed to OCR -- so the caller received REVIEW with zero fields and an
    empty reason list, which reads as "we looked and found nothing" rather
    than "this is a scan we have not read yet". Those are different answers
    and a queueing caller has to tell them apart.
    """
    reasons = [
        {"code": "FINANCIAL_PROCESSING_ERROR", "message": error}
        for error in financial_result.errors
    ]

    status_value = financial_result.status.value

    if status_value == "REQUIRES_OCR":
        digital = str((financial_result.detail or {}).get("source_kind") or "") in (
            "DIGITAL", "MIXED")
        reasons.append(
            {
                "code": "REQUIRES_OCR",
                "message": (
                    "This statement is too long to read within the upload. "
                    "It has been queued and is read in full in the background."
                    if digital else
                    "This statement is a scan with no text layer. It has not "
                    "been read; route it to the asynchronous OCR queue."
                ),
            }
        )
    elif status_value == "UNSUPPORTED":
        reasons.append(
            {
                "code": "FINANCIAL_DOCUMENT_UNSUPPORTED",
                "message": (
                    financial_result.warnings[0]
                    if financial_result.warnings
                    else "This document could not be identified as a "
                    "supported financial document."
                ),
            }
        )

    if status_value != "SUCCESS":
        # Warnings explain why something is short of success. On a SUCCESS
        # they are commentary -- "28 rows were re-derived from the running
        # balance" is worth logging, but surfacing it as a review reason on a
        # result that did succeed invites a reviewer to look for a problem
        # that is not there.
        reasons.extend(
            {"code": "FINANCIAL_REVIEW_REASON", "message": warning}
            for warning in financial_result.warnings
        )

    if not reasons and status_value != "SUCCESS":
        # A non-success outcome must never be unexplained: whatever sent it
        # to review is what the reviewer needs to see.
        reasons.append(
            {
                "code": "FINANCIAL_REVIEW_REASON",
                "message": (
                    f"Financial extraction ended as {status_value} without "
                    "usable figures."
                ),
            }
        )

    return reasons


# ---------------------------------------------------------------------------
# Identity response
# ---------------------------------------------------------------------------

def _identity_response(
    *,
    request_id: str,
    operation: str,
    document_class: DocumentClass,
    classification_confidence: float,
    verification: QuickVerification | None,
    recognition_result: DocumentExtractionResult | None,
    ocr_confidence: float,
    supported_when_unverified: bool,
    extra_errors: list[dict[str, Any]],
    timings: "Timings | None" = None,
    # EVIDENCE FOR THE CONFIDENCE FIGURE, not for the verdict. Optional so
    # every existing caller keeps working unchanged; a caller that does
    # not supply them gets a confidence computed from conclusiveness
    # alone, which is what the scoring module did before.
    tokens: list[Any] | None = None,
    quality_report: Any = None,
) -> dict[str, Any]:
    """
    Build the identity response, applying the VERIFY/EXTRACT gate.

    The gate is unchanged and deliberate: VERIFY never returns extraction, and
    EXTRACT returns it only when verification is PASS. REVIEW and FAIL both
    return a null extraction.

    `verification` is None when the class is switched off through
    VERIFICATION_ENABLED_<CLASS>. That is reported as SKIPPED and still
    returns a null extraction -- a document nothing has checked never yields
    fields.
    """

    timings = timings or Timings()

    document_type = _CLASS_TO_TYPE.get(
        document_class,
        DocumentType.UNKNOWN,
    )

    if verification is None:
        return _envelope(
            request_id=request_id,
            status="REVIEW",
            document_type=document_type,
            category="IDENTITY",
            supported=supported_when_unverified,
            extraction=None,
            verification={
                "status": "SKIPPED",
                "checks": {},
            },
            ocr_status="SUCCESS",
            ocr_confidence=ocr_confidence,
            classification_status="SUCCESS",
            timings=timings,
            classification_confidence=classification_confidence,
            errors=extra_errors
            + [
                {
                    "code": "VERIFICATION_DISABLED",
                    "message": (
                        "Structural verification is switched off for "
                        f"{document_class.value}. Extraction stays withheld "
                        "because it is gated on a verification PASS."
                    ),
                }
            ],
        )

    _two_documents_not_the_wrong_one(verification, recognition_result)

    if operation == "VERIFY":
        verify_payload = _serialise_identity_verification(verification)
        verify_status = _identity_status(verification=verification, extraction=None)
        # the photo-level findings hold for VERIFY too (review 2026-12-02): two documents in the photo, or pages that
        # disagree, are never a pass -- with or without the fields
        downgrade = []
        if _multiple_documents(recognition_result):
            downgrade.append(MULTIPLE_DOCUMENTS_IN_IMAGE)
        if any(str(w).startswith("pages_disagree=") for w in (getattr(recognition_result, "warnings", None) or [])):
            downgrade.append(PAGES_DISAGREE)
        if _repaired_identifiers(recognition_result):
            downgrade.append(IDENTIFIER_REPAIRED)
        if _captioned_blank(recognition_result):
            downgrade.append("REQUIRED_FIELD_MISSING")
        if downgrade and verify_payload.get("status") == "PASS":
            verify_payload["status"] = "REVIEW"
            verify_payload["reason_codes"] = list(verify_payload.get("reason_codes") or []) + downgrade
            # A REVIEW NAMES THE CHECK IT FAILED (2026-12-14): every check read PASS on a REVIEW.
            verify_payload["checks"] = {**(verify_payload.get("checks") or {}),
                                        **{_DOWNGRADE_CHECKS[c]: "FAIL" for c in downgrade if c in _DOWNGRADE_CHECKS}}
            verify_status = "REVIEW"
        elif (MULTIPLE_DOCUMENTS_IN_IMAGE in downgrade and verify_payload.get("status") == "REVIEW"
                and MULTIPLE_DOCUMENTS_IN_IMAGE not in (verify_payload.get("reason_codes") or [])):
            # in review for something else already: the second document is still named
            verify_payload["reason_codes"] = list(verify_payload.get("reason_codes") or []) + [
                MULTIPLE_DOCUMENTS_IN_IMAGE]
            verify_payload["checks"] = {**(verify_payload.get("checks") or {}),
                                        _DOWNGRADE_CHECKS[MULTIPLE_DOCUMENTS_IN_IMAGE]: "FAIL"}
        if (_multiple_documents(recognition_result) and verify_payload.get("status") != "FAIL"
                and _multiple_documents_verdict(str(verify_payload.get("status"))) == "FAIL"):
            verify_payload["status"] = "FAIL"
            codes = list(verify_payload.get("reason_codes") or [])
            verify_payload["reason_codes"] = codes + ([MULTIPLE_DOCUMENTS_IN_IMAGE]
                                                      if MULTIPLE_DOCUMENTS_IN_IMAGE not in codes else [])
            verify_payload["checks"] = {**(verify_payload.get("checks") or {}),
                                        _DOWNGRADE_CHECKS[MULTIPLE_DOCUMENTS_IN_IMAGE]: "FAIL"}
            verify_status = "REJECTED"
        # THE SAME POST-EXTRACTION RULES AS EXTRACT (2026-12-04 negative-test audit): a VERIFY used to stop at the
        # structural verdict, so a future date of birth, an under-age holder, an unknown licence state code, a
        # missing name / date of birth or an invalid PAN holder type PASSed here while EXTRACT refused them. The fields
        # are read for the rules only -- VERIFY still returns none. Only ever downgrades.
        if verify_payload.get("status") == "PASS" and recognition_result is not None:
            from app.agents.verification import rules as _rules

            try:
                ruled, codes, _detail = _rules.apply(
                    document_class=_type_value(document_class),
                    status="PASS",
                    fields=(_serialise_extraction(recognition_result) or {}).get("fields") or {},
                    reason_codes=list(verify_payload.get("reason_codes") or []),
                )
            except Exception:  # noqa: BLE001 - a rule that cannot run never turns a verdict into a crash
                logger.warning("post-extraction rules unavailable on VERIFY", exc_info=True)
                ruled, codes = "REVIEW", list(verify_payload.get("reason_codes") or []) + ["RULES_UNAVAILABLE"]
            if ruled == "PASS":
                # a REQUIRED field read but INVALID (a passport MRZ whose check digits fail): EXTRACT holds it back as
                # incomplete; VERIFY says the same -- REVIEW, never a PASS. Optional fields are not looked at.
                invalid = _required_invalid(recognition_result)
                if invalid:
                    ruled, codes = "REVIEW", codes + ["REQUIRED_FIELD_INVALID"]
            if ruled != "PASS":
                verify_payload["status"] = ruled
                verify_payload["reason_codes"] = codes
                verify_status = "REJECTED" if ruled == "FAIL" else "REVIEW"
        if verify_payload.get("status") == "REVIEW":                 # the same retake policy as EXTRACT
            retake, retake_codes, _ = _retake_policy("REVIEW", list(verify_payload.get("reason_codes") or []), {},
                                                     quality_report)
            if retake == "FAIL":
                verify_payload["status"], verify_payload["reason_codes"], verify_status = "FAIL", retake_codes, "REJECTED"
        return _envelope(
            request_id=request_id,
            status=verify_status,
            document_type=document_type,
            category="IDENTITY",
            supported=supported_when_unverified,
            extraction=None,
            verification=verify_payload,
            ocr_status="SUCCESS",
            ocr_confidence=ocr_confidence,
            classification_status="SUCCESS",
            classification_confidence=classification_confidence,
            errors=extra_errors,
            timings=timings,
        )

    address_page = _passport_address_page(verification, recognition_result)
    if address_page is not None:
        return address_page(
            request_id=request_id, document_type=document_type, supported=supported_when_unverified,
            ocr_confidence=ocr_confidence, classification_confidence=classification_confidence,
            errors=extra_errors, timings=timings, quality_report=quality_report)

    if verification.status == "REVIEW" and recognition_result is not None:
        # A REVIEW (photo / part of the card not found) MUST NOT HIDE A FAIL THE FIELDS PROVE (2026-12-16 hard test: an
        # expired licence with no photograph found was REVIEW, its DOCUMENT_EXPIRED never reported): the field rules
        # run on what was read, and a FAIL there rejects the document with both reasons.
        try:
            from app.agents.verification import rules as _rules

            _fields = (_serialise_extraction(recognition_result) or {}).get("fields") or {}
            _ruled, _codes, _detail = _rules.apply(
                document_class=_type_value(document_class), status="PASS", fields=_fields, reason_codes=[])
        except Exception:  # noqa: BLE001 - the REVIEW stands
            _ruled, _codes, _detail = "PASS", [], {}
        if _ruled == "FAIL":
            verification.status = "FAIL"
            for _code in _codes:
                if _code not in verification.reason_codes:
                    verification.reason_codes.append(_code)
            extra_errors = list(extra_errors or []) + [
                {"code": f["code"], "message": f["detail"]} for f in (_detail.get("findings") or [])]
    if recognition_result is not None:
        # ONE DOCUMENT PER SLOT, ALSO ON THE REVIEW PATH (2026-12-16: a PAN + Aadhaar A4 scan went to REVIEW for the
        # signature -- the multiple-documents check ran only for a PASS): another document's own identifier on the
        # page rejects it, whatever else is in review
        if verification.status == "REVIEW" and _multiple_documents(recognition_result):
            verification.status = _multiple_documents_verdict("REVIEW")
            if MULTIPLE_DOCUMENTS_IN_IMAGE not in verification.reason_codes:
                verification.reason_codes.append(MULTIPLE_DOCUMENTS_IN_IMAGE)
            extra_errors = list(extra_errors or []) + [{"code": MULTIPLE_DOCUMENTS_IN_IMAGE, "message": "More than "
                                                        "one document is in the photo; upload a photo of one document."}]
    if verification.status != "PASS" or recognition_result is None:
        return _envelope(
            request_id=request_id,
            # 2026-12-09 audit: a structural REVIEW (could not establish, poor scan) was reported as REJECTED -- the
            # customer was asked to re-upload a genuine document; a person reviews it instead
            status="REVIEW" if verification.status == "REVIEW" else "REJECTED",
            document_type=document_type,
            category="IDENTITY",
            supported=supported_when_unverified,
            extraction=None,
            verification=_serialise_identity_verification(verification),
            ocr_status="SUCCESS",
            ocr_confidence=ocr_confidence,
            classification_status="SUCCESS",
            classification_confidence=classification_confidence,
            errors=extra_errors,
            timings=timings,
        )

    extraction = recognition_result

    # The verification classifier decides the public type because it covers
    # financial classes too; the extraction pipeline fills in only when the
    # verifier could not name the document at all.
    resolved_class = document_class

    if (
        resolved_class is DocumentClass.UNKNOWN
        and extraction.document_type is not DocumentType.UNKNOWN
    ):
        resolved_class = _TYPE_TO_CLASS.get(
            extraction.document_type,
            DocumentClass.UNKNOWN,
        )

    errors = list(extra_errors)

    supported = extraction.document_type is not DocumentType.UNKNOWN
    status = _overall_status_identity(extraction, verification)

    if resolved_class in _EXTERNAL_ONLY_CLASSES:
        # Recognised, and deliberately not extracted here. Aadhaar is verified
        # through the external verification service, not by reading the card:
        # this codebase has no Aadhaar extractor and must not grow one.
        #
        # Reported as REVIEW rather than SUCCESS because nothing was
        # established about the document. The generic extractor error is
        # dropped -- "could not be identified from OCR content" is untrue and
        # misleading when the class WAS identified and extraction was never
        # attempted.
        status = "REVIEW"
        errors = [
            error
            for error in errors
            if error.get("code") != "DOCUMENT_PROCESSING_ERROR"
        ]
        errors.append(
            {
                "code": "EXTERNAL_VERIFICATION_REQUIRED",
                "message": (
                    f"{resolved_class.value} is verified through the external "
                    "verification service. No fields are extracted from the "
                    "document here, and none of its contents are established."
                ),
            }
        )
    else:
        errors.extend(
            {
                "code": "DOCUMENT_PROCESSING_ERROR",
                "message": error,
            }
            for error in extraction.errors
        )

        if status == "SUCCESS" and not supported:
            # Verification checks the document is legible and well formed;
            # they can all pass on a document no extractor can read. Calling
            # that SUCCESS reports an empty result as a completed one.
            status = "REVIEW"

    # ------------------------------------------------------------------
    # POST-EXTRACTION VALIDATION
    #
    # Structural verification has passed, which means the document is legible,
    # correctly classified and carries an identifier of the right shape. That
    # is the point at which this used to stop -- and it is why every readable
    # PAN in the sample corpus reached PASS, including a photograph of a
    # screen.
    #
    # The rules below need the EXTRACTED fields, which is why they could not
    # run inside verification: required fields present, the identifier's own
    # internal structure, consistency between fields, plausible dates. They
    # may only DOWNGRADE the verdict.
    #
    # A downgrade WITHDRAWS the extraction as well. The gate's rule is that
    # fields are released only behind a pass, and a verdict that is no longer
    # a pass must not keep the fields it was granted while it was one.
    # ------------------------------------------------------------------
    serialised_extraction = _serialise_extraction(extraction)

    # Serialised FIRST, so the score can be told which fields actually
    # arrived. Scoring a document before knowing what was extracted from
    # it would report field coverage of zero on a complete document.
    verification_payload = _serialise_identity_verification(
        verification,
        tokens=tokens,
        quality_report=quality_report,
        extracted_fields=(serialised_extraction or {}).get("fields") or {},
    )

    from app.agents.verification import rules as _rules

    fields = (serialised_extraction or {}).get("fields") or {}
    ruled_status, ruled_codes, rule_detail = _rules.apply(
        document_class=_type_value(resolved_class),
        status=verification.status,
        fields=fields,
        reason_codes=list(verification_payload.get("reason_codes") or []),
    )

    verification_payload["authenticity"] = rule_detail.get("authenticity")
    # WHAT THE VERDICT RESTS ON: format and field consistency, never
    # issuance. rules.apply already caps a PASS under REQUIRE_EXTERNAL.
    if rule_detail.get("authenticity"):
        from app.agents.verification import authenticity as _authenticity

        _scope = _authenticity.scope(_type_value(resolved_class))
        verification_payload["verification_scope"] = _scope["verification_scope"]
        verification_payload["issuer_verified"] = False
    if rule_detail.get("advisories"):
        # Reported beside the verdict, deliberately NOT in reason_codes: a
        # note on a clean document reads as a problem with it.
        verification_payload["advisories"] = [
            a["code"] for a in rule_detail["advisories"]
        ]
    # TWO DOCUMENTS IN ONE PHOTO (hard negative test 2026-12-01): another identity document's own identifier is on
    # the page, so the fields may be mixed between two people -- never a pass; the photo of one document is asked.
    # a slot holds ONE document -- PAN + anything else in the PAN slot, DL + PAN in the DL slot -> REVIEW whatever the
    # fields read (owner 2026-12-23; DOCUMENT_MULTIPLE_DOCUMENTS_VERDICT=FAIL rejects, the rule of 2026-12-14)
    if ruled_status != "FAIL" and _multiple_documents(recognition_result):
        ruled_status = _multiple_documents_verdict(ruled_status)
        ruled_codes = list(ruled_codes) + [MULTIPLE_DOCUMENTS_IN_IMAGE]
        rule_detail = {**rule_detail, "findings": list(rule_detail.get("findings") or []) + [{
            "code": MULTIPLE_DOCUMENTS_IN_IMAGE,
            "detail": "More than one document is in the photo; upload a photo of one document."}]}
    # A CAPTION PRINTED WITH NO VALUE UNDER IT (owner 2026-12-14): "Father's Name" / "S/D/W of" on the card and nothing
    # read for it -- erased or cut -- is never a pass (documents.yaml required_when_captioned)
    blank = _captioned_blank(recognition_result)
    if ruled_status == "PASS" and blank:
        ruled_status = "REVIEW"
        ruled_codes = list(ruled_codes) + ["REQUIRED_FIELD_MISSING"]
        rule_detail = {**rule_detail, "findings": list(rule_detail.get("findings") or []) + [{
            "code": "REQUIRED_FIELD_MISSING",
            "detail": "The card prints a caption with no value under it: " + ", ".join(blank) + "."}]}
    # THE PAGES OF ONE DOCUMENT DISAGREE (review 2026-12-02, P0): a passport's data page and address page carry
    # different numbers -- two passports, or a misread -- never a pass
    disagree = [str(w).split("=", 1)[1] for w in (getattr(recognition_result, "warnings", None) or [])
                if str(w).startswith("pages_disagree=")]
    if ruled_status == "PASS" and disagree:
        ruled_status = "REVIEW"
        ruled_codes = list(ruled_codes) + [PAGES_DISAGREE]
        rule_detail = {**rule_detail, "findings": list(rule_detail.get("findings") or []) + [{
            "code": PAGES_DISAGREE,
            "detail": "The pages of this document show different values for: " + ", ".join(disagree) + "."}]}
    # AN IDENTIFIER THE LOOK-ALIKE REPAIR PRODUCED (2026-12-09): never a pass unseen -- a person compares it with the
    # card (a tampered EPIC "AB12345678" was repaired into "ABI2345678" and PASSED)
    repaired = _repaired_identifiers(recognition_result)
    if ruled_status == "PASS" and repaired:
        ruled_status = "REVIEW"
        ruled_codes = list(ruled_codes) + [IDENTIFIER_REPAIRED]
        rule_detail = {**rule_detail, "findings": list(rule_detail.get("findings") or []) + [{
            "code": IDENTIFIER_REPAIRED,
            "detail": "The number was read with a look-alike character corrected (" + ", ".join(repaired)
                      + "); compare it with the card."}]}
    # RETAKE = REJECT (owner 2026-12-14, after the industry practice: Veriff / Onfido / Jumio ask for a new image when
    # the photo cannot be verified): a document that would go to a person ONLY because the photo is unusable --
    # severely blurred, dark, glared, too small, or cut off with a required value missing -- is REJECTED with a retake
    # hint, not parked for a reviewer. A readable photo with a minor quality note still passes.
    ruled_status, ruled_codes, rule_detail = _retake_policy(ruled_status, ruled_codes, rule_detail, quality_report)
    if ruled_status != verification.status:
        verification_payload["status"] = ruled_status
        verification_payload["reason_codes"] = ruled_codes
        if isinstance(verification_payload.get("checks"), dict) or verification_payload.get("checks") is None:
            verification_payload["checks"] = {**(verification_payload.get("checks") or {}),
                                              **{_DOWNGRADE_CHECKS[c]: "FAIL" for c in ruled_codes
                                                 if c in _DOWNGRADE_CHECKS}}
        serialised_extraction = None
        status = "REJECTED" if ruled_status == "FAIL" else "REVIEW"
        errors.extend(
            {"code": finding["code"], "message": finding["detail"]}
            for finding in rule_detail.get("findings", [])
        )

    envelope = _envelope(
        request_id=request_id,
        status=status,
        document_type=(
            resolved_class
            if resolved_class is not DocumentClass.UNKNOWN
            else "UNKNOWN"
        ),
        category=_document_class_to_category(resolved_class),
        supported=supported,
        extraction=serialised_extraction,
        verification=verification_payload,
        ocr_status="SUCCESS",
        ocr_confidence=ocr_confidence,
        classification_status=(
            "SUCCESS"
            if resolved_class is not DocumentClass.UNKNOWN
            else "FAILED"
        ),
        classification_confidence=classification_confidence,
        errors=errors,
        timings=timings,
    )
    envelope.update(_capture_and_review(
        verdict=str((verification_payload or {}).get("status") or status),
        quality_report=quality_report, result=recognition_result))
    return envelope


PASSPORT_DATA_PAGE_NEEDED = "PASSPORT_DATA_PAGE_NEEDED"
PAGES_DISAGREE = "DOCUMENT_PAGES_DISAGREE"
#: what the structural verifier says about a passport page that is not the data page -- it has no expiry, no MRZ
#: and no signature caption by design; these are replaced by PASSPORT_DATA_PAGE_NEEDED on the address page
_DATA_PAGE_ONLY_REASONS = {"EXPIRY_NOT_ESTABLISHED", "SIGNATURE_CAPTION_MISSING", "MRZ_CHECK_DIGIT_FAILED"}


def _passport_address_page(verification: Any, result: Any):
    """THE PASSPORT'S ADDRESS PAGE ALONE (owner 2026-12-02: "fields do + REVIEW"): its fields (father / mother /
    spouse, address, PIN, file number, passport number) are returned with status REVIEW and the reason
    PASSPORT_DATA_PAGE_NEEDED -- the expiry is on the data page, so it is never a pass on its own. Only when the
    structural verdict is REVIEW for data-page reasons alone (never over a FAIL), and the page's required fields
    (number, address) were read. Returns a builder of the envelope, or None (the usual path)."""
    if result is None or getattr(result, "document_type", None) is not DocumentType.PASSPORT:
        return None
    page = (result.fields or {}).get("page")
    if page is None or page.value != "ADDRESS" or verification.status != "REVIEW":
        return None
    if any(not (result.fields.get(n) and result.fields[n].value) for n in ("passport_number", "address")):
        return None
    reasons = [str(r) for r in (getattr(verification, "reasons", None) or getattr(verification, "reason_codes", None)
                                or [])]
    other = [r for r in reasons if r not in _DATA_PAGE_ONLY_REASONS]
    if other:
        return None          # REVIEW for anything besides the data page's absence (review 2026-12-02): the usual path

    def build(*, request_id, document_type, supported, ocr_confidence, classification_confidence, errors, timings,
              quality_report):
        payload = _serialise_identity_verification(verification)
        payload["status"] = "REVIEW"
        payload["reason_codes"] = [PASSPORT_DATA_PAGE_NEEDED, *other]
        payload["reasons"] = ["This is the passport's address page: its details are read, but the passport's "
                              "expiry is on the data page (photo + MRZ). Upload the data page as well."]
        payload["verification_scope"] = "PASSPORT_ADDRESS_PAGE"
        checks = dict(payload.get("checks") or {})
        checks.pop("signature_present", None)            # the address page carries no signature by design
        payload["checks"] = checks
        envelope = _envelope(
            request_id=request_id, status="REVIEW", document_type=document_type, category="IDENTITY",
            supported=supported, extraction=_serialise_extraction(result), verification=payload,
            ocr_status="SUCCESS", ocr_confidence=ocr_confidence, classification_status="SUCCESS",
            classification_confidence=classification_confidence,
            errors=list(errors) + [{"code": PASSPORT_DATA_PAGE_NEEDED,
                                    "message": "Passport address page: upload the data page (photo + MRZ) too."}],
            timings=timings)
        envelope.update(_capture_and_review(verdict="REVIEW", quality_report=quality_report, result=result))
        return envelope

    return build


MULTIPLE_DOCUMENTS_IN_IMAGE = "MULTIPLE_DOCUMENTS_IN_IMAGE"


def _scan_every_page() -> bool:
    """An identity PDF's later pages are read even after the first resolved the card (env DOCUMENT_SCAN_EVERY_PAGE,
    default true; owner 2026-12-14): a PAN slot given "PAN then Aadhaar" as one PDF was VERIFIED from page 1 alone.
    A later page holding another document's identifier makes the file MULTIPLE_DOCUMENTS_IN_IMAGE. Bounded by the
    PDF page limit; later pages run without the escalation passes."""
    return (os.getenv("DOCUMENT_SCAN_EVERY_PAGE", "true") or "true").strip().lower() not in {"false", "0", "no", "off"}


#: THE ONE DECISION POLICY over every path's answer (owner 2026-12-14; Veriff / Onfido / Jumio practice):
#:   REJECTED  worst case only -- another / a wrong document, the card cut off, the photo unreadable (blur, blank,
#:             dark, glare) -- the customer uploads again (RETAKE_REQUIRED says so)
#:   REVIEW    readable, the right document, whole -- but something needs a person (a value missing / inconsistent)
#:   SUCCESS   every check passed
_UNREADABLE_CODES = {"DOC_ILLEGIBLE", "PAGE_BLANK", "DOC_UNREADABLE", "OCR_EMPTY"}
_CUT_CODES = {"PAN_CARD_INCOMPLETE", "DOCUMENT_CUT_OFF"}


def _final_policy(envelope: Any, requested_class: str | None) -> Any:
    """REVIEW / FAILED -> REJECTED when the photo is unreadable or the card is cut (env DOCUMENT_RETAKE_IS_REJECT,
    default true). Identity documents only (PAN / DL / voter / passport); financial documents keep their own rules.
    Fields are withheld on a rejection, as on every non-pass."""
    if not isinstance(envelope, dict):
        return envelope
    if (os.getenv("DOCUMENT_RETAKE_IS_REJECT", "true") or "true").strip().lower() in {"false", "0", "no", "off"}:
        return envelope
    status = str(envelope.get("status") or "").upper()
    if status not in {"REVIEW", "FAILED"}:
        return envelope
    doc = str((envelope.get("document") or {}).get("type") or requested_class or "").upper()
    wanted = str(requested_class or "").strip().upper()
    identity = {c.value for c in _IDENTITY_CLASSES}
    if doc not in identity and wanted not in identity:
        return envelope
    ver = envelope.get("verification") or {}
    codes = list(ver.get("reason_codes") or [])
    if status == "REVIEW" and MULTIPLE_DOCUMENTS_IN_IMAGE in codes:                 # two documents: a person looks
        return envelope
    errors = [str(e.get("code")) for e in envelope.get("errors") or [] if isinstance(e, dict)]
    unreadable = (set(codes) | set(errors)) & _UNREADABLE_CODES
    cut = set(codes) & _CUT_CODES
    if not (unreadable or cut):
        return envelope
    if status == "FAILED" and not unreadable:
        return envelope                                   # a technical failure stays a failure
    why = "the card is cut off" if cut and not unreadable else "the photo cannot be read (blurred, blank or dark)"
    envelope = dict(envelope)
    envelope["status"] = "REJECTED"
    envelope["extraction"] = None
    envelope["verification"] = {**ver, "status": "FAIL",
                                "reason_codes": codes + [c for c in (RETAKE_REQUIRED,) if c not in codes]}
    envelope["errors"] = list(envelope.get("errors") or []) + [
        {"code": RETAKE_REQUIRED, "message": f"Upload a new, clear photo of the whole document: {why}."}]
    capture = dict(envelope.get("capture") or {})
    capture.update({"retake_recommended": True,
                    "hint": "Retake the photo: the whole document inside the frame, flat, in good light, sharp."})
    envelope["capture"] = capture
    return envelope


#: reason codes that say a required value could not be read -- with a cut-off photo, the card is incomplete
_INCOMPLETE_CODES = {"REQUIRED_FIELD_MISSING", "IDENTIFIER_NOT_FOUND", "PAN_CARD_INCOMPLETE", "FIELDS_INCOMPLETE"}
RETAKE_REQUIRED = "RETAKE_REQUIRED"
DOCUMENT_CUT_OFF = "DOCUMENT_CUT_OFF"


def _retake_policy(status: str, codes: list, detail: dict, quality_report: Any) -> tuple[str, list, dict]:
    """REVIEW -> FAIL when the photo itself is unusable (env DOCUMENT_RETAKE_IS_REJECT, default true): a SEVERE
    quality finding (SEVERELY_BLURRY, TOO_DARK, OVEREXPOSED, SEVERE_GLARE, LOW_RESOLUTION, LOW_CONTRAST), or the
    card cut off (PARTIALLY_CROPPED) with a required value missing. PASS and FAIL are never changed."""
    if str(status).upper() != "REVIEW":
        return status, codes, detail
    if MULTIPLE_DOCUMENTS_IN_IMAGE in (codes or []):            # two documents: a person looks, whatever the photo
        return status, codes, detail
    if (os.getenv("DOCUMENT_RETAKE_IS_REJECT", "true") or "true").strip().lower() in {"false", "0", "no", "off"}:
        return status, codes, detail
    if quality_report is None or not getattr(quality_report, "analysed", False):
        return status, codes, detail
    from app.agents.document_agent import quality as image_quality

    findings = list(getattr(quality_report, "findings", ()) or ())
    severe = sorted({str(f.reason_code) for f in findings
                     if getattr(f, "severity", None) == image_quality.SEVERE and getattr(f, "reason_code", None)})
    cropped = any(str(getattr(f, "reason_code", "")) == "PARTIALLY_CROPPED" for f in findings)
    cut = cropped and bool(set(codes or []) & _INCOMPLETE_CODES)
    if not (severe or cut):
        return status, codes, detail
    why = severe + ([DOCUMENT_CUT_OFF] if cut else [])
    new_codes = list(codes or []) + [c for c in why + [RETAKE_REQUIRED] if c not in (codes or [])]
    text = ("The photo cannot be verified (" + ", ".join(why).lower().replace("_", " ")
            + "); upload a clear photo of the whole document.")
    detail = {**(detail or {}), "findings": list((detail or {}).get("findings") or []) + [
        {"code": RETAKE_REQUIRED, "detail": text}]}
    return "FAIL", new_codes, detail


def _defer_scanned_statement_ocr() -> bool:
    """env DOCUMENT_DEFER_SCANNED_STATEMENT_OCR (default true): a scanned bank statement goes to the OCR queue
    without an in-request OCR pass."""
    return (os.getenv("DOCUMENT_DEFER_SCANNED_STATEMENT_OCR", "true") or "true").strip().lower() not in {
        "false", "0", "no", "off"}


def _multiple_documents_verdict(current: str) -> str:
    """The verdict for a photo / PDF holding another document besides the slot's own: REVIEW (the default, owner
    2026-12-23: any two documents in one slot -> a person looks; it was FAIL from 2026-12-14) or FAIL (env
    DOCUMENT_MULTIPLE_DOCUMENTS_VERDICT=FAIL: REJECTED). Never better than `current`."""
    wanted = (os.getenv("DOCUMENT_MULTIPLE_DOCUMENTS_VERDICT", "REVIEW") or "REVIEW").strip().upper()
    if wanted not in {"FAIL", "REVIEW"}:
        wanted = "REVIEW"
    return "FAIL" if "FAIL" in (wanted, str(current).upper()) else "REVIEW"
IDENTIFIER_REPAIRED = "IDENTIFIER_REPAIRED"


def _repaired_identifiers(result: Any) -> list[str]:
    """Identifier fields the extractor produced by look-alike repair (pipeline warning `identifier_repaired=`)."""
    from app.services.doc_feature_flags import enabled as _flag

    if not _flag("DOC_IDENTIFIER_REPAIR_REVIEW_ENABLED"):
        return []
    out: list[str] = []
    for w in (getattr(result, "warnings", None) or []):
        if str(w).startswith("identifier_repaired="):
            out += [n for n in str(w).split("=", 1)[1].split(",") if n and n not in out]
    if "pan_number" in out and _pan_repair_corroborated(result):
        out.remove("pan_number")
    return out


#: PAN holder types (the fourth character): P person, C company, H HUF, F firm, A AOP, T trust, B BOI, L local
#: authority, J artificial juridical person, G government
_PAN_HOLDER_TYPES = frozenset("PCHFATBLJG")


def _pan_repair_corroborated(result: Any) -> bool:
    """A look-alike-repaired PAN (1->I, 0->O ...) that the card itself confirms (2026-12-15, owner: "strict mat rakho";
    a clear card's "ABCPI1234F" read as "ABCP11234F" went to REVIEW): the repaired number is a valid PAN, its fourth
    character a holder type, and its fifth the initial of a word of the printed name. A repair only ever moves a
    character to the KIND its position needs (pipeline repair), so a number confirmed by its own name initial is the
    printed one. An EPIC / DL repair keeps its REVIEW: those numbers carry no such self-check."""
    import re as _re

    fields = getattr(result, "fields", None) or {}

    def value(name: str) -> str:
        f = fields.get(name)
        return str(getattr(f, "value", f) or "").strip().upper()

    pan, name = value("pan_number"), value("name")
    if not _re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", pan) or pan[3] not in _PAN_HOLDER_TYPES or not name:
        return False
    return any(w[0] == pan[4] for w in _re.findall(r"[A-Z]+", name))
SCREEN_RECAPTURE = "SCREEN_RECAPTURE"

#: Fields with no check digit or format to catch a misread: on a SEVERE capture a reviewer reads them even on a pass.
_UNCHECKED_NAME_FIELDS = ("name", "father_name", "guardian_name", "relation_name", "surname", "given_names")


#: The check a photo-level downgrade fails, so a REVIEW never shows only PASSing checks.
_DOWNGRADE_CHECKS = {
    "MULTIPLE_DOCUMENTS_IN_IMAGE": "single_document_in_image",
    "PAGES_DISAGREE": "pages_consistent",
    "IDENTIFIER_REPAIRED": "identifier_read_as_printed",
    "REQUIRED_FIELD_MISSING": "required_fields_present",
}


def _captioned_blank(result: Any) -> list[str]:
    """Fields whose caption is printed with no value read (pipeline warning caption_without_value=...)."""
    for w in getattr(result, "warnings", None) or []:
        if str(w).startswith("caption_without_value="):
            return [f for f in str(w).split("=", 1)[1].split(",") if f]
    return []


def _two_documents_not_the_wrong_one(verification: Any, result: Any) -> None:
    """A DL slot given a DL and a PAN in one photo, the PAN the clearer one: it was REJECTED as "not a licence". Two
    documents are on the page, so a person looks (owner 2026-12-23) -- the mismatch becomes
    MULTIPLE_DOCUMENTS_IN_IMAGE. One document of the wrong type stays a rejection."""
    codes = list(getattr(verification, "reason_codes", None) or [])
    wrong = {"DOC_CLASS_MISMATCH", "DOC_TYPE_MISMATCH", DOCUMENT_TYPE_MISMATCH} & set(codes)
    if getattr(verification, "status", None) != "FAIL" or not wrong or not _multiple_documents(result):
        return
    if _type_value(getattr(result, "document_type", None)) in {"UNKNOWN", "None", ""}:
        return
    if _multiple_documents_verdict("REVIEW") != "REVIEW":
        return
    verification.status = "REVIEW"
    verification.reason_codes = [c for c in codes if c not in wrong] + [MULTIPLE_DOCUMENTS_IN_IMAGE]


def _multiple_documents(result: Any) -> list[str]:
    """The other documents the pipeline saw on the page (warning multiple_documents=...)."""
    for w in getattr(result, "warnings", None) or []:
        if str(w).startswith("multiple_documents="):
            return [t for t in str(w).split("=", 1)[1].split(",") if t]
    return []


def _name_review_limits() -> dict[str, int]:
    limits = {"fused_word_min_len": 11, "near_miss_min_len": 5, "near_miss_max_edits": 2}
    try:
        from app.services.verification_config import _load

        section = ((_load().get("verification") or {}).get("poor_capture_name_review") or {})
        limits.update({k: int(v) for k, v in section.items() if k in limits})
    except Exception:  # noqa: BLE001 - the defaults above
        logger.exception("Could not read poor_capture_name_review")
    return limits


def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _looks_misread(field: str, names: dict[str, str]) -> bool:
    """A name from a severe capture that looks misread: one fused word, or a word a few letters off a word of
    another name on the card (the shared surname read two ways)."""
    lim = _name_review_limits()
    words = [w for w in re.split(r"[^A-Z]+", names[field]) if w]
    if any(len(w) >= lim["fused_word_min_len"] for w in words):
        return True
    others = {w for n, v in names.items() if n != field for w in re.split(r"[^A-Z]+", v) if w}
    return any(0 < _edits(w, o) <= lim["near_miss_max_edits"]
               for w in words if len(w) >= lim["near_miss_min_len"]
               for o in others if len(o) >= lim["near_miss_min_len"] and w not in others)


#: Field OCR confidence below which a reviewer should check the value.
def _review_threshold() -> float:
    try:
        return float(os.getenv("DOCUMENT_FIELD_REVIEW_CONFIDENCE", "0.80"))
    except ValueError:
        return 0.80


def _capture_and_review(*, verdict: str, quality_report: Any, result: Any) -> dict[str, Any]:
    """
    CAPTURE GATE AND CONFIDENCE ROUTING -- structured, never a verdict change.

    capture        retake_recommended when the ORIGINAL photo had a SEVERE quality
                   finding AND the document did not verify cleanly: "retake the
                   photo" is said only when a better photo would plausibly help.
                   A clean PASS is never told to retake.
    review_fields  fields read below DOCUMENT_FIELD_REVIEW_CONFIDENCE, plus any
                   field the two OCR engines read differently: what a reviewer
                   should check, field by field.
    """
    from app.agents.document_agent import quality as image_quality

    out: dict[str, Any] = {}
    severe = []
    if quality_report is not None and getattr(quality_report, "analysed", False):
        severe = [getattr(f, "reason_code", None) for f in getattr(quality_report, "findings", ())
                  if getattr(f, "severity", None) == image_quality.SEVERE]
        severe = [c for c in severe if c]
    retake = bool(severe) and verdict.upper() != "PASS"
    hint = ("Retake the photo: flat, in good light, without glare, all four "
            "edges of the document inside the frame.")
    if _multiple_documents(result):
        severe = severe + [MULTIPLE_DOCUMENTS_IN_IMAGE]
        retake, hint = True, "Retake the photo with only ONE document in the frame."
    out["capture"] = {"retake_recommended": retake, "issues": severe, **({"hint": hint} if retake else {})}
    fields = getattr(result, "fields", None) or {}
    threshold = _review_threshold()
    low = [{"field": name, "reason": "LOW_OCR_CONFIDENCE"}
           for name, f in fields.items()
           if getattr(f, "value", None) not in (None, "")
           and getattr(f, "ocr_confidence", None) is not None and f.ocr_confidence < threshold]
    # A SEVERE capture (glare, overexposure, low resolution...) that still passed: the OCR can be confident and wrong
    # on a name (hard negative test 2026-12-01: "BHARATMLSHRA", "BHARAT MSHRA" for BHARAT MISHRA at 0.96 / 0.82).
    # Identifiers carry their own format / check digits; names do not -- a reviewer reads them against the photo.
    if severe and verdict.upper() == "PASS":
        flagged = {r["field"] for r in low}
        names = {n: str(getattr(fields[n], "value", "") or "").upper() for n in _UNCHECKED_NAME_FIELDS
                 if n in fields and getattr(fields[n], "value", None) not in (None, "")}
        low.extend({"field": n, "reason": "POOR_CAPTURE"} for n in names
                   if n not in flagged and _looks_misread(n, names))
    disagree = [w.split("=", 1)[1] for w in (getattr(result, "warnings", None) or [])
                if str(w).startswith("engine_disagreement=")]
    for names in disagree:
        low.extend({"field": n, "reason": "ENGINES_DISAGREE"} for n in names.split(",") if n)
    # fields only the enhanced (local-contrast) pass read (review 2026-12-02): a reviewer reads them against the photo
    enhanced = [w.split("=", 1)[1] for w in (getattr(result, "warnings", None) or [])
                if str(w).startswith("fields_from_enhanced_pass=")]
    seen = {r["field"] for r in low}
    for n in _repaired_identifiers(result):
        if n not in seen:
            low.append({"field": n, "reason": IDENTIFIER_REPAIRED})
            seen.add(n)
    for names in enhanced:
        low.extend({"field": n, "reason": "FROM_ENHANCED_PASS"} for n in names.split(",") if n and n not in seen)
    filled = [w.split("=", 1)[1] for w in (getattr(result, "warnings", None) or [])
              if str(w).startswith("second_engine_filled=")]
    out["review_fields"] = low
    # A PHOTO OF A PHONE SCREEN (owner 2026-12-01, option 3): the verdict stays as it is; the capture says so, for
    # the audit trail. Not a severe finding: it never asks for a retake or a review on its own.
    if any(str(w).startswith("screen_recapture=") for w in (getattr(result, "warnings", None) or [])):
        out["capture"]["issues"] = list(out["capture"]["issues"]) + [SCREEN_RECAPTURE]
    if filled:
        out["second_engine_fields"] = [n for names in filled for n in names.split(",") if n]
    return out


# ---------------------------------------------------------------------------
# Public workflow
# ---------------------------------------------------------------------------

async def _process_document_once(
    *,
    file_bytes: bytes,
    filename: str,
    operation: str = "VERIFY",
    requested_class: str | None = None,
    request_id: str,
    include_detail: bool = True,
    include_signals: bool = True,
) -> dict[str, Any]:
    """
    Main unified Document Agent workflow.

    Parameters
    ----------
    file_bytes:
        Uploaded document bytes.

    filename:
        Original upload filename. Used only for format handling.

    operation:
        VERIFY returns a structural verdict only. EXTRACT additionally returns
        fields, and only when verification passed.

    requested_class:
        Optional caller hint. AUTO/ANY means automatic classification.

    request_id:
        Request correlation identifier.

    Returns
    -------
    dict
        Stable unified response envelope.
    """

    _validate_filename(filename)

    operation = operation.strip().upper()

    if operation not in VALID_OPERATIONS:
        raise ValueError(
            "operation must be VERIFY or EXTRACT."
        )

    if not file_bytes:
        raise ValueError(
            "Uploaded file is empty."
        )

    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(
            "Uploaded file exceeds the "
            f"{MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit."
        )

    # THE COMMON UPLOAD GATE (app/security/upload_gate.py): the bytes must be
    # what the extension claims, and never an executable or a script, before
    # any renderer or OCR reads them. Reported for this document only.
    from app.security import upload_gate

    # A declared PAN / DL / voter ID / passport also gets the strict PDF rules (no scripts, attachments, encryption).
    identity = (requested_class or "").strip().upper() in {c.value for c in _IDENTITY_CLASSES}
    gate = upload_gate.check(file_bytes, filename, limit=MAX_UPLOAD_BYTES, identity=identity)
    if not gate.allowed:
        raise ValueError(f"{gate.code}: {gate.message}")

    # Off the event loop from here: decoding, rasterisation, recognition and
    # the financial parsers all block, some of them for seconds.
    envelope = await _bounded(
        request_id,
        _process_document_sync,
        file_bytes,
        filename,
        operation,
        requested_class,
        request_id,
        include_detail,
        include_signals,
    )
    return _final_policy(envelope, requested_class)


# ---------------------------------------------------------------------------
# REQUEST LIMITS (2026-11-27 audit): how many documents are processed at once, how long one may wait for a slot,
# and how long a caller waits for its answer. All three from the environment (docs/ocr/OCR_CONFIGURATION.md).
# ---------------------------------------------------------------------------

def max_concurrent_documents() -> int:
    """DOCUMENT_MAX_CONCURRENT (default 6): documents processed at the same time; 0 = unlimited."""
    return max(0, _int_env("DOCUMENT_MAX_CONCURRENT", 6))


def queue_timeout_s() -> float:
    """DOCUMENT_QUEUE_TIMEOUT_S (default 30): how long a document waits for a free slot."""
    return float(max(0, _int_env("DOCUMENT_QUEUE_TIMEOUT_S", 30)))


def request_timeout_s() -> float:
    """DOCUMENT_REQUEST_TIMEOUT_S (default 120): the longest a caller waits for one document; 0 = no limit."""
    return float(max(0, _int_env("DOCUMENT_REQUEST_TIMEOUT_S", 120)))


_SLOTS_LOCK = threading.Lock()
_SLOTS: "threading.BoundedSemaphore | None" = None
_SLOTS_SIZE = 0


def _slots() -> "threading.BoundedSemaphore | None":
    global _SLOTS, _SLOTS_SIZE
    size = max_concurrent_documents()
    if size == 0:
        return None
    with _SLOTS_LOCK:
        if _SLOTS is None or _SLOTS_SIZE != size:
            _SLOTS, _SLOTS_SIZE = threading.BoundedSemaphore(size), size
        return _SLOTS


async def _bounded(request_id: str, func, *args) -> dict[str, Any]:
    """
    Run the blocking workflow on the document pool within the request limits. A document that finds no slot in
    time answers SERVER_BUSY, one that runs too long answers PROCESSING_TIMEOUT -- both in the standard envelope
    (status FAILED), never a hung connection. A timed-out document keeps its slot until its work really ends,
    so a backlog of abandoned work can never exceed the limit.
    """
    import asyncio
    import functools

    loop = asyncio.get_running_loop()
    slots = _slots()
    if slots is not None:
        acquired = await loop.run_in_executor(None, functools.partial(slots.acquire, True, queue_timeout_s()))
        if not acquired:
            logger.warning("Document refused: no processing slot request_id=%s", request_id)
            return _unreadable(request_id=request_id, timings=Timings(), code="SERVER_BUSY",
                               message="The document service is busy; retry shortly.")

    started = threading.Event()

    def held(*inner):
        started.set()
        try:
            return func(*inner)
        finally:
            if slots is not None:
                slots.release()          # when the work really ends, not when the caller stops waiting

    def never_ran(task) -> None:
        # the executor refused the work (shutdown, a test double that raises): give the slot back
        if slots is not None and not started.is_set():
            slots.release()

    task = asyncio.ensure_future(run_document(held, *args))
    task.add_done_callback(never_ran)
    limit = request_timeout_s()
    if not limit:
        return await task
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=limit)
    except asyncio.TimeoutError:
        logger.warning("Document processing exceeded %.0f s request_id=%s", limit, request_id)
        return _unreadable(request_id=request_id, timings=Timings(), code="PROCESSING_TIMEOUT",
                           message=f"The document was not processed within {limit:.0f} seconds.")


def _process_document_sync(
    file_bytes: bytes,
    filename: str,
    operation: str,
    requested_class: str | None,
    request_id: str,
    include_detail: bool = True,
    include_signals: bool = True,
) -> dict[str, Any]:
    """Blocking body of the workflow. Runs on the document executor."""

    timings = Timings()
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        temp_path: str | None = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".pdf",
                delete=False,
            ) as temp:
                temp.write(file_bytes)
                temp.flush()
                temp_path = temp.name

            return _process_pdf(
                temp_path,
                operation=operation,
                requested_class=requested_class,
                request_id=request_id,
                timings=timings,
                include_detail=include_detail,
                include_signals=include_signals,
            )

        finally:
            if temp_path:
                _remove(temp_path)

    from io import BytesIO

    try:
        image = preprocess.load_stream(
            BytesIO(file_bytes)
        )

    except Exception as exc:
        # A truncated or mislabelled upload is the client's problem, not a
        # server fault. The PDF route already answers with the standard
        # envelope; images did not, and raised into a bare HTTP 500 instead.
        logger.warning(
            "Image could not be decoded request_id=%s: %r",
            request_id,
            exc,
        )

        return _unreadable(
            request_id=request_id,
            timings=timings,
            code="IMAGE_DECODE_FAILED",
            message=(
                "The uploaded image could not be decoded: "
                f"{type(exc).__name__}."
            ),
        )

    return _process_image(
        image,
        operation=operation,
        requested_class=requested_class,
        request_id=request_id,
        timings=timings,
        include_detail=include_detail,
        include_signals=include_signals,
    )


def _remove(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        logger.debug(
            "Could not remove temporary document %s",
            path,
        )


# ---------------------------------------------------------------------------
# Image entry point
# ---------------------------------------------------------------------------

def _process_image(
    image,
    *,
    operation: str,
    requested_class: str | None,
    request_id: str,
    timings: "Timings | None" = None,
    include_detail: bool = True,
    include_signals: bool = True,
) -> dict[str, Any]:
    """Route a single image, escalating OCR only when a pass falls short."""

    timings = timings or Timings()

    # A SCANNED / PHOTOCOPIED SHEET uploaded as an image (portrait, mostly paper): read the card(s) on it, not
    # the blank paper around them -- downscaling the whole sheet to the OCR size left a card a third of its
    # pixels. preprocess.locate_content returns None (whole image, as before) unless it is sure.
    located = False
    if image.height > image.width:
        box = preprocess.locate_content(image)
        if box is not None:
            image = image.crop(box)
            located = True


    # A PHOTO IN A FINANCIAL SLOT (ITR / salary slip / bank statement), 2026-12-14: one plain pass to learn the
    # type. The identity escalation retried a dense ITR page that can never "satisfy" an identity card -- a whole
    # second OCR of it, thrown away (the financial parser reads the page itself). If the plain pass does not read as
    # financial, the full escalation runs as before, so a wrong document in the slot is still caught.
    financial_slot = str(requested_class or "").strip().upper() in {c.value for c in _FINANCIAL_CLASSES} and \
        (os.getenv("DOCUMENT_FINANCIAL_PHOTO_PLAIN_PASS", "true") or "true").strip().lower() not in {"false", "0", "no", "off"}
    recognition = _recognise(image, requested_class=requested_class, escalate=not financial_slot)
    if financial_slot and recognition is not None and recognition.tokens:
        quick_class, _conf = classify_document_class(
            _compact_text(recognition.tokens),
            " ".join(str(getattr(t, "text", "") or "") for t in recognition.tokens).upper())
        if quick_class not in _FINANCIAL_CLASSES:
            timings.ocr_ms += recognition.ocr_ms
            recognition = _recognise(image, requested_class=requested_class)

    if recognition is None or not recognition.tokens:
        return _unreadable(
            request_id=request_id,
            code="OCR_EMPTY",
            message="OCR returned no readable text.",
            timings=timings,
        )

    tokens = recognition.tokens

    timings.ocr_ms += recognition.ocr_ms
    timings.extraction_ms += recognition.result.processing.extraction_ms

    # THE FINAL CLASSIFICATION SEES THE RAW TEXT TOO -- the passport MRZ line
    # (`P<IND...`) is a signal only the raw, spaced text carries. Without it a
    # sideways / upside-down passport photo the recogniser had identified was
    # re-classified UNKNOWN here and FAILed as the wrong document (real samples:
    # 15 of 30 passport photos). Orientation probes still classify without it.
    classification = _timed(
        timings, "classification_ms",
        classify_document_class, _compact_text(tokens),
        " ".join(str(getattr(t, "text", "") or "") for t in tokens).upper(),
    )

    document_class, classification_confidence = classification

    ocr_confidence = _mean_confidence(tokens)

    # ---------------------------------------------------------------
    # Financial route
    #
    # Financial parsers own their document-specific processing. The OCR above
    # is used for classification only; the specialised financial parser
    # remains authoritative for extraction.
    # ---------------------------------------------------------------
    if document_class in _FINANCIAL_CLASSES:
        # Financial Agent parsers are path-based. Materialise the in-memory
        # image temporarily without changing their existing interfaces.
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False,
        ) as temp:
            temp_path = temp.name

        try:
            preprocess.standard(image).save(
                temp_path,
                format="PNG",
            )

            return _financial_response(
                temp_path,
                requested_class=requested_class,
                document_class=document_class,
                classification_confidence=classification_confidence,
                operation=operation,
                request_id=request_id,
                ocr_status="SUCCESS",
                ocr_confidence=ocr_confidence,
                timings=timings,
                include_detail=include_detail,
                include_signals=include_signals,
            )

        finally:
            _remove(temp_path)

    # ---------------------------------------------------------------
    # Identity route.
    #
    # Verification and extraction consume the SAME recognition, so they agree
    # on which image variant and which tokens the verdict came from.
    # ---------------------------------------------------------------
    verification = (
        _timed(
            timings, "verification_ms",
            quick_verify_from_tokens,
            tokens,
            image=recognition.image,
            requested_class=requested_class,
            classification=classification,
            photo_image=getattr(recognition, "source", None),
        )
        if verification_enabled_for(document_class)
        else None
    )

    return _identity_response(
        request_id=request_id,
        operation=operation,
        document_class=document_class,
        classification_confidence=classification_confidence,
        verification=verification,
        recognition_result=recognition.result,
        ocr_confidence=ocr_confidence,
        supported_when_unverified=True,
        extra_errors=[],
        timings=timings,
        tokens=tokens,
        quality_report=recognition.quality,
    )


# ---------------------------------------------------------------------------
# PDF workflow
# ---------------------------------------------------------------------------

NATIVE_MIN_WORDS = 8


def _native_recognition(path: str, number: int, force_type) -> "pipeline.Recognition | None":
    """Page `number` read from the PDF's own text layer -- no OCR -- or None when it has too little text to trust.
    The words keep their positions (scaled to a 150 dpi render of the page, which verification's visual checks --
    card completeness, scan quality, the signature strip -- look at)."""
    try:
        # pypdfium2 (Apache-2.0 / BSD) since 2026-11-27 -- this path used PyMuPDF (AGPL). The layer must also be
        # USABLE (pdf_source.text_usable: enough words, no replacement characters, printable); whether it
        # COMPLETES the document is still decided by the caller from the extraction.
        from app.agents.document_agent import pdf_source

        zoom = 150 / 72
        doc = pdf_source.open_document(path)
        try:
            if number > len(doc):
                return None
            tokens = pdf_source.text_tokens(doc, number - 1, zoom)
            if not pdf_source.text_usable(tokens):
                return None
            image = pdf_source.render(doc, number - 1, 150)
        finally:
            with pdf_source._LOCK:
                doc.close()
        started = time.perf_counter()
        result = pipeline.extract_from_tokens(tokens, ocr_ms=0.0, ocr_engine="pdf-text-layer", image=None,
                                              force_type=force_type)
        result.processing.extraction_ms = round((time.perf_counter() - started) * 1000, 2)
        result.warnings.append("ocr_pass=native_text")
        return pipeline.Recognition(tokens=tokens, image=image, result=result, ocr_ms=0.0,
                                    engine_name="pdf-text-layer")
    except Exception as exc:  # noqa: BLE001 - any doubt: the OCR path reads the page as before
        logger.debug("PDF text layer not used for page %s: %s", number, type(exc).__name__)
        return None


def _single_embedded_image(path: str, number: int):
    """A SCAN OR PHONE PHOTO SAVED AS A PDF: the page is one picture. That picture, taken out as it was stored, is
    the very image a JPEG upload would have been -- no 300 dpi re-render (measured 2026-10-16, warm: a 1280x1920 card
    photo as a PDF took 3.2 s against 1.3 s as the JPEG it contains). None when the page is anything else (text,
    several pictures, a picture covering only part of it): the page is rendered as before."""
    try:
        import io

        import pymupdf
        from PIL import Image, ImageOps

        with pymupdf.open(path) as doc:
            if doc.needs_pass or number > doc.page_count:
                return None
            page = doc[number - 1]
            images = page.get_images(full=True)
            if len(images) != 1 or len(page.get_text("words")) > 3:
                return None
            xref = images[0][0]
            placed = page.get_image_rects(xref)
            page_area = page.rect.width * page.rect.height
            if not placed or (placed[0].width * placed[0].height) < 0.85 * page_area:
                return None
            info = doc.extract_image(xref)
            if not info or not info.get("image"):
                return None
            image = Image.open(io.BytesIO(info["image"]))
            image = ImageOps.exif_transpose(image).convert("RGB")
            # the picture as the page SHOWS it: a scan placed rotated is turned the same way
            rotation = page.rotation % 360
            if rotation:
                image = image.rotate(-rotation, expand=True)
            return image if min(image.size) >= 200 else None
    except Exception as exc:  # noqa: BLE001 - anything unusual: render the page
        logger.debug("No single embedded image on page %s (%s)", number, type(exc).__name__)
        return None


_POPPLER_WARNED = False


def _render_pdf_page(path: str, number: int):
    """
    Rasterise exactly one page.

    POPPLER IS FOUND ON PATH, OR NAMED BY THE ENVIRONMENT. Nothing is
    hardcoded: a build that ships Poppler somewhere the process PATH
    does not cover sets `POPPLER_PATH`, and a build where `pdftoppm` is
    already on PATH sets nothing and is unaffected.

    This exists because the alternative was tried. A developer machine
    needed a path, and the fix committed was the literal path of that
    machine's Poppler install -- which renders every PDF on that laptop
    and none anywhere else, including CI.
    """
    import os

    # PDFIUM FIRST (2026-11-27 audit): the stored picture of a scanned page -- also a card scanned onto part of
    # an A4 sheet -- or a render of ONLY the region that holds content (pdf_source.page_image). Measured on
    # this host: poppler 300 dpi 330-500 ms per page against tens of ms for PDFium. DOCUMENT_PDF_RENDERER=poppler
    # restores the earlier route; any PDFium failure falls back to it as well.
    if (os.getenv("DOCUMENT_PDF_RENDERER") or "pdfium").strip().lower() != "poppler":
        try:
            from app.agents.document_agent import pdf_source

            doc = pdf_source.open_document(path)
            try:
                if number <= len(doc):
                    image, how = pdf_source.page_image(doc, number - 1)
                    logger.debug("PDF page %s read as %s %sx%s", number, how, image.width, image.height)
                    return image
            finally:
                with pdf_source._LOCK:
                    doc.close()
        except Exception as exc:  # noqa: BLE001 - poppler below reads it as before
            logger.info("PDFium page read failed (%s); using poppler", type(exc).__name__)

    embedded = _single_embedded_image(path, number)
    if embedded is not None:
        return embedded

    from pdf2image import convert_from_path

    options: dict[str, Any] = {}
    poppler_path = (os.getenv("POPPLER_PATH") or "").strip().strip('"')
    if poppler_path and os.path.isdir(poppler_path):
        options["poppler_path"] = poppler_path
    elif poppler_path:
        # A POPPLER_PATH FROM ANOTHER MACHINE (a copied .env naming a folder that
        # does not exist here) made every scanned PDF fail in milliseconds while
        # pdftoppm sat on PATH (2026-10-06). The missing folder is ignored, PATH
        # is used, and the misconfiguration is logged rather than silently fatal.
        global _POPPLER_WARNED
        if not _POPPLER_WARNED:                 # once per process, not once per rendered page
            _POPPLER_WARNED = True
            logger.warning("POPPLER_PATH %r does not exist; using pdftoppm from PATH", poppler_path)

    pages = convert_from_path(
        path,
        dpi=pdf_render_dpi(),
        first_page=number,
        last_page=number,
        **options,
    )

    return pages[0] if pages else None


def _merge_pages(
    results: list[DocumentExtractionResult],
) -> DocumentExtractionResult:
    """
    Combine per-page extractions for one document.

    A single page is returned untouched: merge_results() recomputes status
    from the spec and would promote an all-fields-missing page from FAILED to
    PARTIAL, which the public status mapping treats very differently.
    """

    if len(results) == 1:
        return results[0]

    merged = pipeline.merge_results(results)

    if all(
        result.status is DocumentStatus.FAILED
        for result in results
    ):
        merged.status = DocumentStatus.FAILED

    return merged


def _process_pdf(
    path: str,
    *,
    operation: str,
    requested_class: str | None,
    request_id: str,
    timings: "Timings | None" = None,
    include_detail: bool = True,
    include_signals: bool = True,
) -> dict[str, Any]:
    """
    Process a PDF through the unified document workflow.

    Routing:
      1. Use the PDF text layer when available for fast classification.
      2. Financial documents are delegated to the Financial Agent.
      3. Identity PDFs are rasterised page by page and processed through the
         same OCR, verification and extraction pipeline used by images.
      4. VERIFY never exposes extraction.
      5. EXTRACT exposes extraction only after verification PASS.
    """
    timings = timings or Timings()

    try:
        from pypdf import PdfReader

        reader = PdfReader(path)

        if not reader.pages:
            return _unreadable(
                request_id=request_id,
                timings=timings,
                code="PDF_EMPTY",
                message="PDF contains no pages.",
            )

        # ------------------------------------------------------------------
        # Fast text-layer classification. A digital PDF is classified without
        # rasterising or recognising anything at all.
        # ------------------------------------------------------------------
        head_text = "\n".join(
            (page.extract_text() or "")
            for page in reader.pages[:2]
        )

        compact = _compact_layer_text(head_text)

        document_class = DocumentClass.UNKNOWN
        classification_confidence = 0.0

        if compact:
            (
                document_class,
                classification_confidence,
            ) = _timed(timings, "classification_ms",
                       classify_document_class, compact)

        if document_class in _FINANCIAL_CLASSES:
            return _financial_response(
                path,
                requested_class=requested_class,
                document_class=document_class,
                classification_confidence=classification_confidence,
                operation=operation,
                request_id=request_id,
                ocr_status="NOT_REQUIRED",
                ocr_confidence=0.0,
                timings=timings,
                include_detail=include_detail,
                include_signals=include_signals,
            )

        # A SCANNED BANK STATEMENT IS NOT OCR'D INSIDE THE REQUEST (owner 2026-12-14): no text layer + the bank
        # statement slot -> straight to the financial agent, which answers REVIEW / DOCUMENT_REQUIRES_OCR and the
        # OCR queue reads every page afterwards. The in-request pass only confirmed the type and its text was thrown
        # away (measured 4-18 s of a 10-20 s request). The type check happens in the queued job instead.
        if not compact and _defer_scanned_statement_ocr() and \
                str(requested_class or "").strip().upper() == DocumentClass.BANK_STATEMENT.value:
            return _financial_response(
                path,
                requested_class=requested_class,
                document_class=DocumentClass.BANK_STATEMENT,
                classification_confidence=0.0,
                operation=operation,
                request_id=request_id,
                ocr_status="DEFERRED",
                ocr_confidence=0.0,
                timings=timings,
                include_detail=include_detail,
                include_signals=include_signals,
            )

        # ------------------------------------------------------------------
        # Identity or unclassified: rasterise one page at a time.
        #
        # Rendering every page up front meant a scanned bank statement paid
        # four 300dpi renders and four OCR passes only to be handed to the
        # financial parser, which then read the file again from scratch.
        # ------------------------------------------------------------------
        total_pages = len(reader.pages)
        limit = max_pdf_pages()
        page_count = min(total_pages, limit)

        errors: list[dict[str, Any]] = []

        if total_pages > limit:
            errors.append(
                {
                    "code": "PDF_PAGES_TRUNCATED",
                    "message": (
                        f"Document has {total_pages} pages; only the first "
                        f"{limit} were read. Raise DOCUMENT_MAX_PDF_PAGES to "
                        "read more."
                    ),
                }
            )

        recognitions: list[pipeline.Recognition] = []
        rendered = 0
        carried_type: DocumentType | None = None

        # Rasterising the next page overlaps with recognising the current one.
        # They contend for nothing: rendering is a poppler subprocess, OCR is
        # the serialised engine.
        render_pool = get_render_executor()
        pending: Future | None = None

        try:
            for number in range(1, page_count + 1):
                # THE PDF'S OWN TEXT FIRST. A digital e-PAN / e-licence carries its words exactly; reading them takes
                # milliseconds, OCR'ing a 300 dpi render of them took ~1.3 s (measured 2026-10-16). A page whose
                # text layer is missing, thin or does not complete the card falls through to OCR as before.
                native = _native_recognition(path, number, carried_type)
                if native is not None and (pipeline._is_complete(native.result)
                                           or (number > 1 and carried_type is not None)):
                    if pending is not None:
                        pending.cancel()
                        pending = None
                    recognitions.append(native)
                    rendered += 1
                    if carried_type is None and native.result.document_type is not DocumentType.UNKNOWN:
                        carried_type = native.result.document_type
                    continue
                if pending is None:
                    page_image = _render_pdf_page(path, number)
                else:
                    page_image = pending.result()
                    pending = None

                # Prefetch only once the document is known to be an identity
                # one, either from the text layer or from a previous page.
                # While the class is still UNKNOWN the very next step may hand
                # the file to the Financial Agent and return, and a speculative
                # 300dpi render would then be pure waste competing with the
                # financial parser for CPU.
                if (
                    number < page_count
                    and (
                        document_class in _IDENTITY_CLASSES
                        or carried_type is not None
                    )
                ):
                    pending = render_pool.submit(
                        _render_pdf_page, path, number + 1
                    )

                if page_image is None:
                    continue

                rendered += 1

                # The reverse of a card carries no masthead, so it classifies
                # as UNKNOWN alone. Carrying the front's answer forward is
                # what force_type exists for.
                #
                # Rotations are for photographs; a rasterised page is already
                # upright. Contrast recovery is tried on the first page only
                # -- if the scan was too faint to read there, the rest of the
                # same scan will be too, and paying for it per page turned a
                # four-page unreadable document into eight OCR passes.
                recognition = None
                if (number == 1 and document_class is DocumentClass.UNKNOWN
                        and str(requested_class or "").strip().upper() in _FINANCIAL_CLASSES and carried_type is None):
                    # A SCAN UPLOADED AS A FINANCIAL DOCUMENT (2026-10-14): one plain pass first. A statement page
                    # is dense text the identity escalation (flatten / deskew / contrast ...) never "satisfies", so
                    # it ran every variant just to learn the class (~2.7 s of an 18 s scanned statement). If the plain
                    # pass already reads it as financial, the Financial Agent takes it; otherwise the full escalation
                    # below runs exactly as before, so a wrong document in a financial slot is still caught.
                    plain = _recognise(page_image, force_type=None, escalate=False, rotate=False)
                    if plain is not None and plain.tokens:
                        plain_class, plain_confidence = _timed(
                            timings, "classification_ms", classify_document_class, _compact_text(plain.tokens))
                        if plain_class in _FINANCIAL_CLASSES:
                            recognition = plain
                if recognition is None:
                    recognition = _recognise(
                        page_image,
                        force_type=carried_type,
                        escalate=(number == 1),
                        rotate=False,
                    )
                    # A PHOTO SAVED AS A PDF (2026-12-16 hard test: a sideways licence photo as a PDF was read
                    # sideways and REJECTED, the same photo as a JPEG passed): when page 1 of an ID card is not read
                    # complete as rendered, it is read once more turned upright like a photo, and the complete /
                    # fuller read is kept. Statements and other pages stay as rendered.
                    if number == 1 and str(requested_class or "").strip().upper() in _ID_CARD_CLASSES:
                        plain_complete = (recognition is not None and recognition.result is not None
                                          and pipeline._is_complete(recognition.result))
                        page_turned = False
                        try:
                            from app.agents.document_agent import orient as _orient
                            from app.agents.document_agent.ocr import get_engine as _get_engine

                            # 2026-12-21 (PAN latency): a COMPLETE plain read whose own boxes show a clearly upright
                            # page needs no second detection to say so
                            if (_orient.lazy() and plain_complete and recognition.image is not None
                                    and _orient.clearly_upright(recognition.image, recognition.tokens, _get_engine())):
                                page_turned = False
                            else:
                                page_turned = bool(_orient.upright(page_image, _get_engine())[1].turned)
                        except Exception:  # noqa: BLE001 - no orientation evidence: as rendered
                            page_turned = False
                        if page_turned or not plain_complete:
                            turned = _recognise(page_image, force_type=carried_type, escalate=True, rotate=True)
                            def _is_requested(rec) -> bool:
                                try:
                                    cls, _conf = classify_document_class(_compact_text(rec.tokens))
                                    return str(getattr(cls, "value", cls)).upper() == \
                                        str(requested_class or "").strip().upper()
                                except Exception:  # noqa: BLE001
                                    return False

                            # COMPLETE AND RECOGNISED as the document asked for (2026-12-16: a tiny sideways scan's
                            # upright read filled the fields yet its words were not recognised as a licence)
                            plain_complete = plain_complete and _is_requested(recognition)
                            turned_complete = (turned is not None and turned.result is not None and bool(turned.tokens)
                                               and pipeline._is_complete(turned.result) and _is_requested(turned))
                            # the upright read wins when it is complete (a sideways read can look complete with its
                            # dates misread), or when the plain read is not and the upright one read more
                            if (turned_complete and not plain_complete) or (turned_complete and page_turned) or (
                                    not plain_complete and not turned_complete and turned is not None and turned.result
                                                   is not None and (recognition is None or recognition.result is None
                                                                    or len(turned.result.fields or {})
                                                                    > len(recognition.result.fields or {}))):
                                recognition = turned

                if recognition is None or not recognition.tokens:
                    continue

                recognitions.append(recognition)
                timings.ocr_ms += recognition.ocr_ms
                timings.extraction_ms += (
                    recognition.result.processing.extraction_ms
                )

                if (
                    carried_type is None
                    and recognition.result.document_type
                    is not DocumentType.UNKNOWN
                ):
                    carried_type = recognition.result.document_type

                # A scanned financial document can only be identified after
                # OCR. Recognising it on the first page avoids rendering the
                # rest of a fifty-page statement to learn the same thing.
                if document_class is DocumentClass.UNKNOWN:
                    (
                        page_class,
                        page_confidence,
                    ) = _timed(
                        timings, "classification_ms",
                        classify_document_class,
                        _compact_text(recognition.tokens),
                    )

                    if page_class in _FINANCIAL_CLASSES:
                        return _financial_response(
                            path,
                            requested_class=requested_class,
                            document_class=page_class,
                            classification_confidence=page_confidence,
                            operation=operation,
                            request_id=request_id,
                            ocr_status="SUCCESS",
                            ocr_confidence=_mean_confidence(
                                recognition.tokens
                            ),
                            timings=timings,
                            include_detail=include_detail,
                include_signals=include_signals,
                        )

                    if page_class is not DocumentClass.UNKNOWN:
                        document_class = page_class
                        classification_confidence = page_confidence

                # Stop rendering once the document is genuinely resolved. A
                # dense but unidentified page is NOT resolved: the next page
                # may carry the header this one lacked.
                if _document_resolved(operation, recognition.result) and not (
                        carried_type is not None and _scan_every_page()):
                    break

                # AN ID-CARD SLOT WHOSE MULTI-PAGE PDF DOES NOT START WITH AN ID CARD (2026-12-15: a 27-page stamp
                # paper in the PAN slot read 4 pages with full recovery, 45-55 s, to answer "not a PAN"). A card
                # PDF is one or two pages; page 1 that is no identity card in a longer PDF is the wrong upload --
                # stop there. The answer (another document / not the requested card) is the same, in seconds.
                if (number == 1 and total_pages > 2 and carried_type is None
                        and str(requested_class or "").strip().upper() in {c.value for c in _IDENTITY_CLASSES}):
                    break

        finally:
            # Leaving early -- resolved, or handed to the Financial Agent --
            # abandons a page nobody will read.
            if pending is not None:
                pending.cancel()

        if not rendered:
            return _unreadable(
                request_id=request_id,
                timings=timings,
                code="PDF_RENDER_EMPTY",
                message="PDF could not be rendered.",
            )

        if not recognitions:
            return _unreadable(
                request_id=request_id,
                timings=timings,
                code="OCR_EMPTY",
                message="OCR returned no readable text.",
            )

        # ------------------------------------------------------------------
        # A financial document whose first page was inconclusive is still
        # worth identifying from everything that was read.
        # ------------------------------------------------------------------
        if document_class is DocumentClass.UNKNOWN:
            combined = "".join(
                _compact_text(recognition.tokens)
                for recognition in recognitions
            )

            (
                document_class,
                classification_confidence,
            ) = _timed(timings, "classification_ms",
                       classify_document_class, combined)

            if document_class in _FINANCIAL_CLASSES:
                return _financial_response(
                    path,
                    requested_class=requested_class,
                    document_class=document_class,
                    classification_confidence=classification_confidence,
                    operation=operation,
                    request_id=request_id,
                    ocr_status="SUCCESS",
                    ocr_confidence=_mean_confidence(
                        recognitions[0].tokens
                    ),
                    timings=timings,
                    include_detail=include_detail,
                include_signals=include_signals,
                )

        # ------------------------------------------------------------------
        # The page that identified the document leads. Verification reads that
        # page's tokens against that page's pixels -- mixing pages put one
        # page's signature caption over another page's image.
        # ------------------------------------------------------------------
        primary = max(
            recognitions,
            key=lambda recognition: (
                recognition.result.classification_confidence
            ),
        )

        # The document-level class is already resolved -- from the text layer
        # or from the pages that were read. Handing it to verification keeps
        # routing and the verdict on the same answer, and avoids classifying
        # the same evidence twice.
        verification = (
            _timed(
                timings, "verification_ms",
                quick_verify_from_tokens,
                primary.tokens,
                image=primary.image,
                requested_class=requested_class,
                classification=(document_class, classification_confidence),
                photo_image=getattr(primary, "source", None),
            )
            if verification_enabled_for(document_class)
            else None
        )

        extraction = _merge_pages(
            [recognition.result for recognition in recognitions]
        )

        return _identity_response(
            request_id=request_id,
            operation=operation,
            document_class=document_class,
            classification_confidence=classification_confidence,
            verification=verification,
            recognition_result=extraction,
            ocr_confidence=_mean_confidence(primary.tokens),
            supported_when_unverified=(
                document_class in _IDENTITY_CLASSES
            ),
            extra_errors=errors,
            timings=timings,
            tokens=primary.tokens,
            quality_report=primary.quality,
        )

    except Exception as exc:
        logger.exception(
            "PDF document processing failed request_id=%s",
            request_id,
        )

        return _envelope(
            request_id=request_id,
            status="FAILED",
            document_type=DocumentType.UNKNOWN,
            category=None,
            supported=False,
            extraction=None,
            verification={
                "status": "FAIL",
                "checks": {},
            },
            ocr_status="FAILED",
            ocr_confidence=0.0,
            classification_status="FAILED",
            classification_confidence=0.0,
            timings=timings,
            errors=[
                {
                    "code": "PDF_PROCESSING_ERROR",
                    # the exception CLASS only: its text can carry server paths (2026-11-27 audit); the
                    # full exception is in the server log above
                    "message": f"The PDF could not be processed ({type(exc).__name__}).",
                }
            ],
        )


__all__ = [
    "process_document",
    "MAX_UPLOAD_BYTES",
    "ALLOWED_SUFFIXES",
]


#: why a PDF's first answer is final: another document on the page / the wrong document (an image read cannot fix it)
_PDF_RETRY_NEVER = {"MULTIPLE_DOCUMENTS_IN_IMAGE", "DOCUMENT_TYPE_MISMATCH", "DOC_TYPE_MISMATCH", "DOC_CLASS_MISMATCH"}


def _pdf_page_one_png(file_bytes: bytes) -> bytes | None:
    """Page 1 of a PDF as a PNG (300 dpi, at most 2400 px on its long side), or None."""
    try:
        import io

        import pypdfium2 as pdfium

        with _pdf_lock_for_retry():
            doc = pdfium.PdfDocument(file_bytes)
            try:
                page = doc[0]
                w, h = page.get_size()
                scale = min(300 / 72, 2400 / max(w, h)) if max(w, h) else 300 / 72
                image = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                doc.close()
        buf = io.BytesIO()
        image.save(buf, "PNG")
        return buf.getvalue()
    except Exception:  # noqa: BLE001 - no second read
        logger.debug("pdf page 1 could not be rendered for the image read", exc_info=True)
        return None


def _pdf_lock_for_retry():
    import contextlib
    import threading

    global _PDF_RETRY_LOCK
    try:
        return _PDF_RETRY_LOCK
    except NameError:
        _PDF_RETRY_LOCK = threading.Lock()
        return _PDF_RETRY_LOCK


async def process_document(
    *,
    file_bytes: bytes,
    filename: str,
    operation: str = "VERIFY",
    requested_class: str | None = None,
    request_id: str,
    include_detail: bool = True,
    include_signals: bool = True,
) -> dict[str, Any]:
    """The Document Agent workflow (_process_document_once), plus ONE second read for an ID-card PDF that did not come
    out SUCCESS: its page 1 as an image through the photo path; the image read is kept only when it is SUCCESS."""
    out = await _process_document_once(
        file_bytes=file_bytes, filename=filename, operation=operation, requested_class=requested_class,
        request_id=request_id, include_detail=include_detail, include_signals=include_signals)
    try:
        # the class asked for, else the one the first read FOUND (2026-12-18: a tilted PAN sent without a document
        # type skipped this retry and stayed REVIEW "photo / signature missing")
        wanted = str(requested_class or (out.get("document") or {}).get("type") or "").strip().upper()
        codes = set((out.get("verification") or {}).get("reason_codes") or [])
        if (file_bytes[:5] == b"%PDF-" and wanted in _ID_CARD_CLASSES and out.get("status") != "SUCCESS"
                and not (codes & _PDF_RETRY_NEVER)
                and os.getenv("DOCUMENT_PDF_IMAGE_RETRY", "true").strip().lower() not in {"0", "false", "no", "off"}):
            png = _pdf_page_one_png(file_bytes)
            if png is not None:
                again = await _process_document_once(
                    file_bytes=png, filename=(Path(filename or "page").stem + ".png"), operation=operation,
                    requested_class=requested_class, request_id=request_id, include_detail=include_detail,
                    include_signals=include_signals)
                if again.get("status") == "SUCCESS":
                    logger.info("document pdf read again as an image: %s -> SUCCESS request_id=%s",
                                out.get("status"), request_id)
                    again.setdefault("processing", {})["pdf_read_as_image"] = True
                    return again
    except Exception:  # noqa: BLE001 - the first answer stands
        logger.debug("pdf image retry failed", exc_info=True)
    try:
        # A SMALL CARD IN A BIG PHOTO (2026-12-17, card_locate.py): a photo whose first read is not SUCCESS is read
        # once more with the card found by the text detector and cut out of the FULL-RESOLUTION photo (shrunk whole,
        # a card at a fifth of the width was unreadable). Kept only when it is SUCCESS -- a card that passes today is
        # never read differently. Not for a page with several documents or the wrong document.
        # the class asked for, else the one the first read FOUND (2026-12-18: a tilted PAN sent without a document
        # type skipped this retry and stayed REVIEW "photo / signature missing")
        wanted = str(requested_class or (out.get("document") or {}).get("type") or "").strip().upper()
        codes = set((out.get("verification") or {}).get("reason_codes") or [])
        if (file_bytes[:5] != b"%PDF-" and wanted in _ID_CARD_CLASSES and out.get("status") != "SUCCESS"
                and not (codes & _PDF_RETRY_NEVER)):
            import io

            from PIL import Image, ImageOps

            from app.agents.document_agent import card_locate
            from app.agents.document_agent.ocr import get_engine as _get_engine

            picture = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
            box = card_locate.locate(picture, _get_engine()) if max(picture.size) >= 1600 else None
            if box is not None:
                buf = io.BytesIO()
                picture.crop(box).save(buf, "PNG")
                again = await _process_document_once(
                    file_bytes=buf.getvalue(), filename=(Path(filename or "photo").stem + ".png"), operation=operation,
                    requested_class=requested_class, request_id=request_id, include_detail=include_detail,
                    include_signals=include_signals)
                if again.get("status") == "SUCCESS":
                    logger.info("document card located and read again: %s -> SUCCESS request_id=%s",
                                out.get("status"), request_id)
                    again.setdefault("processing", {})["card_located"] = True
                    return again
    except Exception:  # noqa: BLE001 - the first answer stands
        logger.debug("card locate retry failed", exc_info=True)
    try:
        # A TILTED PHOTO (2026-12-17, deskew.py): a card held at 30-40 degrees read every field but its signature strip
        # fell beside the card -> REVIEW "signature missing". A photo whose read is still not SUCCESS is levelled
        # (turns that are not a multiple of 90 degrees; orient.py does the rest) and read once more -- kept only when
        # it is SUCCESS. Not for a page with several documents or the wrong document.
        # the class asked for, else the one the first read FOUND (2026-12-18: a tilted PAN sent without a document
        # type skipped this retry and stayed REVIEW "photo / signature missing")
        wanted = str(requested_class or (out.get("document") or {}).get("type") or "").strip().upper()
        codes = set((out.get("verification") or {}).get("reason_codes") or [])
        if (file_bytes[:5] != b"%PDF-" and wanted in _ID_CARD_CLASSES and out.get("status") != "SUCCESS"
                and not (codes & _PDF_RETRY_NEVER)):
            import io

            from PIL import Image, ImageOps

            from app.agents.document_agent import deskew
            from app.agents.document_agent.ocr import get_engine as _get_engine

            picture = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
            rotation = deskew.estimate(picture, _get_engine())
            if rotation is not None:
                buf = io.BytesIO()
                deskew.straighten(picture, rotation).save(buf, "PNG")
                again = await _process_document_once(
                    file_bytes=buf.getvalue(), filename=(Path(filename or "photo").stem + ".png"), operation=operation,
                    requested_class=requested_class, request_id=request_id, include_detail=include_detail,
                    include_signals=include_signals)
                if again.get("status") == "SUCCESS":
                    logger.info("document levelled (%.1f deg) and read again: %s -> SUCCESS request_id=%s",
                                rotation, out.get("status"), request_id)
                    again.setdefault("processing", {})["deskewed_degrees"] = round(rotation, 1)
                    return again
    except Exception:  # noqa: BLE001 - the first answer stands
        logger.debug("deskew retry failed", exc_info=True)
    return out
