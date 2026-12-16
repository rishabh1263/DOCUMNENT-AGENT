"""
Bank statement ingestion, in three layers kept in step (no classification, no field or transaction extraction):

    Phase 1  validate the file; read the text layer of digital pages (text, blocks, boxes)
    Phase 2  pages that need OCR: render, orient, deskew, flatten, enhance (preprocess_pages.py)
    Phase 3  the same pages: OCR on the Phase 2 image, with confidence, boxes and reading order (ocr_pages.py)
    Phase 4  is it a bank statement? weighted evidence scoring over the text above (classify.py)

A page with a usable text layer is NEVER OCR'd: its Phase 1 text is the result. Each page carries its own status,
warnings and errors; one failed page never stops the rest.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from app.security import upload_gate

logger = logging.getLogger(__name__)
_IMAGES = {".jpg", ".jpeg", ".png"}


def _result(doc_id, name, ftype, status, **kw) -> dict:
    return {"document_id": doc_id, "filename": name, "file_type": ftype, "processing_status": status,
            "document_type_detected": "UNKNOWN", "total_pages": 0, "pdf_type": "not_applicable",
            "pages": [], "errors": [], "warnings": [], **kw}


def _fail(doc_id, name, ftype, code, message) -> dict:
    return _result(doc_id, name, ftype, "FAILED", errors=[{"code": code, "message": message}])


def _page_fields(page_number: int, text: str = "", blocks: list | None = None) -> dict:
    """A page before any OCR: the Phase 1 shape plus the Phase 3 per-page fields."""
    return {"page_number": page_number, "extraction_method": None, "extracted_text": text,
            "text_blocks": blocks or [], "average_confidence": None, "ocr_status": "NOT_PERFORMED",
            "warnings": [], "errors": []}


def _digital(entry: dict) -> None:
    """A page read from its text layer: no OCR. Boxes are PDF points; `bbox` is kept for Phase 1 callers."""
    blocks = entry["text_blocks"]
    ranked = sorted(range(len(blocks)), key=lambda i: (blocks[i]["bbox"][1], blocks[i]["bbox"][0]))
    for rank, i in enumerate(ranked, start=1):
        blocks[i].update(bounding_box=list(blocks[i]["bbox"]), confidence=None, reading_order=rank)
    entry.update(extraction_method="DIGITAL_PDF", coordinate_space="pdf_points", ocr_status="NOT_REQUIRED")


def _preprocess_failed(PP, index: int, exc: Exception) -> dict:
    report = PP.not_required(index)
    report.update(preprocessing_status=PP.FAILED, errors=[f"Preprocessing failed ({type(exc).__name__})."])
    return report


def _run_ocr(entry: dict, img, render, index: int, OP, cfg: dict, preprocessed: bool) -> None:
    """OCR one page into `entry`. `img` is the Phase 2 image, or None when Phase 2 failed / was off."""
    notes = list(entry.get("warnings", []))
    if img is None:
        try:
            img = render()
        except Exception as exc:  # noqa: BLE001 - this page only
            entry.update(OP.failed(f"The page could not be rendered for OCR ({type(exc).__name__})."))
            return
        if preprocessed:
            notes.append("Preprocessing did not produce an image; OCR ran on the unprocessed page.")
    result = OP.ocr_page(img, index, cfg, (entry.get("preprocessing") or {}).get("image_quality"))
    result["warnings"] = notes + result["warnings"]
    entry.update(result)


def _drop_words(result: dict) -> None:
    """The internal word boxes of digital pages are not part of the response unless BANK_TXN_WORDS_IN_RESPONSE=true."""
    from app.agents.bank_statement.transactions import config as TC
    if not TC.load().words_in_response:
        for p in result["pages"]:
            p.pop("_words", None)


def _classified(result: dict, classify: bool, fields: bool = True, mask_value: bool = True, txns: bool = True) -> dict:
    """Phase 4 `document_classification` and Phase 5 `bank_account_info` (additive; a failure is a warning, never a
    failed upload). Phase 5 runs whatever the Phase 4 verdict is: an invoice's bank details are then visible, with the
    FAIL classification beside them."""
    if fields:
        from app.agents.bank_statement import fields as F
        if F.settings()["enabled"]:
            try:
                result["bank_account_info"] = F.extract_fields(result["pages"], mask_value)
            except Exception as exc:  # noqa: BLE001
                logger.exception("field extraction failed")
                result["warnings"].append(f"Bank account fields could not be extracted ({type(exc).__name__}).")
    if txns:
        from app.agents.bank_statement.transactions import config as TC
        from app.agents.bank_statement.transactions.extract import extract_transactions
        tcfg = TC.load()
        if tcfg.enabled:
            try:
                result.update(extract_transactions(result["pages"], tcfg))
            except Exception as exc:  # noqa: BLE001
                logger.exception("transaction extraction failed")
                result["warnings"].append(f"Transactions could not be extracted ({type(exc).__name__}).")
    if not classify:
        _drop_words(result)
        return result
    from app.agents.bank_statement import classify as C
    from app.agents.bank_statement.classify_config import load
    cfg = load()
    if cfg.enabled:
        try:
            result["document_classification"] = C.classify(result["pages"], cfg)
        except Exception as exc:  # noqa: BLE001
            logger.exception("classification failed")
            result["warnings"].append(f"Classification could not be completed ({type(exc).__name__}).")
    _drop_words(result)
    return result


def ingest(data: bytes, filename: str, preprocess: bool = True, ocr: bool = True, classify: bool = True,
           extract_fields: bool = True, mask_value: bool = True, extract_transactions: bool = True) -> dict:
    doc_id = str(uuid.uuid4())
    suffix = Path(filename or "").suffix.lower()
    ftype = suffix.lstrip(".") or "unknown"
    if suffix != ".pdf" and suffix not in _IMAGES:
        return _fail(doc_id, filename, ftype, "UNSUPPORTED_FILE_TYPE", f"Unsupported file type: {suffix or 'unknown'}.")
    verdict = upload_gate.check(data, filename)          # empty, too large, wrong bytes, corrupt, malware
    if not verdict.allowed:
        return _fail(doc_id, filename, ftype, verdict.code, verdict.message)
    from app.agents.bank_statement import ocr_pages as OP
    from app.agents.bank_statement import preprocess_pages as PP

    prep = preprocess and bool(PP.settings()["enabled"])
    ocr_cfg = OP.settings()
    do_ocr = ocr and bool(ocr_cfg["enabled"])
    if prep:
        try:
            PP.sweep_old()                                   # processed pages older than the TTL
        except Exception:  # noqa: BLE001
            logger.debug("processed-page sweep skipped")

    if suffix in _IMAGES:
        try:
            loaded = PP.load_image(data)
        except Exception:  # noqa: BLE001
            return _fail(doc_id, filename, ftype, "CORRUPT_IMAGE", "The image is damaged and cannot be decoded.")
        page, img = _page_fields(1), None
        if prep:
            try:
                img, page["preprocessing"] = PP.process_page(loaded, 1, doc_id, photo=True)
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                page["preprocessing"] = _preprocess_failed(PP, 1, exc)
        else:
            img = loaded
        warnings: list[str] = []
        if do_ocr:
            _run_ocr(page, img, lambda: loaded, 1, OP, ocr_cfg, prep)
            status = OP.overall_status([page])
        else:
            warnings.append("OCR was not requested for this image file.")
            status = "OCR_REQUIRED"
        return _classified(_result(doc_id, filename, ftype, status, total_pages=1, pages=[page], warnings=warnings,
                                   extraction_summary=OP.summarize([page])), classify, extract_fields, mask_value, extract_transactions)

    import pymupdf

    from app.agents.bank_statement import page_routing as R
    from app.agents.bank_statement.extract import page_cap

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:  # noqa: BLE001
        return _fail(doc_id, filename, ftype, "CORRUPT_PDF", "The PDF is damaged and cannot be opened.")
    with doc:
        if doc.needs_pass:
            return _fail(doc_id, filename, ftype, "PDF_ENCRYPTED",
                         "The PDF is password-protected or encrypted. Upload an unlocked copy.")
        total, cap, warnings, pages, routes = doc.page_count, page_cap(), [], [], []
        if total > cap:
            warnings.append(f"The PDF has {total} pages; only the first {cap} were read.")
        min_side = float(R.settings()["min_image_side_pt"])
        limit = int(PP.settings()["max_pages"])
        prepared, limit_noted = 0, False
        from app.agents.bank_statement.transactions import config as _TC
        want_words = extract_transactions and _TC.load().enabled
        for index, page in enumerate(doc, start=1):
            if index > cap:
                break
            text = page.get_text("text") or ""
            route, reason = R.classify(len(text.strip()), R._printable_ratio(text), R._image_coverage(page, min_side))
            routes.append(route)
            entry = _page_fields(index, text, [{"bbox": [round(v, 1) for v in b[:4]], "text": b[4]}
                                               for b in page.get_text("blocks") if b[6] == 0])
            if route != R.OCR:
                _digital(entry)                              # the Phase 1 text is the result; no render, no OCR
                if want_words:
                    entry["_words"] = [list(w[:5]) for w in page.get_text("words")]
                if prep:
                    entry["preprocessing"] = PP.not_required(index, "Digital text layer: preprocessing not needed.")
            else:
                warnings.append(f"Page {index} has no usable text layer ({reason}): OCR required.")
                if (prep or do_ocr) and prepared >= limit:
                    if prep:
                        entry["preprocessing"] = PP.not_required(index, "Page limit for preprocessing reached.")
                    if do_ocr:
                        entry.update(OP.skipped("Page limit reached: this page was not read by OCR."))
                    if not limit_noted:
                        warnings.append(f"Only the first {limit} pages needing OCR were processed.")
                        limit_noted = True
                elif prep or do_ocr:
                    prepared += 1
                    img = None
                    if prep:
                        try:
                            img, entry["preprocessing"] = PP.process_page(PP.render_page(page), index, doc_id)
                        except Exception as exc:  # noqa: BLE001 - this page only
                            entry["preprocessing"] = _preprocess_failed(PP, index, exc)
                    if do_ocr:
                        _run_ocr(entry, img, lambda p=page: PP.render_page(p), index, OP, ocr_cfg, prep)
                    img = None                               # one page image alive at a time
            pages.append(entry)
    scanned = routes.count(R.OCR)
    pdf_type = "digital" if not scanned else "scanned" if scanned == len(routes) else "mixed"
    logger.info("ingest pages=%d pdf_type=%s", total, pdf_type)       # counts only, never content
    if not scanned:
        status = "SUCCESS"
    elif do_ocr:
        status = OP.overall_status(pages)
    else:
        status = "OCR_REQUIRED"
    return _classified(_result(doc_id, filename, ftype, status, total_pages=total, pdf_type=pdf_type, pages=pages,
                               warnings=warnings, extraction_summary=OP.summarize(pages)), classify, extract_fields, mask_value, extract_transactions)
