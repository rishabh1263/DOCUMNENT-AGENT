"""
Phase 3: OCR of ONE page image (normally the Phase 2 output) -> the page-level result. Never raises.
No classification, no field or transaction extraction, no character "correction": text is returned as read, with
its confidence, so a later phase decides what to trust. Nothing here logs text -- only counts and statuses.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from app.agents.bank_statement import ocr_service as S
from app.agents.bank_statement import reading_order as RO

logger = logging.getLogger(__name__)

CONFIG = Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
SUCCESS, LOW, INSUFFICIENT, BLANK, FAILED, SKIPPED = (
    "SUCCESS", "LOW_CONFIDENCE", "INSUFFICIENT_TEXT", "BLANK", "FAILED", "SKIPPED")

_DEFAULTS: dict[str, Any] = {
    "enabled": True, "engine": "paddleocr", "language": "en", "model_dir": "", "det_limit_side": 2000,
    "timeout_seconds": 60, "low_confidence": 0.85, "min_text_blocks": 5, "blank_ink_fraction": 0.001,
}


@lru_cache(maxsize=1)
def _file_settings() -> dict[str, Any]:
    try:
        section = (yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}).get("ocr") or {}
    except Exception:  # noqa: BLE001 - no config: the defaults
        section = {}
    return {**_DEFAULTS, **section}


def settings() -> dict[str, Any]:
    """The `ocr:` section; env BANK_STATEMENT_OCR_ENGINE overrides the engine (read per call, so it can change)."""
    cfg = dict(_file_settings())
    if os.getenv("BANK_STATEMENT_OCR_ENGINE"):
        cfg["engine"] = os.environ["BANK_STATEMENT_OCR_ENGINE"].strip().lower()
    return cfg


def _base(img, **kw) -> dict[str, Any]:
    return {"extraction_method": "OCR", "extracted_text": "", "text_blocks": [], "average_confidence": None,
            "ocr_status": FAILED, "coordinate_space": "processed_image_pixels",
            "page_size": [img.width, img.height] if img is not None else None,
            "warnings": [], "errors": [], **kw}


def skipped(reason: str) -> dict[str, Any]:
    return _base(None, ocr_status=SKIPPED, warnings=[reason])


def failed(message: str) -> dict[str, Any]:
    return _base(None, errors=[message])


def ocr_page(img, page_number: int, cfg: dict[str, Any] | None = None,
             image_quality: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or settings()
    page = _base(img)
    try:
        grey = np.asarray(img.convert("L"))
        if float((grey < 160).mean()) < float(cfg["blank_ink_fraction"]):
            page.update(ocr_status=BLANK)
            page["warnings"].append("Blank page: OCR skipped.")
            return page
        if image_quality and image_quality.get("too_small"):
            page["warnings"].append("Very low resolution: the text may not be readable.")
        provider = S.get_provider(cfg)
        elements = S.read_with_timeout(provider, np.asarray(img.convert("RGB")), float(cfg["timeout_seconds"]))
    except (S.OcrUnavailable, S.OcrTimeout) as exc:
        page["errors"].append(str(exc))
        return page
    except Exception as exc:  # noqa: BLE001 - this page only
        logger.warning("ocr page=%d failed (%s)", page_number, type(exc).__name__)
        page["errors"].append(f"OCR failed ({type(exc).__name__}).")
        return page

    blocks = RO.arrange(elements)
    page["text_blocks"], page["extracted_text"] = blocks, RO.page_text(blocks)
    confidences = [b["confidence"] for b in blocks]
    page["average_confidence"] = round(sum(confidences) / len(confidences), 4) if confidences else None
    if len(blocks) < int(cfg["min_text_blocks"]):
        page["ocr_status"] = INSUFFICIENT
        page["warnings"].append("Too little text was found on this page.")
    elif page["average_confidence"] < float(cfg["low_confidence"]):
        page["ocr_status"] = LOW
        page["warnings"].append("Low OCR confidence: this page needs review.")
    else:
        page["ocr_status"] = SUCCESS
    logger.info("ocr page=%d status=%s blocks=%d", page_number, page["ocr_status"], len(blocks))
    return page


def summarize(pages: list[dict]) -> dict[str, Any]:
    """Counts and averages only; the text itself stays on the pages."""
    ocr = [p for p in pages if p.get("extraction_method") == "OCR"]
    confidences = [p["average_confidence"] for p in ocr if p.get("average_confidence") is not None]

    def count(status: str) -> int:
        return sum(1 for p in ocr if p.get("ocr_status") == status)

    return {"pages_total": len(pages),
            "pages_digital": sum(1 for p in pages if p.get("extraction_method") == "DIGITAL_PDF"),
            "pages_ocr": len(ocr), "pages_ocr_success": count(SUCCESS), "pages_failed": count(FAILED),
            "pages_skipped": count(SKIPPED), "pages_blank": count(BLANK),
            "pages_low_confidence": count(LOW), "pages_insufficient_text": count(INSUFFICIENT),
            "text_blocks": sum(len(p["text_blocks"]) for p in pages),
            "average_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None}


def overall_status(pages: list[dict]) -> str:
    """SUCCESS | PARTIAL | FAILED over the pages that needed OCR (a digital-only document is SUCCESS)."""
    ocr = [p for p in pages if p.get("extraction_method") == "OCR"]
    if not ocr or all(p["ocr_status"] == SUCCESS for p in ocr):
        return "SUCCESS"
    return "FAILED" if all(p["ocr_status"] in (FAILED, SKIPPED) for p in ocr) else "PARTIAL"
