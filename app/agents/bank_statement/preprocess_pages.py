"""
Phase 2: image preprocessing of scanned bank-statement pages and phone photos, before OCR (Phase 3).

    process_page(image, page_number, doc_id, photo=False) -> (processed image | None, report dict)

Conditional, in this order, each step its own function and each applied only when something measured asks for it:

    assess            sharpness, brightness, contrast, size (never rejects: reported, not judged)
    boundary + warp   PHOTOS ONLY, and BEFORE rotation: the background is cut away so the text lines can be measured
    rotation          90 / 180 / 270 by Tesseract OSD, only when it is confident (no Tesseract: sideways is reported, not guessed)
    deskew            only when the tilt is between skew_min_deg and skew_max_deg; new corners filled with the paper colour
    enhance           contrast / brighten / sharpen / denoise per the quality findings; adaptive threshold off by default

The original is never touched: every step returns a new image, and the result is written (PNG) under
BANK_STATEMENT_PROCESSED_DIR, one folder per document, never beside the upload. Nothing here reads or logs any
document text -- only decisions and numbers. Thresholds: app/config/financial_documents.yaml `preprocessing`.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps

from app.agents.document_agent import preprocess, quality, scan_text

logger = logging.getLogger(__name__)

CONFIG = Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
SUCCESS, PARTIAL, FAILED, NOT_REQUIRED = "SUCCESS", "PARTIAL_SUCCESS", "FAILED", "NOT_REQUIRED"

_DEFAULTS: dict[str, Any] = {
    "enabled": True, "max_pages": 20, "render_dpi": 200, "osd_min_confidence": 1.5, "skew_min_deg": 0.5,
    "skew_max_deg": 15, "max_side_px": 3000, "denoise": "auto", "contrast": "auto", "sharpen": "auto",
    "adaptive_threshold": False,
}


@lru_cache(maxsize=1)
def settings() -> dict[str, Any]:
    try:
        section = (yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}).get("preprocessing") or {}
    except Exception:  # noqa: BLE001 - no config: the defaults
        section = {}
    return {**_DEFAULTS, **section}


# --------------------------------------------------------------------------------------------- files ------------
def output_dir() -> Path:
    return Path(os.getenv("BANK_STATEMENT_PROCESSED_DIR") or Path(tempfile.gettempdir()) / "bank_statement_processed")


_DOC_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")


def save(img: Image.Image, doc_id: str, page_number: int) -> str:
    """Write the processed page as PNG; returns the reference `<doc_id>/page_<n>.png` (relative to output_dir)."""
    if not _DOC_ID.match(doc_id):
        raise ValueError("invalid document id")
    folder = output_dir() / doc_id
    folder.mkdir(parents=True, exist_ok=True)
    img.save(folder / f"page_{page_number}.png", format="PNG")
    return f"{doc_id}/page_{page_number}.png"


def cleanup(doc_id: str) -> None:
    if _DOC_ID.match(doc_id):
        shutil.rmtree(output_dir() / doc_id, ignore_errors=True)


def sweep_old(hours: float | None = None) -> int:
    """Delete processed folders older than BANK_STATEMENT_PROCESSED_TTL_HOURS (default 24). Returns how many."""
    ttl = hours if hours is not None else float(os.getenv("BANK_STATEMENT_PROCESSED_TTL_HOURS") or 24)
    root, removed, cutoff = output_dir(), 0, time.time() - ttl * 3600
    if not root.is_dir():
        return 0
    for child in root.iterdir():
        try:
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


# ------------------------------------------------------------------------------------------------ loading -------
def load_image(data: bytes) -> Image.Image:
    """An uploaded image as RGB, upright by its EXIF tag (phones store the sensor orientation there)."""
    import io

    with Image.open(io.BytesIO(data)) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def render_page(page: Any, dpi: int | None = None) -> Image.Image:
    """One PyMuPDF page as RGB, at `dpi` but never larger than max_side_px on the long side (memory)."""
    s = settings()
    dpi = int(dpi or s["render_dpi"])
    long_side_pt = max(page.rect.width, page.rect.height) or 1
    dpi = max(50, min(dpi, int(float(s["max_side_px"]) / long_side_pt * 72)))
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


# ----------------------------------------------------------------------------------------------- the steps ------
def assess(img: Image.Image) -> tuple[quality.QualityReport, dict[str, Any]]:
    """Size, sharpness, brightness, contrast of the page. Never raises, never rejects."""
    report = quality.analyse(img)
    grey = np.asarray(img.convert("L"))
    low, high = np.percentile(grey, (5, 95))
    info = {
        "width": img.width, "height": img.height,
        "sharpness": report.metrics.get("focus"),          # variance of the Laplacian: higher = sharper
        "brightness": round(float(grey.mean()), 1),         # mean luminance 0-255
        "contrast": round(float(high - low), 1),            # spread of the 5th-95th percentile
        "too_small": report.has(quality.LOW_RESOLUTION),
        # overexposure / glare are tuned for ID cards and fire on any mostly-white statement page: left out
        "findings": [c for c in report.reason_codes() if "OVEREXPOSED" not in c and "GLARE" not in c],
        "measured": report.analysed,
    }
    return report, info


def _fill_colour(img: Image.Image) -> tuple[int, int, int]:
    """The paper colour: the median of the image's border pixels (a white page, a grey scan, a yellowed sheet)."""
    a = np.asarray(img.convert("RGB"))
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(v) for v in np.median(edge, axis=0))


def _looks_sideways(img: Image.Image) -> bool:
    """
    Text lines run top to bottom instead of left to right (a 90 or 270 degree page), without OCR.

    Inside the text's bounding box, upright lines leave many EMPTY ROWS (the gaps between lines) and few empty
    columns; a sideways page is the reverse. Ruled table lines are removed first. LIMIT: a pure grid of aligned
    columns has empty gaps in both directions, so it is undecidable and returns False (not sideways) -- the
    answer is "not determined", never a wrong turn.
    """
    import cv2

    grey = np.asarray(img.convert("L"))
    scale = min(1.0, 800 / max(grey.shape))
    if scale < 1:
        grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(cv2.GaussianBlur(grey, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = ink.shape
    rules = cv2.bitwise_or(
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 12), 1))),
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 12)))))
    text = cv2.bitwise_and(ink, cv2.bitwise_not(rules)) > 0
    if text.mean() < 0.005:
        return False                                    # nothing to judge
    ys, xs = np.where(text)
    box = text[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rows, cols = box.sum(axis=1).astype(float), box.sum(axis=0).astype(float)
    empty_rows = float((rows <= 0.02 * rows.max()).mean())
    empty_cols = float((cols <= 0.02 * cols.max()).mean())
    return empty_cols - empty_rows > 0.15


def detect_rotation(img: Image.Image) -> tuple[int | None, float, str]:
    """(degrees clockwise to turn it upright | None = not determined, confidence, method)."""
    degrees, confidence = scan_text.estimate_rotation(img)
    if confidence > 0:
        return degrees % 360, confidence, "osd"
    try:
        if _looks_sideways(img):
            return None, 0.0, "sideways_unresolved"
    except Exception:  # noqa: BLE001
        pass
    return None, 0.0, "none"


def deskew_page(img: Image.Image, angle: float) -> Image.Image:
    return img.rotate(angle, expand=True, resample=Image.BICUBIC, fillcolor=_fill_colour(img))


def _enabled(mode: Any, wanted: bool) -> bool:
    return mode is True or (mode == "auto" and wanted)


def enhance(img: Image.Image, report: quality.QualityReport) -> tuple[Image.Image, list[str]]:
    """Only the fixes the quality findings ask for (or config forces). Gentle by design: small digits must survive."""
    s = settings()
    # NOT preprocess_plan.plan(): its overexposure / glare findings are tuned for ID cards and fire on every
    # white statement page. Only the defects that matter for printed statements are acted on.
    wanted = set()
    if report.has(quality.LOW_CONTRAST):
        wanted.add("contrast")
    if report.has(quality.TOO_DARK):
        wanted.add("brighten")
    if report.has(quality.BLURRY) or report.has(quality.SEVERELY_BLURRY):
        wanted.add("sharpen")
    if report.has(quality.NOISY):
        wanted.add("denoise")
    steps: list[tuple[str, Any]] = []
    if _enabled(s["contrast"], "contrast" in wanted):
        steps.append(("contrast", preprocess.boost_contrast))
    if "brighten" in wanted and s["contrast"] is not False:
        steps.append(("brighten", preprocess.brighten))
    if _enabled(s["denoise"], "denoise" in wanted):
        steps.append(("denoise", preprocess.denoise))
    if _enabled(s["sharpen"], "sharpen" in wanted):
        steps.append(("sharpen", preprocess.sharpen))
    applied: list[str] = []
    for label, build in steps:
        img = build(img)
        applied.append(label)
    if s["adaptive_threshold"] is True:
        import cv2

        grey = np.asarray(img.convert("L"))
        img = Image.fromarray(cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                    cv2.THRESH_BINARY, 31, 15)).convert("RGB")
        applied.append("adaptive_threshold")
    return img, applied


# ----------------------------------------------------------------------------------------------- one page -------
def _empty_report(page_number: int, status: str, **kw) -> dict[str, Any]:
    return {"page_number": page_number, "original_dimensions": None, "processed_dimensions": None,
            "detected_rotation": None, "applied_rotation": 0, "detected_skew_angle": None,
            "applied_skew_correction": 0.0, "document_boundary_detected": False,
            "perspective_correction_applied": False, "image_enhancement_applied": [], "image_quality": None,
            "preprocessing_status": status, "warnings": [], "errors": [], "processed_image_reference": None, **kw}


def not_required(page_number: int, reason: str = "") -> dict[str, Any]:
    return _empty_report(page_number, NOT_REQUIRED, warnings=[reason] if reason else [])


def process_page(img: Image.Image, page_number: int, doc_id: str, *, photo: bool = False,
                 persist: bool = True) -> tuple[Image.Image | None, dict[str, Any]]:
    """Preprocess ONE page. A failure is reported in this page's report; it never raises."""
    s = settings()
    report = _empty_report(page_number, SUCCESS, original_dimensions=[img.width, img.height])
    warnings, errors = report["warnings"], report["errors"]
    try:
        work = img
        if max(work.size) > int(s["max_side_px"]):
            work = work.copy()
            work.thumbnail((int(s["max_side_px"]),) * 2, Image.LANCZOS)
            warnings.append(f"Large image downscaled to {work.width}x{work.height} for processing.")
        quality_report, info = assess(work)
        report["image_quality"] = info
        changed = False

        if photo:                                           # boundary + perspective first: it removes the background
            quad = preprocess.find_quad(work)
            report["document_boundary_detected"] = quad is not None
            if quad is not None:
                work, changed = preprocess.warp(work, quad), True
                report["perspective_correction_applied"] = True
            else:
                warnings.append("Document boundary not found; perspective correction not applied.")

        degrees, confidence, method = detect_rotation(work)
        report["detected_rotation"] = degrees
        if degrees and confidence >= float(s["osd_min_confidence"]):
            work = work.rotate(-degrees, expand=True, fillcolor=_fill_colour(work))
            report["applied_rotation"], changed = degrees, True
        elif method == "sideways_unresolved":
            warnings.append("The page looks sideways (90 or 270 degrees) but the direction could not be "
                            "determined without Tesseract; not rotated.")
        elif degrees:
            warnings.append(f"Rotation of {degrees} degrees detected with low confidence; not applied.")

        angle = scan_text.estimate_skew(work, max_deg=float(s["skew_max_deg"]))
        report["detected_skew_angle"] = angle
        if abs(angle) >= float(s["skew_min_deg"]):
            work, changed = deskew_page(work, angle), True
            report["applied_skew_correction"] = angle

        if quality_report.analysed:
            work, steps = enhance(work, quality_report)
            report["image_enhancement_applied"] = steps
            changed = changed or bool(steps)
        else:
            warnings.append("Image quality could not be measured; no enhancement applied.")

        report["processed_dimensions"] = [work.width, work.height]
        if persist:
            report["processed_image_reference"] = save(work, doc_id, page_number)
        if [w for w in warnings if not w.startswith("Large image")]:
            report["preprocessing_status"] = PARTIAL        # something was attempted or needed and could not be done
        elif not changed:
            report["preprocessing_status"] = NOT_REQUIRED
        logger.info("preprocess page=%d status=%s rotation=%s skew=%.1f boundary=%s enhance=%s", page_number,
                    report["preprocessing_status"], report["applied_rotation"], report["applied_skew_correction"],
                    report["document_boundary_detected"], report["image_enhancement_applied"])
        return work, report
    except Exception as exc:  # noqa: BLE001 - this page only
        logger.warning("preprocess page=%d failed (%s)", page_number, type(exc).__name__)
        report["preprocessing_status"] = FAILED
        errors.append(f"Preprocessing failed ({type(exc).__name__}).")
        return None, report


__all__ = ["FAILED", "NOT_REQUIRED", "PARTIAL", "SUCCESS", "assess", "cleanup", "deskew_page", "detect_rotation",
           "enhance", "load_image", "not_required", "output_dir", "process_page", "render_page", "save", "settings",
           "sweep_old"]
