"""
AUTO-ORIENTATION OF A CARD PHOTO, BEFORE THE FIRST OCR PASS (2026-11-30, owner: "koi ulta dale toh auto sidha OCR ho").

An upside-down or sideways PAN / licence / voter card / passport used to be read upright first and fixed only by
retries: MEASURED 2026-11-30 on the synthetic held-out set (8 clean cards x 4 turns): fields 100 % upright, 93.8 %
at 90 degrees (PAN holder / father names swapped), 87.5 % at 180 degrees (passport names), and ~2x the time at every
turn. Here the page is turned upright FIRST, from RapidOCR's own models, so the normal passes read it as if it had
been uploaded straight:

  1. TEXT DETECTION on the downscaled page (the detector the first pass runs anyway): the text-line boxes.
  2. SIDEWAYS: most boxes taller than wide -> a quarter turn. Which way is decided by step 3 on the page turned one
     way (the 0 / 180 classifier then says whether that way was right).
  3. UPSIDE DOWN: the widest lines are cut out and RapidOCR's per-line 0 / 180 classifier votes; the page is turned
     half round only when a clear majority of confident votes say 180.

Every decision needs evidence (enough lines, a clear majority): anything short of it leaves the image as it came --
an upright card is never turned. EXIF orientation is applied earlier, at load (preprocess.load / workflow).
Settings (environment): DOCUMENT_AUTO_ORIENT (true | false, default true), DOCUMENT_AUTO_ORIENT_MIN_LINES (3),
DOCUMENT_AUTO_ORIENT_SHARE (0.6: the share of confident votes / tall boxes needed), DOCUMENT_AUTO_ORIENT_MAX_LINES
(12: the lines the classifier reads).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return (os.getenv("DOCUMENT_AUTO_ORIENT", "true") or "true").strip().lower() not in {"0", "false", "no", "off"}


def _num(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


@dataclass
class Orientation:
    """The counter-clockwise turn applied (PIL degrees: 0, 90, 180, 270) and the evidence for it."""

    turned: int = 0
    evidence: dict[str, Any] = field(default_factory=dict)


def _boxes(rapid, array: np.ndarray) -> list[np.ndarray]:
    boxes, _elapsed = rapid.text_det(array)
    return [] if boxes is None else list(boxes)


def _size(box: np.ndarray) -> tuple[float, float]:
    """(width, height) of a detected quadrilateral (its two side lengths)."""
    w = float(np.linalg.norm(box[1] - box[0]))
    h = float(np.linalg.norm(box[3] - box[0]))
    return w, h


def _upside_down_share(rapid, array: np.ndarray, boxes: list[np.ndarray]) -> tuple[float, int]:
    """(share of confident votes for 180 degrees, how many lines voted) on the widest horizontal lines."""
    wide = [b for b in boxes if _size(b)[0] >= 1.5 * _size(b)[1]]
    wide.sort(key=lambda b: -_size(b)[0])
    wide = wide[: int(_num("DOCUMENT_AUTO_ORIENT_MAX_LINES", 12))]
    if not wide:
        return 0.0, 0
    crops = rapid.get_crop_img_list(array, np.array(wide))
    _imgs, results, _elapsed = rapid.text_cls(crops)
    votes = [(str(label), float(score)) for label, score in results]
    confident = [label for label, score in votes if score >= 0.9]
    if not confident:
        return 0.0, 0
    return sum(1 for label in confident if label == "180") / len(confident), len(confident)


def upright(image, engine) -> tuple[Any, Orientation]:
    """
    `image` (PIL, full resolution) turned upright, and what was done. Only for a RapidOCR engine; anything else, or
    no clear evidence, returns the image unchanged. Never raises: orientation is a help, not a requirement.
    """
    from app.agents.document_agent import preprocess

    rapid = getattr(engine, "_engine", None)
    if not enabled() or rapid is None or not hasattr(rapid, "text_det") or not hasattr(rapid, "text_cls"):
        return image, Orientation()
    try:
        min_lines = int(_num("DOCUMENT_AUTO_ORIENT_MIN_LINES", 3))
        share = _num("DOCUMENT_AUTO_ORIENT_SHARE", 0.6)
        # THE DETECTOR ON A SMALLER COPY (2026-12-03, owner "docs k timing thik kro"): orientation needs only the line
        # boxes' shapes and a few line crops, not the OCR-size page -- the detector's cost grows with the pixels, so
        # DOCUMENT_AUTO_ORIENT_MAX_SIDE (640) instead of the OCR size (1024) is ~0.4x the work. 0 = the OCR size.
        side = int(_num("DOCUMENT_AUTO_ORIENT_MAX_SIDE", 640))
        small = preprocess.standard(image)
        if side and max(small.size) > side:
            small = preprocess.fit(small, side)
        array = preprocess.to_array(small)
        boxes = _boxes(rapid, array)
        if len(boxes) < min_lines:
            return image, Orientation(evidence={"lines": len(boxes), "decision": "too_few_lines"})
        tall = sum(1 for b in boxes if _size(b)[1] > 1.5 * _size(b)[0])
        evidence: dict[str, Any] = {"lines": len(boxes), "tall_share": round(tall / len(boxes), 2)}
        turn = 0
        if tall / len(boxes) >= share:                  # sideways: try one quarter turn, the classifier says
            turn = 90                                   # whether it was the right one
            small = small.rotate(90, expand=True)
            array = preprocess.to_array(small)
            # re-detected on the turned page, NOT the first boxes turned by arithmetic: tried 2026-12-03, a detector's
            # boxes around UPRIGHT text are loose, and turned they gave the 0 / 180 classifier fewer, wrong votes
            # (2 of 192 sample turns decided the opposite way). Accuracy before the ~1 s.
            boxes = _boxes(rapid, array)
            if len(boxes) < min_lines:
                return image, Orientation(evidence={**evidence, "decision": "sideways_unclear"})
        upside, voters = _upside_down_share(rapid, array, boxes)
        evidence.update(upside_share=round(upside, 2), voters=voters)
        if voters >= min_lines and upside >= share:
            turn = (turn + 180) % 360
        evidence["decision"] = f"turn_{turn}" if turn else "upright"
        if not turn:
            return image, Orientation(evidence=evidence)
        logger.info("document auto-orient: turned %d degrees (%s)", turn, evidence)
        return image.rotate(turn, expand=True), Orientation(turned=turn, evidence=evidence)
    except Exception as exc:  # noqa: BLE001 - no orientation evidence: the image as it came
        logger.debug("auto-orient unavailable: %s", type(exc).__name__)
        return image, Orientation(evidence={"decision": f"error:{type(exc).__name__}"})


__all__ = ["Orientation", "enabled", "upright"]
