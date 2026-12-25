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


def _tall_share(boxes: list[np.ndarray]) -> float:
    """The share of TEXT LENGTH in tall boxes (each line weighted by its long side): a card's long lines decide, not
    the many tiny boxes around it (2026-12-16: keyboard key labels behind a sideways licence held the count of tall
    boxes at 0.58, under the 0.6 needed, and the card was read sideways)."""
    total = tall = 0.0
    for b in boxes:
        w, h = _size(b)
        total += max(w, h)
        if h > 1.5 * w:
            tall += h
    return tall / total if total else 0.0


def _wide_length(boxes: list[np.ndarray]) -> float:
    """The total length of the WIDE (horizontal) text lines."""
    return sum(_size(b)[0] for b in boxes if _size(b)[0] >= 1.5 * _size(b)[1])


def _decide(rapid, small, min_lines: int, share: float) -> tuple[int, dict[str, Any], bool]:
    """(turn, evidence, sure) on one copy of the page. `sure`: enough lines and votes, and nothing near a threshold."""
    from app.agents.document_agent import preprocess

    array = preprocess.to_array(small)
    boxes = _boxes(rapid, array)
    if len(boxes) < min_lines:
        return 0, {"lines": len(boxes), "decision": "too_few_lines"}, False
    tall = _tall_share(boxes)
    evidence: dict[str, Any] = {"lines": len(boxes), "tall_share": round(tall, 2), "side": max(small.size)}
    turn = 0
    sideways = tall >= share
    turned_boxes = None
    if abs(tall - share) < 0.25:
        # UNCLEAR (2026-12-16: a sideways licence tilted on a keyboard measured 0.52; a 216 px card 0.51): the page is
        # also read turned a quarter, and the way with MORE HORIZONTAL TEXT (wide lines, by length) is the right axis
        turned_small = small.rotate(90, expand=True)
        turned_boxes = _boxes(rapid, preprocess.to_array(turned_small))
        flat_here, flat_turned = _wide_length(boxes), _wide_length(turned_boxes)
        evidence.update(wide_here=round(flat_here), wide_turned=round(flat_turned))
        if max(flat_here, flat_turned) > 0:
            sideways = flat_turned > 1.2 * flat_here
            tall = 1.0 if flat_turned > 1.6 * flat_here else 0.0 if flat_here > 1.6 * flat_turned else tall
    if sideways:                                    # sideways: try one quarter turn, the classifier says
        turn = 90                                   # whether it was the right one
        small = small.rotate(90, expand=True)
        array = preprocess.to_array(small)
        # re-detected on the turned page, NOT the first boxes turned by arithmetic: tried 2026-12-03, a detector's
        # boxes around UPRIGHT text are loose, and turned they gave the 0 / 180 classifier fewer, wrong votes
        boxes = turned_boxes if turned_boxes is not None else _boxes(rapid, array)
        if len(boxes) < min_lines:
            return 0, {**evidence, "decision": "sideways_unclear"}, False
    upside, voters = _upside_down_share(rapid, array, boxes)
    evidence.update(upside_share=round(upside, 2), voters=voters)
    if voters >= min_lines and upside >= share:
        turn = (turn + 180) % 360
    sure = (evidence["lines"] >= 6 and voters >= min_lines and abs(tall - share) >= 0.2
            and (upside >= 0.75 or upside <= 0.25))
    evidence["decision"] = f"turn_{turn}" if turn else "upright"
    return turn, evidence, sure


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
        page = preprocess.standard(image)
        small = preprocess.fit(page, side) if side and max(page.size) > side else page
        turn, evidence, sure = _decide(rapid, small, min_lines, share)
        # A SECOND, LARGER LOOK WHEN THE FIRST IS NOT SURE (2026-12-16 hard test): a licence photographed small inside
        # a 12 MP picture (a laptop, a desk) had 2 readable lines at 640 px -- left sideways / upside down. Only
        # pages bigger than the first look, and only when unsure: an upright clear card pays nothing more.
        big = int(_num("DOCUMENT_AUTO_ORIENT_RETRY_SIDE", 1600))
        if not sure and big and max(page.size) > max(small.size):
            larger = preprocess.fit(page, big) if max(page.size) > big else page
            turn2, evidence2, sure2 = _decide(rapid, larger, min_lines, share)
            if sure2 or evidence2.get("lines", 0) > evidence.get("lines", 0):
                turn, evidence = turn2, {**evidence2, "first_look": evidence}
        if not turn:
            return image, Orientation(evidence=evidence)
        logger.info("document auto-orient: turned %d degrees (%s)", turn, evidence)
        return image.rotate(turn, expand=True), Orientation(turned=turn, evidence=evidence)
    except Exception as exc:  # noqa: BLE001 - no orientation evidence: the image as it came
        logger.debug("auto-orient unavailable: %s", type(exc).__name__)
        return image, Orientation(evidence={"decision": f"error:{type(exc).__name__}"})


def lazy() -> bool:
    """DOCUMENT_AUTO_ORIENT_LAZY (default true): judge orientation from the first pass's own boxes; the up-front
    detection runs only when they do not show a clearly upright card."""
    return enabled() and (os.getenv("DOCUMENT_AUTO_ORIENT_LAZY", "true") or "true").strip().lower() not in {
        "0", "false", "no", "off"}


def clearly_upright(image, tokens, engine) -> bool:
    """True only on clear evidence from a first pass read upright: enough lines, few tall boxes, and the 0/180 line
    classifier on its widest lines voting (almost) all 0. Anything less -> False (upright() then decides, as
    before). Never raises."""
    rapid = getattr(engine, "_engine", None)
    if rapid is None or not hasattr(rapid, "text_cls"):
        return False
    try:
        min_lines = int(_num("DOCUMENT_AUTO_ORIENT_MIN_LINES", 3))
        words = [t for t in tokens or [] if (getattr(t, "text", "") or "").strip()
                 and (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
        if len(words) < min_lines:
            return False
        tall = sum(1 for t in words if (t.y1 - t.y0) > 1.5 * (t.x1 - t.x0))
        if tall / len(words) >= 0.25:
            return False
        wide = [t for t in words if (t.x1 - t.x0) >= 1.5 * (t.y1 - t.y0)]
        wide.sort(key=lambda t: -(t.x1 - t.x0))
        wide = wide[: int(_num("DOCUMENT_AUTO_ORIENT_MAX_LINES", 12))]
        if len(wide) < min_lines:
            return False
        rgb = image.convert("RGB")
        crops = []
        for t in wide:
            box = (max(0, int(t.x0)), max(0, int(t.y0)), min(rgb.width, int(t.x1) + 1), min(rgb.height, int(t.y1) + 1))
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                crops.append(np.ascontiguousarray(np.asarray(rgb.crop(box))[:, :, ::-1]))
        if len(crops) < min_lines:
            return False
        _imgs, results, _elapsed = rapid.text_cls(crops)
        confident = [str(label) for label, score in results if float(score) >= 0.9]
        if len(confident) < min_lines:
            return False
        return sum(1 for label in confident if label == "180") / len(confident) <= 0.2
    except Exception as exc:  # noqa: BLE001 - not established: upright() decides
        logger.debug("lazy orientation check unavailable: %s", type(exc).__name__)
        return False


__all__ = ["Orientation", "clearly_upright", "enabled", "lazy", "upright"]
