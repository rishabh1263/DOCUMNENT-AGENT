"""
A TILTED PHOTO -- a card photographed at an angle that is not a multiple of 90 degrees (2026-12-17).

orient.py turns a page by 90 / 180 / 270 only. A card held at 30-40 degrees was read (every field PASS) but its
signature strip -- the band below the printed values, looked at as an axis-aligned box -- fell beside the card:
REVIEW "signature missing" on a clearly signed card.

How: the text detector (RapidOCR text_det, detection only, on a 1280 px copy) gives every text line as a rotated box.
The tilt is the length-weighted median of the long lines' angles, folded into (-45, 45] -- a whole quarter turn is
left to orient.py. Below MIN_TILT nothing is done (a few degrees do no harm); a line set that does not agree on one
angle (a spread over MAX_SPREAD) is not trusted.

Used by workflow.process_document as a SECOND read only: a photo whose first read is not SUCCESS is straightened and
read again, and the new answer is kept only when it is SUCCESS. Off with DOCUMENT_DESKEW=false.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DETECT_SIDE = 1280
MIN_TILT = 6.0          # degrees: below this the read is not changed
MAX_SPREAD = 12.0       # degrees: the lines must agree on one angle
MIN_LINES = 4
STEP = 15          # degrees between the turns tried


def enabled() -> bool:
    return (os.getenv("DOCUMENT_DESKEW", "true") or "true").strip().lower() not in {"0", "false", "no", "off"}


def _fold(angle: float) -> float:
    """Any line angle -> (-45, 45]: a quarter turn is orient.py's job."""
    a = (angle + 45.0) % 90.0 - 45.0
    return 45.0 if a == -45.0 else a


def _lines(rapid, array: np.ndarray) -> list[tuple[float, float]]:
    """(angle folded into (-45, 45], length) of every box that looks like a line of text."""
    quads, _ = rapid.text_det(array)
    out = []
    for q in quads if quads is not None else []:
        q = np.asarray(q, dtype=float)
        if q.shape != (4, 2):
            continue
        e1, e2 = q[1] - q[0], q[2] - q[1]
        l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        long_edge, length, short = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
        if length < 24 or short <= 0 or length / short < 2.2:
            continue
        out.append((_fold(math.degrees(math.atan2(long_edge[1], long_edge[0]))), length))
    return out


def _level_score(lines: list[tuple[float, float]]) -> float:
    return sum(length for angle, length in lines if abs(angle) <= 8.0)


def estimate(image: Any, engine) -> float | None:
    """The rotation (degrees, PIL convention: image.rotate(r) levels the text), or None when unsure / already level.

    The detector reads tilted text badly (a card at 50 degrees gave 6 boxes), so the tilt is FOUND by trying turns
    of the photo every STEP degrees and keeping the one where the most text lies level, then refined from those
    level lines' own angle."""
    if not enabled() or image is None:
        return None
    rapid = getattr(engine, "_engine", None)
    if rapid is None or not hasattr(rapid, "text_det"):
        return None
    try:
        w, h = image.size
        scale = min(1.0, DETECT_SIDE / max(w, h))
        small = image.convert("RGB")
        if scale < 1.0:
            small = small.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        # ALREADY LEVEL -> ONE DETECTION, NOT SEVEN (2026-12-21, PAN latency: a level photo in REVIEW for its signature
        # paid ~2.8 s for turns that cannot change it). At 0 degrees: enough lines, most of the text length level and
        # their own tilt under MIN_TILT -> nothing to straighten. A tilted card fails this and gets the full search.
        flat = _lines(rapid, np.asarray(small))
        level0 = [(a, n) for a, n in flat if abs(a) <= 8.0]
        total = sum(n for _, n in flat)
        if (len(level0) >= MIN_LINES and total > 0 and sum(n for _, n in level0) >= 0.75 * total
                and abs(float(np.average([a for a, _ in level0], weights=[n for _, n in level0]))) < MIN_TILT):
            return None
        best_turn, best_score, best_lines = 0, -1.0, []
        for turn in range(-45, 46, STEP):
            if turn == 0:
                lines = flat                       # already detected above
            else:
                lines = _lines(rapid, np.asarray(small.rotate(turn, expand=True, fillcolor=(255, 255, 255))))
            score = _level_score(lines)
            if score > best_score * 1.15 or (turn == 0 and score >= best_score):
                best_turn, best_score, best_lines = turn, score, lines
        level = [(a, n) for a, n in best_lines if abs(a) <= 8.0]
        if len(level) < MIN_LINES:
            return None
        residual = float(np.average([a for a, _ in level], weights=[n for _, n in level]))
        rotation = best_turn + residual
        return rotation if abs(rotation) >= MIN_TILT else None
    except Exception:  # noqa: BLE001 - the photo as it is
        logger.debug("deskew estimate failed", exc_info=True)
        return None


def straighten(image: Any, rotation: float) -> Any:
    """The photo rotated so its text is level; the new corners are filled with the photo's own edge colour."""
    rgb = image.convert("RGB")
    arr = np.asarray(rgb)
    edge = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    fill = tuple(int(v) for v in np.median(edge, axis=0))
    from PIL import Image

    return rgb.rotate(rotation, resample=Image.BICUBIC, expand=True, fillcolor=fill)


__all__ = ["enabled", "estimate", "straighten"]
