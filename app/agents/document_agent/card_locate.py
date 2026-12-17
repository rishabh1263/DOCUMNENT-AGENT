"""
FIND THE CARD BEFORE THE PHOTO IS SHRUNK (2026-12-16, owner: "pan small size, bg bada -- auto crop karna pade").

A 3000 x 4000 phone photo with a PAN filling a fifth of its width was shrunk WHOLE to the OCR size (~1280 px): the card
became ~250 px wide and its print unreadable (measured: a card at 22 % of the width VERIFIED 5 / 27, at 14 % 2 / 27).

Here, before any reading: RapidOCR's TEXT DETECTOR alone (no recognition, ~0.3-0.8 s) runs on a 2000 px copy, the text
lines are grouped into blocks (lines closer than a few line-heights belong together), and the block of the card is cut
out of the FULL-RESOLUTION photo with a margin. The normal pipeline then reads that cut-out at full detail.

Nothing is cut when it is not clear:
  - too few text lines, or the text already fills most of the photo (the card IS the photo),
  - TWO OR MORE sizeable text blocks (a PAN beside an Aadhaar, two cards): the whole photo is read, so the
    one-document-per-slot check still sees both,
  - any error.
Switch: DOCUMENT_CARD_LOCATE (default true).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DETECT_SIDE = 2000          # the copy the text detector looks at
MIN_LINES = 5               # a card prints at least this many text lines
MAX_SHARE = 0.45            # the block must cover less than this share of the photo -- above it the card is the photo
SECOND_BLOCK_RATIO = 0.4    # a second block with at least this share of the first's lines = two documents: no cut
MARGIN = 0.18               # margin around the block, as a share of its size (the card's edges / photo / QR)


def enabled() -> bool:
    return (os.getenv("DOCUMENT_CARD_LOCATE", "true") or "true").strip().lower() not in {"0", "false", "no", "off"}


def _boxes(engine, array: np.ndarray) -> list[tuple[float, float, float, float]]:
    rapid = getattr(engine, "_engine", None)
    if rapid is None or not hasattr(rapid, "text_det"):
        return []
    quads, _elapsed = rapid.text_det(array)
    out = []
    for q in quads if quads is not None else []:
        q = np.asarray(q, dtype=float)
        x0, y0 = q[:, 0].min(), q[:, 1].min()
        x1, y1 = q[:, 0].max(), q[:, 1].max()
        if (x1 - x0) >= 4 and (y1 - y0) >= 4:
            out.append((x0, y0, x1, y1))
    return out


def _blocks(boxes: list[tuple[float, float, float, float]]) -> list[list[int]]:
    """Text lines joined into blocks: two lines belong together when the gap between them is under ~3 line heights."""
    if not boxes:
        return []
    heights = sorted(min(b[2] - b[0], b[3] - b[1]) for b in boxes)
    gap = 3.0 * max(heights[len(heights) // 2], 4.0)
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            b = boxes[j]
            dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
            if dx <= gap and dy <= gap:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=len, reverse=True)


def locate(image: Any, engine) -> tuple[int, int, int, int] | None:
    """The card's box (x0, y0, x1, y1) in `image`'s own pixels, or None (read the whole photo)."""
    if not enabled() or image is None:
        return None
    try:
        w, h = image.size
        scale = min(1.0, DETECT_SIDE / max(w, h))
        small = image if scale >= 1.0 else image.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        boxes = _boxes(engine, np.asarray(small.convert("RGB")))
        if len(boxes) < MIN_LINES:
            return None
        blocks = _blocks(boxes)
        main = blocks[0]
        if len(main) < MIN_LINES:
            return None
        if len(blocks) > 1 and len(blocks[1]) >= max(MIN_LINES, SECOND_BLOCK_RATIO * len(main)):
            return None                                   # two documents (or a page of text): read it all
        x0 = min(boxes[i][0] for i in main); y0 = min(boxes[i][1] for i in main)
        x1 = max(boxes[i][2] for i in main); y1 = max(boxes[i][3] for i in main)
        sw, sh = small.size
        if (x1 - x0) * (y1 - y0) >= MAX_SHARE * sw * sh:
            return None                                   # the card already fills the photo
        mx, my = (x1 - x0) * MARGIN + 8, (y1 - y0) * MARGIN + 8
        box = (max(0.0, x0 - mx), max(0.0, y0 - my), min(float(sw), x1 + mx), min(float(sh), y1 + my))
        full = tuple(int(round(v / scale)) for v in box)
        logger.info("card located before reading: %s of %sx%s (%d lines, %d blocks)", full, w, h, len(main), len(blocks))
        return full  # type: ignore[return-value]
    except Exception:  # noqa: BLE001 - the whole photo, as before
        logger.debug("card locate failed", exc_info=True)
        return None


__all__ = ["enabled", "locate"]
