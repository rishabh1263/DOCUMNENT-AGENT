"""Stage 1: words with positions. Digital pages carry real word boxes; an OCR line box is split into words by character
offset (positions are then estimated, and the token says so)."""
from __future__ import annotations

import re
import statistics
from dataclasses import dataclass


@dataclass
class Token:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    page: int
    conf: float = 1.0
    approx: bool = False


def page_tokens(page: dict) -> list:
    n = page.get("page_number") or 0
    words = page.get("_words") or page.get("words")
    if words:
        return [Token(str(w[4]), float(w[0]), float(w[1]), float(w[2]), float(w[3]), n) for w in words if str(w[4]).strip()]
    out: list = []
    if page.get("extraction_method") != "OCR":
        return out
    for b in page.get("text_blocks") or []:
        box, text = b.get("bounding_box"), b.get("text") or ""
        if not box or not text.strip():
            continue
        conf = float(b["confidence"]) if b.get("confidence") is not None else 1.0
        found = list(re.finditer(r"\S+", text))
        if len(found) == 1:
            out.append(Token(found[0].group(), *map(float, box[:4]), n, conf))
            continue
        w = (box[2] - box[0]) / max(len(text), 1)
        out += [Token(m.group(), box[0] + w * m.start(), box[1], box[0] + w * m.end(), box[3], n, conf, True) for m in found]
    return out


def height(tokens: list) -> float:
    hs = [t.y1 - t.y0 for t in tokens if t.y1 - t.y0 > 0]
    return statistics.median(hs) if hs else 10.0


def lines(tokens: list, band: float) -> list:
    out: list = []
    for t in sorted(tokens, key=lambda t: ((t.y0 + t.y1) / 2, t.x0)):
        cy = (t.y0 + t.y1) / 2
        if out and abs(cy - out[-1][0]) <= band:
            out[-1][1].append(t)
        else:
            out.append((cy, [t]))
    return [sorted(ts, key=lambda t: t.x0) for _, ts in out]
