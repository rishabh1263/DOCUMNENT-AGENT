"""
What the reader sees in a document, and why it was given the type it got.

The API response carries no OCR text, so this re-reads the file locally with the SAME code the API uses (text layer
per page, OCR only for pages the page router sends to OCR) and scores the class captions the same way the
classifier does. Needs the repo importable: the tester lives inside it.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MAX_OCR_PAGES = 30       # shortcut: a longer scan is cut here (OCR is ~2-5 s a page); raise when you need all pages


@dataclass
class Page:
    number: int
    source: str          # "text layer" | "OCR" | "OCR (image)" | "not read"
    text: str
    note: str = ""


@dataclass
class Inspection:
    pages: list[Page] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)     # one per class, best first
    winner: str = "UNKNOWN"
    score: float = 0.0
    threshold: float = 0.30
    error: str = ""


def _ocr_lines(image) -> str:
    from app.agents.bank_statement.extract import _tokens_to_lines
    from app.agents.document_agent import preprocess as PP
    from app.agents.document_agent.ocr import get_engine

    tokens, _ = get_engine().read_array(PP.to_array(image.convert("RGB")))
    return _tokens_to_lines(tokens)


def read_pages(path: str) -> list[Page]:
    p = Path(path)
    if p.suffix.lower() != ".pdf":
        from PIL import Image

        try:
            with Image.open(p) as im:
                return [Page(1, "OCR (image)", _ocr_lines(im))]
        except Exception as exc:  # noqa: BLE001
            return [Page(1, "not read", "", f"{type(exc).__name__}: {exc}")]

    from app.agents.bank_statement import page_routing as R
    from app.agents.bank_statement.extract import _ScannedPages, _page_texts, _tokens_to_lines

    routed = R.inspect_pages(path)
    texts, _ = _page_texts(path)
    pages: list[Page] = []
    ocr_numbers = [r.number for r in routed if r.route == R.OCR][:MAX_OCR_PAGES]
    scanned = _ScannedPages(path, set(ocr_numbers)) if ocr_numbers else None
    for info in routed:
        n = info.number
        note = f"route: {info.route} ({info.reason})"
        if info.route != R.OCR:
            pages.append(Page(n, "text layer", texts[n - 1] if n <= len(texts) else "", note))
        elif n in ocr_numbers:
            try:
                tokens, _ = scanned.tokens(n)
                pages.append(Page(n, "OCR", _tokens_to_lines(tokens), note))
            except Exception as exc:  # noqa: BLE001 - shown, so a failed read is visible
                pages.append(Page(n, "not read", "", f"{note}; OCR failed: {type(exc).__name__}: {exc}"))
        else:
            pages.append(Page(n, "not read", "", f"{note}; beyond the first {MAX_OCR_PAGES} OCR pages"))
    return pages


def explain_detection(text: str) -> tuple[list[dict], str, float, float]:
    """Every class's matched captions and score, scored exactly as verification.basic.classify does."""
    from app.agents.verification import basic as B
    from app.core.text_match import FUZZY_WINDOW, build_index, caption_matches

    compact = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
    fuzzy = compact[:FUZZY_WINDOW]
    index = build_index(fuzzy)
    extra = B._config_markers()
    rows = []
    for cls, markers in B._MARKERS.items():
        hits = []
        for marker, weight in markers + extra.get(cls, ()):
            if caption_matches(marker, compact, fuzzy_text=fuzzy, index=index):
                hits.append({"caption": marker, "weight": weight,
                             "match": "exact" if marker in compact else "fuzzy (OCR-tolerant)"})
        rows.append({"class": cls.value, "score": round(min(1.0, sum(h["weight"] for h in hits)), 2), "hits": hits})
    rows.sort(key=lambda r: -r["score"])
    best = rows[0]
    winner = best["class"] if best["score"] >= B.MIN_CLASS_SCORE else "UNKNOWN"
    return rows, winner, best["score"], B.MIN_CLASS_SCORE


def inspect(path: str) -> Inspection:
    out = Inspection()
    try:
        out.pages = read_pages(path)
        # the classifier sees the first two pages (workflow.py: reader.pages[:2])
        head = "\n".join(pg.text for pg in out.pages[:2])
        out.scores, out.winner, out.score, out.threshold = explain_detection(head)
    except Exception as exc:  # noqa: BLE001
        out.error = f"{type(exc).__name__}: {exc}"
    return out


if __name__ == "__main__":      # python inspect_doc.py FILE -> JSON on stdout (the UI runs this in the API's Python)
    import dataclasses
    import json

    print(json.dumps(dataclasses.asdict(inspect(sys.argv[1]))))
