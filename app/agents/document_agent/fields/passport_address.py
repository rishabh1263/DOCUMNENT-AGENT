"""
THE PASSPORT'S ADDRESS PAGE (2026-12-02): father / legal guardian, mother, spouse, address, old passport, file number.

A real address-page photo was classified PASSPORT, only its number was read, and it was rejected -- the address, the
reason a passport is usually in a loan file, never came out. This page has no MRZ; it is read by its LAYOUT:

    a caption (app/config/passport_address_page.yaml)  -> the name-shaped line right under it (a blank field, as a
                                                        missing spouse, takes nothing: the value must start within
                                                        `value_within_heights` caption heights)
    the address                                         -> every line between the last name block and the old-passport
                                                        / file-number caption, in reading order (its own "Address"
                                                        caption is small and often not read at all)
    PIN, file number, passport number                   -> their SHAPES (6 digits in the address; 2 letters + 11-14
                                                        digits; 1 letter + 7 digits)

Returns {field: (value, evidence token)} like the other extractors, plus page = "ADDRESS".
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.agents.document_agent.schemas import OCRToken

NAME_FIELDS = ("father_name", "mother_name", "spouse_name")


@lru_cache(maxsize=1)
def cfg() -> dict[str, Any]:
    import yaml

    path = Path(__file__).resolve().parents[3] / "config" / "passport_address_page.yaml"
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}


def _key(text: str) -> str:
    return re.sub(r"[^A-Z]", "", (text or "").upper())


def _level(k: str, names: list[str]) -> int | None:
    """how closely the token's letters hold one of the captions: 0 exact / prefix, 1-2 edits (a dropped or misread
    letter: "NAEFSPOUSE"), None = not this caption"""
    from app.core.text_match import approx_contains

    n_min = int(cfg().get("min_prefix", 10))
    if any(n in k or (len(n) >= n_min and n[:n_min] in k) for n in names):
        return 0
    for errors in (1, 2):
        if any(len(n) >= 10 and approx_contains(n, k, errors) for n in names):
            return errors
    return None


@lru_cache(maxsize=4096)
def _caption_field_of(text: str) -> str | None:
    """the ONE caption a token holds -- the closest; two captions equally close (MOTHER / FATHER differ by two
    letters) -> none"""
    k = _key(text)
    best: list[tuple[int, str]] = []
    for field, names in (cfg().get("captions") or {}).items():
        lv = _level(k, [str(x).upper() for x in names])
        if lv is not None:
            best.append((lv, field))
    if not best:
        return None
    best.sort()
    if len(best) > 1 and best[0][0] == best[1][0] and best[0][0] > 0:
        return None
    return best[0][1]


def captions(tokens: list[OCRToken]) -> dict[str, OCRToken]:
    """field -> its caption token (the topmost one)"""
    out: dict[str, OCRToken] = {}
    for t in sorted(tokens, key=lambda t: (t.y0, t.x0)):
        f = _caption_field_of(t.text or "")
        if f and f not in out:
            out[f] = t
    return out


def _any_caption(token: OCRToken) -> bool:
    return _caption_field_of(token.text or "") is not None


def is_address_page(tokens: list[OCRToken]) -> bool:
    if any("<<" in (t.text or "") for t in tokens):
        return False                                   # an MRZ: the data page
    return len(captions(tokens)) >= int(cfg().get("min_captions", 2))


def _chrome(token: OCRToken) -> bool:
    from app.agents.document_agent.fields.common import is_gallery_timestamp

    return is_gallery_timestamp(token.text)


def _name_under(tokens: list[OCRToken], cap: OCRToken, used: set[int]) -> OCRToken | None:
    from app.agents.document_agent.fields.common import looks_like_name

    reach = float(cfg().get("value_within_heights", 3.0)) * max(cap.height, 1.0)
    below = [t for t in tokens if id(t) not in used and t is not cap and t.y0 >= cap.y0 + 0.5 * cap.height
             and t.y0 - cap.y0 <= reach and not _any_caption(t) and not _chrome(t)]
    names = [t for t in below if looks_like_name(t)]
    return min(names, key=lambda t: (t.y0, t.x0)) if names else None


def _lines(tokens: list[OCRToken]) -> list[list[OCRToken]]:
    rows: list[list[OCRToken]] = []
    for t in sorted(tokens, key=lambda t: (t.cy, t.x0)):
        if rows and abs(rows[-1][-1].cy - t.cy) <= 0.5 * max(t.height, rows[-1][-1].height):
            rows[-1].append(t)
        else:
            rows.append([t])
    return [sorted(r, key=lambda t: t.x0) for r in rows]


def _clean_address(text: str) -> str:
    # the OCR runs a house number into the next word ("132/62KANTIPURAM"): a digit followed by a word of 3+ letters
    # is two words (a one-letter suffix -- "12A", "4B" -- stays as printed)
    text = re.sub(r"(\d)([A-Za-z]{3,})", r"\1 \2", text)
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,")
    return re.sub(r"(,\s*){2,}", ", ", text)


def extract_address_page(tokens: list[OCRToken]) -> dict[str, tuple]:
    from app.agents.document_agent.fields.common import compact
    from app.agents.document_agent.fields.passport import _PRINTED_NUMBER
    from app.agents.document_agent.normalize import normalize_name

    c = cfg()
    caps = captions(tokens)
    first = min(caps.values(), key=lambda t: (t.y0, t.x0)) if caps else None
    out: dict[str, tuple] = {"page": ("ADDRESS", first)}         # evidence: the page's first caption
    used: set[int] = set()

    # the names: the line right under each caption
    for field in NAME_FIELDS:
        cap = caps.get(field)
        if cap is None:
            continue
        tok = _name_under(tokens, cap, used)
        if tok is not None:
            name = normalize_name(tok.text)
            if name:
                out[field] = (name, tok)
                used.add(id(tok))

    # (NO layout fallback for an unread caption: tried 2026-12-02, a garbled caption "NAEFSPUSEY" on a page with no
    # spouse became the spouse's name -- a missing field is reviewed, a wrong one is not)

    # the numbers by their shapes
    file_re = re.compile(str(c.get("file_number_pattern") or r"[A-Z]{2}[0-9]{11,14}"))
    old_cap = caps.get("old_passport")
    for t in sorted(tokens, key=lambda t: (t.y0, t.x0)):
        k = compact(t.text)
        # never the OLD passport's number (review 2026-12-02): nothing at or below its caption is this passport's
        below_old = old_cap is not None and t.cy >= old_cap.y0
        if "passport_number" not in out and not _chrome(t) and not below_old:
            m = _PRINTED_NUMBER.search(k)
            if m and len(k) <= 10:
                out["passport_number"] = (m.group(1), t)
                used.add(id(t))
                continue
        if "file_number" not in out:
            m = file_re.fullmatch(k) or file_re.search(k)
            if m and not _chrome(t):
                out["file_number"] = (m.group(0), t)
                used.add(id(t))

    # the address: the lines after the last name block, before the old-passport / file-number caption or value
    # (centres, not edges: on a tilted photo the first address line overlaps its caption's box)
    names_bottom = [out[f][1].cy for f in NAME_FIELDS if f in out] + \
        [caps[f].cy for f in NAME_FIELDS if f in caps]
    top = caps["address"].cy if "address" in caps else (max(names_bottom) if names_bottom else None)
    ends = [caps[f].cy for f in ("old_passport", "file_number") if f in caps]
    if "file_number" in out:
        ends.append(out["file_number"][1].cy)
    bottom = min(ends) if ends else None
    if top is not None:
        body = [t for t in tokens if id(t) not in used and t.cy > top and (bottom is None or t.cy < bottom)
                and not _any_caption(t) and not _chrome(t) and compact(t.text)]
        lines = [" ".join(x.text.strip() for x in row) for row in _lines(body)]
        address = _clean_address(", ".join(lines))
        if address:
            out["address"] = (address, body[0] if body else None)
            pin = None
            m = re.search(r"PIN\W*(" + str(c.get("pin_pattern") or r"[1-9][0-9]{5}") + ")", address, flags=re.I)
            m = m or re.search(str(c.get("pin_pattern") or r"(?<![0-9])[1-9][0-9]{5}(?![0-9])"), address)
            if m:
                pin = m.group(1) if m.lastindex else m.group(0)
            if pin:
                out["pin_code"] = (pin, body[-1] if body else None)

    # an old passport number: a passport-number shape under its own caption, other than this passport's
    cap = caps.get("old_passport")
    if cap is not None:
        reach = float(c.get("value_within_heights", 3.0)) * max(cap.height, 1.0)
        for t in sorted(tokens, key=lambda t: (t.y0, t.x0)):
            if t.y0 >= cap.y0 + 0.5 * cap.height and t.y0 - cap.y0 <= reach and id(t) not in used:
                # the number shares its line with the date and place of issue: a WORD of that shape
                # (the OCR glues it to the date: "G888971212/03/2012PUNE" -> G8889712 followed by 12/03/2012)
                m = re.search(r"(?<![A-Z0-9])([A-Z][0-9]{7})(?=$|[^0-9]|[0-9]{1,2}[/.-][0-9]{1,2}[/.-][0-9]{2,4})",
                              (t.text or "").upper())
                if m and m.group(1) != (out.get("passport_number") or (None,))[0]:
                    out["old_passport_number"] = (m.group(1), t)
                    break
    return out


__all__ = ["captions", "extract_address_page", "is_address_page"]
