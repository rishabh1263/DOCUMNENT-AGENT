"""
THE ACKNOWLEDGEMENT'S FIGURES BY WHERE THEY STAND ON A SCAN (2026-12-23).

A row prints a caption, its ROW NUMBER and an amount: "Taxes Paid | 7 | 0". As a line of text the two numbers look
alike: when OCR did not find the lone "0", the 7 was taken for the tax paid and the 6 above it for the tax payable, and
since the two differ by one rupee the return "added up" -- a real return was answered as verified with them.

On the page they cannot be confused: the row numbers stand in one narrow column and grow downwards, the amounts stand to
the right of it. An amount is read only from its own column, on its own row; a row whose amount was not found is "not
read", never its number. Measured on 10 real text PDFs read back as pictures: 50 of 50 figures right.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, NamedTuple

from app.agents.itr import figures as FG

#: rows read besides the tax figures (captions: itr_captions.<name>)
OTHER_ROWS = ("current_year_business_loss",)
_ZERO = r"[0oOdDQ。○〇]"
_MIN_ROW_NUMBERS = 4


class _Word(NamedTuple):
    text: str
    x0: float
    x1: float
    y: float
    height: float

    @property
    def x(self) -> float:
        return (self.x0 + self.x1) / 2


def _words(tokens: list[Any]) -> list[_Word]:
    """A token OCR joined ("Taxes Paid 7 0") is cut at its spaces, each part placed by its share of the letters."""
    out = []
    for t in tokens:
        text = str(t.text)
        letter = (t.x1 - t.x0) / max(1, len(text))
        out += [_Word(m.group(0), t.x0 + m.start() * letter, t.x0 + m.end() * letter, t.cy, t.y1 - t.y0)
                for m in re.finditer(r"\S+", text)]
    return out


def _row_number(text: str) -> int | None:
    m = re.fullmatch(r"\W?(\d{1,2})[A-Za-z]?\W?", text)
    return int(m.group(1)) if m and 0 < int(m.group(1)) <= 20 else None


def _row_numbers(words: list[_Word]) -> list[tuple[int, _Word]]:
    """The column of row numbers: where on the page the longest run of numbers grows downwards."""
    numbers = [(n, w) for w in words if (n := _row_number(w.text))]
    if not numbers:
        return []
    tolerance = 1.2 * _middle([w.height for _, w in numbers])
    best: list[tuple[int, _Word]] = []
    for _, at in numbers:
        column = sorted((q for q in numbers if abs(q[1].x - at.x) <= tolerance), key=lambda q: q[1].y)
        length, before = [1] * len(column), [-1] * len(column)
        for i, (n, w) in enumerate(column):
            for j in range(i):
                if column[j][0] < n and column[j][1].y < w.y and length[j] >= length[i]:
                    length[i], before[i] = length[j] + 1, j
        i = max(range(len(column)), key=length.__getitem__)
        if length[i] > len(best):
            best = []
            while i >= 0:
                best.append(column[i])
                i = before[i]
            best.reverse()
    return best if len(best) >= _MIN_ROW_NUMBERS else []


def beside(tokens: list[Any] | None, caption: str) -> str | None:
    """What is printed to the right of a caption that stands alone ("Name"), on its own row, whatever line the text put
    it on: the value cell of a photographed page can sit half a row above or below its caption."""
    at = next((t for t in tokens or [] if re.sub(r"\W", "", str(t.text)).lower() == caption.lower()), None)
    if at is None:
        return None
    right = [t for t in tokens if t.x0 > at.x1 and abs(t.cy - at.cy) <= 0.85 * at.height]
    if not right:
        return None
    level = min(right, key=lambda t: abs(t.cy - at.cy)).cy
    row = [t for t in right if abs(t.cy - level) <= 0.4 * at.height]
    return " ".join(str(t.text).strip() for t in sorted(row, key=lambda t: t.x0)) or None


def _middle(values: list[float]) -> float:
    return sorted(values)[len(values) // 2]


def _amount(cell: list[_Word], y: float) -> Decimal | None:
    """The one amount in a cell; None when it holds none, or two that stand equally near."""
    text = [(w, w.text.replace("（", "(").replace("）", ")").replace("，", ",")) for w in sorted(cell, key=lambda w: w.x0)]
    read = []
    for w, s in text:
        core = re.sub(r"\([^)]*\)|[()+\-*:|]", "", s)
        value = Decimal(0) if re.fullmatch(_ZERO, core) else FG.amount(core) if re.fullmatch(r"\d[\d.,]*", core) else None
        if value is not None:
            read.append((abs(w.y - y), value))
    if not read:
        return None
    read.sort(key=lambda q: q[0])
    if len(read) > 1 and read[1][1] != read[0][1] and read[1][0] - read[0][0] < 0.25 * cell[0].height:
        return None
    joined = "".join(s for _, s in text)
    return -read[0][1] if re.search(r"\(\s*-\s*\)|^-", joined) else read[0][1]


def by_place(tokens: list[Any] | None) -> dict[str, Decimal | None]:
    """figure -> its amount, or None when its row is there and no amount was read on it. {} = no column of row numbers
    was found (another layout): nothing is said about any figure."""
    words = _words(tokens or [])
    numbers = _row_numbers(words)
    if not numbers:
        return {}
    column, height = _middle([w.x for _, w in numbers]), _middle([w.height for _, w in numbers])
    steps = [(b.y - a.y) / (m - n) for (n, a), (m, b) in zip(numbers, numbers[1:])]
    near = min(0.5 * _middle(steps), height)

    lines: list[list[_Word]] = []
    for w in sorted((w for w in words if w.x < column - 0.6 * height), key=lambda w: w.y):
        if lines and abs(w.y - lines[-1][-1].y) <= 0.5 * height:
            lines[-1].append(w)
        else:
            lines.append([w])
    captions = [(sum(w.y for w in line) / len(line), FG._norm(" ".join(w.text for w in sorted(line, key=lambda w: w.x0))),
                 " ".join(w.text for w in line)) for line in lines]

    rules = FG._rules()
    rows: dict[str, float] = {}
    net_caption = ""
    for field in (*FG.FIGURES, *OTHER_ROWS):
        for matches in (FG._matches, FG._matches_folded, FG._matches_near):
            found = next((c for c in captions if matches(c[1], rules.get(field) or {}) >= 0), None)
            if found:
                rows[field] = found[0]
                net_caption = found[2] if field == "tax_payable_or_refundable" else net_caption
                break
    # "(+) Tax Payable /(-) Refundable (6-7)" names the three rows of the arithmetic by number, wherever their captions
    # were printed or read
    named = re.search(r"\(\s*(\d{1,2})\s*-\s*(\d{1,2})\s*\)", net_caption.replace("（", "(").replace("）", ")"))
    if named and int(named.group(2)) == int(named.group(1)) + 1:
        at = {n: w.y for n, w in reversed(numbers)}
        for field, n in (("total_tax_and_interest_payable", int(named.group(1))), ("taxes_paid", int(named.group(2))),
                         ("tax_payable_or_refundable", int(named.group(2)) + 1)):
            if n in at:
                rows[field] = at[n]
    amounts = [w for w in words if w.x0 > column + 0.8 * height]
    return {field: _amount([w for w in amounts if abs(w.y - y) <= near], y) for field, y in rows.items()}


__all__ = ["OTHER_ROWS", "beside", "by_place"]
