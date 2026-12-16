"""Stage 5: dates. Finds a date in a cell and returns ISO YYYY-MM-DD. Never guesses: an unreadable date keeps its text."""
from __future__ import annotations

import re
from datetime import date

from app.agents.bank_statement import parse as P

_PLAIN = re.compile(r"(?<![\w/])(\d{1,2}[-/.\s](?:\d{1,2}|[A-Za-z]{3})[-/.\s]\d{2,4}|\d{4}-\d{2}-\d{2})(?![\w/])")
_CONFUSED = re.compile(r"(?<![\w/])([0-9OolI|]{1,2}[-/.\s][0-9OolI|]{1,2}[-/.\s][0-9OolI|]{2,4})(?![\w/])")
_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"})


def _iso(text: str) -> str | None:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            d = date.fromisoformat(text)
        except ValueError:
            return None
        return d.isoformat() if 1990 <= d.year <= date.today().year + 1 else None
    d = P.parse_date(text)
    return d.isoformat() if d else None


def find(text: str):
    """(iso or None, status OK|REPAIRED|INVALID, matched text, start) for the first date-like text, else None.
    INVALID means date-shaped but not a real date (31-02-2026): the caller keeps the text and flags the row."""
    m = _PLAIN.search(text or "")
    if m:
        iso = _iso(m.group(1))
        if iso:
            return iso, "OK", m.group(1), m.start()
        return None, "INVALID", m.group(1), m.start()
    m = _CONFUSED.search(text or "")
    if m and re.search(r"\d", m.group(1)):
        fixed = _iso(m.group(1).translate(_FIX))
        if fixed:
            return fixed, "REPAIRED", m.group(1), m.start()
    return None
