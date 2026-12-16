"""
Stage 3: transaction rows. A row is bounded by DATES: a line with a date in the date column opens a row; lines without one
continue it (wrapped narration, an amount printed a line lower, narration continuing on the next page). Repeated header
lines are skipped; a footer line ends the table on that page. One row per transaction, never one per text line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.agents.bank_statement.transactions import columns as C
from app.agents.bank_statement.transactions import dates as D
from app.agents.bank_statement.transactions import tokens as K

_FOOTER = re.compile(r"^\s*(?:page\s+\d+|statement\s+(?:generated|summary)|this\s+is\s+a\s+computer|registered\s+office|end\s+of\s+statement|"
                     r"\*+\s*end|closing\s+balance|total\b|opening\s+balance|legends?\b|abbreviations?\b|unless\s+the\s+constituent)", re.I)


@dataclass
class RawRow:
    page: int
    date: tuple                                    # dates.find(...) result for the opening line
    layout: C.Layout
    lines: list = field(default_factory=list)      # per printed line: {column index: [tokens]}
    pages: set = field(default_factory=set)

    @property
    def tokens(self) -> list:
        return [t for ln in self.lines for ts in ln.values() for t in ts]


def cells_of(row: RawRow) -> dict:
    """Raw cell text per field. A mapped field is always present (blank if empty): amounts.interpret relies on it."""
    out: dict = {f: "" for f in row.layout.fields if f}
    for i, f in enumerate(row.layout.fields):
        parts = [" ".join(t.text for t in sorted(ln[i], key=lambda t: t.x0)) for ln in row.lines if i in ln]
        text = " ".join(p for p in parts if p)
        if f:
            out[f] = f"{out[f]} {text}".strip()
        elif text:
            out["_unmapped"] = f"{out.get('_unmapped', '')} {text}".strip()
    return out


def read_page(page_no: int, token_lines: list, layout: C.Layout, vocab: dict, h: float, open_row, max_rows: int):
    """-> (finished rows, the row still open at the bottom of the page, rows opened on this page)."""
    done, pending, stop, opened = [], [], False, 0
    dcol, last_bottom = layout.col("transaction_date"), None
    for line in token_lines:
        cy = sum((t.y0 + t.y1) / 2 for t in line) / len(line)
        if layout.header_bottom is not None and cy <= layout.header_bottom:
            continue                                                  # above or on the header
        if stop or C.is_header(line, vocab, h):
            continue                                                  # a repeated header is never a transaction
        text = " ".join(t.text for t in line)
        if _FOOTER.match(text):
            if opened or open_row is not None:
                stop = True
            continue
        if len(text.split()) >= 12 and not re.search(r"\d[\d,]*\.\d{2}", text) and opened:
            stop = True                                               # a sentence-length line with no amount: legal / footer text
            continue
        placed: dict = {}
        for t in line:
            placed.setdefault(layout.column_of(t), []).append(t)
        cell = " ".join(t.text for t in placed[dcol]) if dcol is not None and dcol in placed else ""
        found = D.find(cell) if cell else None
        if found and re.search(r"[A-Za-z]{2,}", cell[:found[3]]):
            found = None                                              # "From : 01/12/2025", "To : ..." are title lines, not rows
        if found:
            if open_row is not None:
                for p in pending:                                     # lines before the first date belong to the carried row
                    open_row.lines.append(p)
                pending = []
                done.append(open_row)
            if len(done) >= max_rows:
                return done, None, opened
            open_row, opened = RawRow(page_no, found, layout, [placed], {page_no}), opened + 1
        elif open_row is not None:
            if last_bottom is not None and cy - last_bottom > 2.5 * h and (opened or layout.method == "HEADER"):
                stop = True                                           # a gap this wide: the table has ended
                continue
            if opened or layout.method == "HEADER":
                open_row.lines.append(placed)
                open_row.pages.add(page_no)
            else:
                narration_only = all(layout.fields[i] in ("description", "reference") for i in placed)
                if narration_only:
                    pending.append(placed)                            # headerless page top: kept only if a row starts below it
                continue                                              # (an account block or title there is not narration)
        last_bottom = max(t.y1 for t in line)
    return done, open_row, opened
