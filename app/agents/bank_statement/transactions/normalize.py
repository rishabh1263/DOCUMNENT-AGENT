"""Stage 6-7: a raw row -> the standard transaction schema, with per-field confidence. Nothing is invented: unavailable
values are null, unreadable text stays in `source_text`, and every row keeps its raw cells and position."""
from __future__ import annotations

import re
from decimal import Decimal

from app.agents.bank_statement.transactions import amounts as A
from app.agents.bank_statement.transactions import dates as D
from app.agents.bank_statement.transactions import rows as R

_NOT_A_TXN = re.compile(r"^\s*(?:opening|closing|brought\s+forward|carried\s+forward|b\s*/\s*f\b|c\s*/\s*f\b|total\b|balance\s+(?:b/?f|c/?f|brought|carried))", re.I)
_LAYOUT_CONF = {"HEADER": 0.97, "CARRIED": 0.95, "INFERRED": 0.75}


def _num(v: Decimal | None):
    return None if v is None else float(round(v, 2))


def _ocr_factor(tokens: list, ccfg) -> float:
    c = sum(t.conf for t in tokens) / len(tokens) if tokens else 1.0
    if c >= ccfg.ocr_full:
        return 1.0
    if c < ccfg.ocr_min:
        return 0.6
    return 0.6 + 0.4 * (c - ccfg.ocr_min) / (ccfg.ocr_full - ccfg.ocr_min)


_NUMERIC = ("debit_amount", "credit_amount", "amount", "balance", "debit_credit_indicator", "ambiguous_amount")
_AMOUNTISH = re.compile(r"^(?:[+-]?(?:₹|RS\.?|INR)?[\d,.()]*\d[\d,.()]*|DR\.?|CR\.?|DEBIT|CREDIT|D|C|[+-]|\(|\)|[0-9OolIS,.]*\d[0-9OolIS,.]*)$", re.I)


def _strip_stray_words(cells: dict) -> list:
    """Words that landed in an amount column (a footer line, a stamp) are not part of the amount: they are left out of
    the amount and reported; the full cell text stays in raw_row / source_text."""
    notes = []
    for k in _NUMERIC:
        if cells.get(k):
            parts = cells[k].split()
            keep = [w for w in parts if _AMOUNTISH.match(w)]
            if keep and len(keep) < len(parts):
                notes.append(f"Ignored non-amount text in the {k.replace('_', ' ')} column: '{' '.join(w for w in parts if w not in keep)[:60]}'.")
                cells[k] = " ".join(keep)
    return notes


def build(row: R.RawRow, signed: bool, cfg, ccfg, seq: int, ocr: bool):
    """-> ("transaction", dict) or ("skipped", dict) for opening/closing/total lines that are not transactions."""
    cells = R.cells_of(row)
    toks = row.tokens
    source = " ".join(" ".join(t.text for ts in (ln[i] for i in sorted(ln)) for t in sorted(ts, key=lambda t: t.x0)) for ln in row.lines)
    iso, dstatus, dtext, _ = row.date
    warns: list = []
    review = False
    if dstatus == "INVALID":
        review = True
        warns.append(f"Date text '{dtext}' is not a valid date; the original text is kept in source_text.")
    elif dstatus == "REPAIRED":
        review = True
        warns.append(f"Date read as '{dtext}' was corrected for OCR look-alike characters; verify it.")
    vd = None
    if cells.get("value_date"):
        found = D.find(cells["value_date"])
        vd = found[0] if found else None
        if found is None or found[1] != "OK":
            warns.append(f"Value date '{cells['value_date']}' could not be read reliably." if vd is None else "Value date was OCR-corrected.")
    raw_cells = dict(cells)
    stray = _strip_stray_words(cells)
    amt = A.interpret({k: v for k, v in cells.items() if k in ("debit_amount", "credit_amount", "amount", "balance",
                                                              "debit_credit_indicator", "ambiguous_amount")}, signed)
    desc = " ".join((cells.get("description") or cells.get("_unmapped") or "").split()) or None
    moved = [x for x in (amt["debit"], amt["credit"], amt["unresolved"]) if x]
    if not moved and desc and _NOT_A_TXN.match(desc):
        return "skipped", {"page_number": row.page, "description": desc, "source_text": source, "reason": "opening/closing/total line, not a transaction"}
    warns += stray + amt["warnings"]
    review = review or amt["review"]
    if desc is None:
        warns.append("Description is empty.")
    balance_mapped = "balance" in cells
    if balance_mapped and amt["balance"] is None and not any("Balance text" in w for w in warns):
        warns.append("Balance is blank on this row.")
    layout_note = row.layout.notes
    if layout_note:
        review = True
        warns += [n for n in layout_note if n not in warns]
    if row.layout.method == "INFERRED":
        warns.append("Columns were inferred from row positions (no header captions on this statement); verify the amounts.")
    if len(row.pages) > 1:
        warns.append(f"The row continues on page {max(row.pages)}.")
    date_conf = {"OK": 0.98, "REPAIRED": 0.7}.get(dstatus, 0.0)
    direction = amt["direction_conf"] if amt["unresolved"] is None else 0.3
    structure = _LAYOUT_CONF.get(row.layout.method, 0.75) * (0.95 if any(t.approx for t in toks) else 1.0)
    ocr_f = _ocr_factor(toks, ccfg) if ocr else 1.0
    core = min(date_conf, amt["amount_conf"], direction)
    balance_f = 1.0 if (not balance_mapped or amt["balance"] is not None) else 0.9
    conf = round(core * structure * ocr_f * balance_f, 2)
    if conf < cfg.min_confidence:
        review = True
    if review:
        status = "NEEDS_REVIEW"
    elif desc is None or (balance_mapped and amt["balance"] is None):
        status = "INCOMPLETE"
    else:
        status = "VALID"
    xs = [t for t in toks]
    return "transaction", {
        "sequence": seq, "transaction_date": iso, "value_date": vd, "description": desc, "reference": cells.get("reference") or None,
        "debit_amount": _num(amt["debit"]), "credit_amount": _num(amt["credit"]), "unresolved_amount": _num(amt["unresolved"]),
        "balance": _num(amt["balance"]), "balance_type": amt["balance_type"], "currency": cfg.currency,
        "page_number": row.page, "bounding_box": [round(min(t.x0 for t in xs), 1), round(min(t.y0 for t in xs), 1),
                                                   round(max(t.x1 for t in xs), 1), round(max(t.y1 for t in xs), 1)],
        "source_text": source, "raw_row": {k: v for k, v in raw_cells.items() if v},
        "extraction_method": f"{'OCR' if ocr else 'DIGITAL'}_TABLE_{row.layout.method}",
        "confidence": conf,
        "field_confidence": {"date": date_conf, "amount": round(amt["amount_conf"], 2), "direction": round(direction, 2),
                             "balance": amt["balance_conf"], "row_structure": round(structure, 2), "ocr": round(ocr_f, 2)},
        "validation_status": status, "warnings": warns}
