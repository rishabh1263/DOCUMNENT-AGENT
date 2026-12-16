"""
Stage 4: amounts. Turns the raw text of a row's amount cells into debit / credit / balance, for every representation:
separate debit and credit columns; one amount column with a DR/CR column; DR/CR suffix or prefix; +/- signs; (500.00).

THE RULE: a direction is only taken from something printed (the column, a DR/CR marker, a sign). An amount with no such
evidence is kept in `unresolved_amount` and the row is flagged; the running balance is never used to pick a side.
One table-level exception, stated in the output: if the table's amount column prints explicit signs elsewhere, an unsigned
value in that column is a positive amount (credit), at lower confidence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_NUM = r"\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?"
_SIDE = r"(?:DR|CR|DEBIT|CREDIT)"
_AMT = re.compile(rf"^\s*(?:(?P<pre>{_SIDE})\.?\s*)?(?P<s1>[+-])?\s*(?:₹|RS\.?|INR)?\s*(?P<s2>[+-])?\s*(?P<par>\()?(?P<num>{_NUM})\)?\s*(?P<suf>{_SIDE})?\.?\s*$", re.I)
_FIX = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5"})


@dataclass
class Amt:
    value: Decimal | None
    side: str | None = None        # DR / CR as printed on the amount itself
    sign: str | None = None        # + / - as printed (parentheses count as -)
    repaired: bool = False
    ok: bool = True
    raw: str = ""


def _grouping_ok(num: str) -> bool:
    ip = num.split(".")[0]
    if "," not in ip:
        return True
    parts = ip.split(",")
    if len(parts[-1]) != 3 or len(parts[0]) > 3:
        return False
    mid = {len(p) for p in parts[1:-1]}
    return mid <= {2} or mid <= {3} if mid else True


def _side(word: str | None) -> str | None:
    return None if not word else ("DR" if word.upper().startswith(("DR", "DEBIT")) else "CR")


def _try(text: str):
    m = _AMT.match(text)
    if not m or not _grouping_ok(m.group("num")):
        return None
    sign = m.group("s1") or m.group("s2") or ("-" if m.group("par") else None)
    side, suf = _side(m.group("pre")), _side(m.group("suf"))
    if side and suf and side != suf:
        return None
    try:
        return Amt(Decimal(m.group("num").replace(",", "")), side or suf, sign, raw=text)
    except InvalidOperation:
        return None


def parse(text: str | None) -> Amt | None:
    """None for a blank cell; Amt(ok=False) for text that is not a readable amount (kept, never guessed)."""
    t = (text or "").strip()
    if not t or t in {"-", "--", "NIL", "nil"}:
        return None
    got = _try(t)
    if got:
        return got
    core = re.search(r"[0-9OolIS][0-9OolIS,.]*", t)
    if core and sum(c.isdigit() or c in ",." for c in core.group()) >= 0.6 * len(core.group()) and re.search(r"\d", core.group()):
        got = _try(t[:core.start()] + core.group().translate(_FIX) + t[core.end():])
        if got:
            got.repaired, got.raw = True, t
            return got
    return Amt(None, ok=False, raw=t)


def indicator(text: str | None) -> str | None:
    """DR / CR from a type column; None when blank or not recognisable."""
    t = re.sub(r"[^A-Za-z]", "", text or "").upper()
    return {"DR": "DR", "D": "DR", "DEBIT": "DR", "WITHDRAWAL": "DR", "CR": "CR", "C": "CR", "CREDIT": "CR", "DEPOSIT": "CR"}.get(t)


def signed_table(rows_cells: list) -> bool:
    """True when the table's single amount column prints explicit signs somewhere (so unsigned means positive)."""
    return any((a := parse(c.get("amount"))) is not None and a.ok and a.sign for c in rows_cells)


def interpret(cells: dict, signed: bool) -> dict:
    """One row's cells -> {debit, credit, balance, balance_type, unresolved, confidence parts, warnings, review}."""
    warns: list = []
    review = repaired = False
    d, c, a, b = (parse(cells.get(k)) for k in ("debit_amount", "credit_amount", "amount", "balance"))
    ind_text = cells.get("debit_credit_indicator")
    ind = indicator(ind_text)
    out = {"debit": None, "credit": None, "unresolved": None, "balance": None, "balance_type": "UNKNOWN",
           "amount_conf": 0.0, "direction_conf": 0.0, "balance_conf": None}
    cols = [x for x in (d, c, a) if x is not None]
    for x in cols + ([b] if b else []):
        if x.repaired:
            repaired, review = True, True
            warns.append(f"Amount read as '{x.raw}' was corrected for OCR look-alike characters; verify it.")
    bad = [x for x in cols if not x.ok]
    if bad:
        review = True
        out["unresolved"] = None
        warns.append(f"Amount text '{bad[0].raw}' could not be read as a number; kept in source_text.")
    ok_cols = [x for x in cols if x.ok]
    amount_conf = 0.7 if repaired else 0.98

    if (d is not None and d.ok) or (c is not None and c.ok):                 # separate debit / credit columns
        dv, cv = (d.value if d and d.ok else None), (c.value if c and c.ok else None)
        mapped_d, mapped_c = "debit_amount" in cells, "credit_amount" in cells
        if d and d.ok and d.side == "CR" or c and c.ok and c.side == "DR":
            review = True
            out["unresolved"] = dv if dv is not None else cv
            warns.append("A DR/CR marker contradicts the column the amount is printed in; direction not decided.")
        else:
            out["debit"] = dv if dv is not None else (Decimal("0.00") if mapped_d and mapped_c else None)
            out["credit"] = cv if cv is not None else (Decimal("0.00") if mapped_d and mapped_c else None)
            out["direction_conf"] = 0.98
            if dv is not None and cv is not None and dv and cv:
                review = True
                out["direction_conf"] = 0.4
                warns.append("Both a debit and a credit amount are present on this row.")
        out["amount_conf"] = amount_conf
    elif a is not None and a.ok:                                             # one amount column
        side, how = None, 0.0
        if a.side and ind and a.side != ind:
            review = True
            warns.append("The amount's DR/CR marker and the type column disagree; direction not decided.")
        elif a.side or ind:
            side, how = a.side or ind, 0.97 if a.side else 0.95
        elif a.sign:
            side, how = ("DR" if a.sign == "-" else "CR"), 0.95
        elif signed:
            side, how = "CR", 0.85
            warns.append("Unsigned amount in a signed amount column: treated as positive (credit).")
        out["amount_conf"] = amount_conf
        if side:
            out["debit"], out["credit"] = (a.value, Decimal("0.00")) if side == "DR" else (Decimal("0.00"), a.value)
            out["direction_conf"] = how
        else:
            review = True
            out["unresolved"] = a.value
            if not warns or "disagree" not in warns[-1]:
                warns.append("Debit/credit direction could not be identified from the row; the amount is kept in unresolved_amount.")
    elif cells.get("ambiguous_amount"):
        x = parse(cells["ambiguous_amount"])
        review = True
        if x and x.ok:
            out["unresolved"], out["amount_conf"] = x.value, amount_conf
        warns.append("The amount columns could not be identified (no header and no consistent evidence); the amount is kept unclassified.")
    elif not ok_cols:
        review = True
        warns.append("No amount was found on this row.")

    if b is not None:
        if b.ok:
            out["balance"] = b.value * (-1 if b.sign == "-" else 1)
            out["balance_type"] = b.side or "UNKNOWN"
            out["balance_conf"] = 0.7 if b.repaired else 0.98
        else:
            review = True
            warns.append(f"Balance text '{b.raw}' could not be read as a number.")
            out["balance_conf"] = 0.0
    out.update(warnings=warns, review=review)
    return out
