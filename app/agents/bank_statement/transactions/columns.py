"""
Stage 2: where the transaction table is and what each column means.
  1. HEADER   captions on the page (any wording in the configurable vocabulary; OCR spelling tolerated)
  2. CARRIED  no header on this page (continuation page): the previous page's columns
  3. INFERRED no header anywhere: columns found from the positions of dates, amounts and DR/CR markers on several rows
If none of these is reliable the page has no table and nothing is made up.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import SequenceMatcher

from app.agents.bank_statement.transactions import amounts as A
from app.agents.bank_statement.transactions import dates as D
from app.agents.bank_statement.transactions import tokens as K

# caption (letters only, lower case) per logical column. Extend with BANK_TXN_COLUMN_ALIASES_EXTRA=field=a|b,...
VOCAB = {
    "transaction_date": ("date", "txndate", "transactiondate", "trandate", "postdate", "postingdate", "bookingdate", "dateoftransaction", "transdate"),
    "value_date": ("valuedate", "valuedt", "valdate", "valdt"),
    "description": ("description", "particulars", "narration", "remarks", "transactionremarks", "details", "transactiondetails", "transactiondescription"),
    "reference": ("chqno", "chequeno", "refno", "reference", "instrument", "chqrefno", "chequerefno", "chqnumber", "instrumentno"),
    "debit_amount": ("withdrawal", "withdrawals", "withdrawalamt", "withdrawalamount", "debit", "debits", "debitamount", "debitamt", "dramount", "dramt", "paidout", "withdrawn"),
    "credit_amount": ("deposit", "deposits", "depositamt", "depositamount", "credit", "credits", "creditamount", "creditamt", "cramount", "cramt", "paidin"),
    "amount": ("amount", "transactionamount", "txnamount", "amt", "tranamount"),
    "debit_credit_indicator": ("drcr", "crdr", "type", "txntype", "transactiontype", "dc", "cdr", "debitcredit", "creditdebit"),
    "balance": ("balance", "closingbalance", "runningbalance", "bal", "availablebalance", "balanceamount"),
    "serial": ("srno", "slno", "sno", "serialno", "serial", "txnno", "seqno"),
}
_NUMERIC_FIELDS = ("debit_amount", "credit_amount", "amount", "balance", "ambiguous_amount")
_MONEY_TOKEN = re.compile(r"^[+-]?(?:₹|Rs\.?|INR)?\d[\d,]*\.\d{1,2}$", re.I)
_PLAIN_INT = re.compile(r"^\d[\d,]{0,11}$")
_SIDE_WORD = re.compile(r"^(?:DR|CR|D|C|DEBIT|CREDIT)\.?$", re.I)


@dataclass
class Layout:
    fields: list                 # field name (or None) per column
    edges: list                  # len(fields)+1 column boundaries
    method: str                  # HEADER | CARRIED | INFERRED
    header_bottom: float | None = None
    notes: list = field(default_factory=list)

    def column_of(self, t: K.Token) -> int:
        best, best_ov = 0, float("-inf")
        for i in range(len(self.fields)):
            ov = min(t.x1, self.edges[i + 1]) - max(t.x0, self.edges[i])
            if ov > best_ov:
                best, best_ov = i, ov
        return best

    def col(self, name: str) -> int | None:
        return self.fields.index(name) if name in self.fields else None


def _key(text: str) -> str:
    return re.sub(r"[^a-z]", "", (text or "").lower())


def vocabulary(cfg) -> dict:
    vocab = {k: tuple(v) for k, v in VOCAB.items()}
    for name, extra in cfg.aliases_extra.items():
        vocab[name] = tuple(vocab.get(name, ())) + tuple(_key(e) for e in extra)
    return vocab


def field_of(text: str, vocab: dict, exact_only: bool = False) -> str | None:
    raw = (text or "").strip()
    key = _key(raw)
    if not key or any(c.isdigit() for c in raw) or len(raw) > 26 or len(raw.split()) > 3:
        return None
    pairs = sorted(((c, f) for f, cs in vocab.items() for c in cs), key=lambda p: -len(p[0]))
    for c, f in pairs:
        if key == c:
            return f
    if exact_only:
        return None
    for c, f in pairs:
        if len(c) > 4 and c in key:
            return f
    best = (0.0, None)
    for c, f in pairs:
        if len(c) >= 6 and len(key) >= 5:
            r = SequenceMatcher(None, key, c).ratio()
            if r > best[0]:
                best = (r, f)
    return best[1] if best[0] >= 0.8 else None


def _header_in(line: list, vocab: dict, h: float):
    """[(field, [tokens])] for the captions on one printed line (longest exact phrase first, then single words)."""
    groups, i = [], 0
    while i < len(line):
        hit = None
        for n in (3, 2):
            seg = line[i:i + n]
            if len(seg) == n and all(seg[j + 1].approx or seg[j].approx or seg[j + 1].x0 - seg[j].x1 <= 1.5 * h for j in range(n - 1)):
                f = field_of(" ".join(t.text for t in seg), vocab, exact_only=True)
                if f:
                    hit = (f, seg)
                    break
        if not hit:
            f = field_of(line[i].text, vocab)
            hit = (f, [line[i]]) if f else (None, [line[i]])
        groups.append(hit)
        i += len(hit[1])
    return groups


def is_header(line: list, vocab: dict, h: float) -> bool:
    fields = {f for f, _ in _header_in(line, vocab, h) if f}
    return bool(fields & {"transaction_date", "value_date"}) and bool(fields & {"debit_amount", "credit_amount", "amount"}) and len(fields) >= 3


def header_layout(token_lines: list, vocab: dict, h: float) -> Layout | None:
    for line in token_lines:
        if not is_header(line, vocab, h):
            continue
        groups = _header_in(line, vocab, h)
        cols: list = []                                  # [field|None, tokens]
        for f, toks in groups:
            if f is None and cols:
                prev = cols[-1][1]
                gap = toks[0].x0 - prev[-1].x1
                if toks[0].approx or gap <= 1.2 * h:
                    cols[-1][1] = prev + toks               # "Amt" after "Withdrawal": same column
                    continue
            cols.append([f, list(toks)])
        seen, fields = set(), []
        for f, _ in cols:
            if f == "transaction_date" and f in seen:
                f = "value_date" if "value_date" not in seen else None    # a second plain "Date" column
            elif f in seen:
                f = None
            if f:
                seen.add(f)
            fields.append(f)
        edges = [float("-inf")] + [(a[1][-1].x1 + b[1][0].x0) / 2 for a, b in zip(cols, cols[1:])] + [float("inf")]
        return Layout(fields, edges, "HEADER", max(t.y1 for _, ts in cols for t in ts))
    return None


# ---- inference without a header -----------------------------------------------------------------------------------
def _leading_date(line: list):
    texts = [t.text for t in line]
    for n in (1, 2, 3):
        if len(texts) < n:
            break
        got = D.find(" ".join(texts[:n]))
        if got and got[3] <= 1 and got[2].count(" ") + 1 == n:
            return n
    if len(line) > 1 and re.fullmatch(r"\d{1,4}", line[0].text):          # a serial number before the date
        got = D.find(line[1].text)
        if got:
            return 2
    return None


def _cluster(items: list, h: float) -> list:
    """items: Tokens. Group tokens that line up by left or right edge."""
    clusters: list = []
    for t in sorted(items, key=lambda t: t.x1):
        for c in clusters:
            if abs(t.x1 - c["x1"]) <= 1.5 * h or abs(t.x0 - c["x0"]) <= 1.5 * h:
                c["tokens"].append(t)
                c["x0"], c["x1"] = min(c["x0"], t.x0), max(c["x1"], t.x1)
                break
        else:
            clusters.append({"x0": t.x0, "x1": t.x1, "tokens": [t]})
    return clusters


def _sides_from_balance(rows: list, cols: tuple, bal: int, asc: bool):
    """Which of two amount columns is the debit, judged on the WHOLE table (never one row). None when not consistent."""
    pts = [(r.get(cols[0]), r.get(cols[1]), r.get(bal)) for r in rows]
    votes = {"A_debit": 0, "A_credit": 0}
    tested = 0
    for k in range(1, len(pts)):
        cur, prev = (pts[k], pts[k - 1]) if asc else (pts[k - 1], pts[k])
        row = pts[k] if asc else pts[k - 1]
        if cur[2] is None or prev[2] is None:
            continue
        delta = cur[2] - prev[2]
        if delta == 0:
            continue
        a, b = row[0], row[1]
        if a is not None and abs(delta) == a and b is None:
            votes["A_debit" if delta < 0 else "A_credit"] += 1
        elif b is not None and abs(delta) == b and a is None:
            votes["A_credit" if delta < 0 else "A_debit"] += 1
        else:
            continue
        tested += 1
    if tested < 3:
        return None
    best = max(votes, key=votes.get)
    return best if votes[best] / tested >= 0.8 else None


def infer_layout(token_lines: list, h: float) -> Layout | None:
    starts = [i for i, ln in enumerate(token_lines) if _leading_date(ln)]
    if len(starts) < 3:
        return None
    rows, date_x = [], [0.0, 0.0]
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else min(len(token_lines), i + 4)
        toks = [t for ln in token_lines[i:min(end, i + 4)] for t in ln]
        k = _leading_date(token_lines[i])
        lead = token_lines[i][:k]
        date_x = [min(date_x[0] or lead[0].x0, lead[0].x0), max(date_x[1], lead[-1].x1)]
        rows.append((lead, toks, token_lines[i]))
    money, side_toks = [], []
    for lead, toks, first in rows:
        for j, t in enumerate(toks):
            if t in lead:
                continue
            prev = toks[j - 1].text if j else ""
            nxt = toks[j + 1].text if j + 1 < len(toks) else ""
            if _MONEY_TOKEN.match(t.text) or (_PLAIN_INT.match(t.text) and (_SIDE_WORD.match(nxt) or _SIDE_WORD.match(prev))):
                money.append(t)
            elif _SIDE_WORD.match(t.text) and t.text.upper().rstrip(".") in ("DR", "CR"):
                side_toks.append(t)
    need = max(2, int(0.2 * len(rows)))                      # a debit column is only used on some rows
    num_cols = [c for c in _cluster(money, h) if len(c["tokens"]) >= need]
    need = max(3, int(0.5 * len(rows)))
    if not num_cols:
        return None
    num_cols.sort(key=lambda c: c["x0"])
    side_cols = [c for c in _cluster(side_toks, h) if len(c["tokens"]) >= need]
    occupancy = []
    for lead, toks, _ in rows:
        occupancy.append([any(t in c["tokens"] for t in toks) for c in num_cols])
    notes: list = []
    names: list
    n = len(num_cols)
    both = sum(all(o) for o in occupancy) / len(rows) if n >= 2 else 0
    if n == 1:
        names = ["amount"]
    elif n == 2:
        names = ["amount", "balance"] if both >= 0.8 else ["ambiguous_amount", "ambiguous_amount"]
    elif n == 3 and sum(o[2] for o in occupancy) / len(rows) >= 0.7 and sum(o[0] != o[1] for o in occupancy) / len(rows) >= 0.7:
        vals = []
        for lead, toks, _ in rows:
            r = {}
            for ci, c in enumerate(num_cols):
                for t in toks:
                    if t in c["tokens"]:
                        a = A.parse(t.text)
                        if a and a.ok:
                            r[ci] = a.value
            vals.append(r)
        iso = [D.find(" ".join(x.text for x in lead))[0] for lead, _, _ in rows]
        asc = iso[0] <= iso[-1] if iso[0] and iso[-1] else None
        verdict = _sides_from_balance(vals, (0, 1), 2, asc) if asc is not None and iso[0] != iso[-1] else None
        if verdict == "A_debit":
            names = ["debit_amount", "credit_amount", "balance"]
        elif verdict == "A_credit":
            names = ["credit_amount", "debit_amount", "balance"]
        else:
            names = ["ambiguous_amount", "ambiguous_amount", "balance"]
    else:
        names = ["ambiguous_amount"] * (n - 1) + ["balance"] if n >= 3 else ["ambiguous_amount"] * n
    if "ambiguous_amount" in names:
        notes.append("Columns were inferred without a header and could not be told apart reliably; amounts are not classified.")
    cols = [("transaction_date", date_x[0], date_x[1])]
    first_num = min(c["x0"] for c in num_cols)
    desc_right = min([first_num] + [c["x0"] for c in side_cols])
    cols.append(("description", date_x[1] + 1, desc_right - 1))
    for c in side_cols:
        cols.append(("debit_credit_indicator", c["x0"], c["x1"]))
    for name, c in zip(names, num_cols):
        cols.append((name, c["x0"], c["x1"]))
    cols.sort(key=lambda c: c[1])
    edges = [float("-inf")] + [(a[2] + b[1]) / 2 for a, b in zip(cols, cols[1:])] + [float("inf")]
    return Layout([c[0] for c in cols], edges, "INFERRED", None, notes)
