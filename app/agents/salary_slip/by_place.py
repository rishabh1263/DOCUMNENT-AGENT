"""
A SALARY SLIP READ BY THE PLACE OF ITS WORDS (2026-12-25).

A slip is a table: a caption's value stands in the cell beside it or below it. The older reader (extract.py) works on
lines of text, where the cells of a row run into each other ("Employee ID 12345 Name A PERSON"): on 11 real files the
code swallowed the name, the joining date the designation, and no total could be checked. Here
  * every page is looked at, not only the first two: a slip may stand behind an ITR, an ID card or an offer letter;
  * a value is taken from its own cell, and only if it has the shape of such a value (a UAN is 12 digits);
  * gross, deductions and net pay are the figures beside their captions for which net = gross - deductions; when none
    do, the figures are reported as they stand and stay unverified. A figure is never made up to fit.
Captions and headings live in app/config/financial_documents.yaml (salary_cells). No value read is logged.
"""

from __future__ import annotations

import difflib
import functools
import itertools
import logging
import re
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_MONTH = re.compile(r"(?<![A-Z])(JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|AUG(?:UST)?|SEPT?(?:EMBER)?|"
                    r"OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)[\s,.'/-]*((?:20)?\d{2})(?!\d)")
_DATE = re.compile(r"\d{1,2}\s*[-/. ]\s*(?:\d{1,2}|[A-Za-z]{3,9})\s*[-/. ,]\s*(?:\d{4}|\d{2})(?!\d)")
_PAN = re.compile(r"(?<![A-Z0-9])(?:[A-Z]{5}\d{4}[A-Z]|(?=[A-Z0-9*]*\*{3})[A-Z*]{5}[\d*]{4}[A-Z*])(?![A-Z0-9*])")   # or as printed: AB******1C
_FIGURE = re.compile(r"\d[\d,.:§]*\d|\d")                             # § = a digit that was read as an S
_MONEY = r"\d[\d,.]*[.,:]\d{2}"


@functools.lru_cache(maxsize=1)
def config() -> dict[str, Any]:
    """salary_cells of financial_documents.yaml; {} (reader off, the older one runs) when it cannot be read."""
    try:
        import yaml

        path = Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
        return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("salary_cells") or {}
    except Exception:  # noqa: BLE001
        logger.warning("salary_cells settings unreadable; the line reader is used")
        return {}


def enabled() -> bool:
    return bool(config().get("enabled"))


@dataclass(frozen=True)
class Cell:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def height(self) -> float:
        return max(1e-6, self.y1 - self.y0)


@dataclass
class Slip:
    """One slip as read. `money`: gross, deductions and net that add up, or the first figure beside each caption."""

    page: int = 0
    fields: dict[str, str] = field(default_factory=dict)
    money: dict[str, Decimal | None] = field(default_factory=dict)
    adds_up: bool | None = None
    basic: Decimal | None = None
    period: str | None = None
    when: tuple[int, int] | None = None
    text: str = ""
    cells: list[Cell] = field(default_factory=list)

    @property
    def paid(self) -> bool:
        """It says what was paid. An offer letter's pay annexure has the captions of a slip and no net pay."""
        return self.money.get("net") is not None

    @property
    def complete(self) -> bool:
        return bool(self.adds_up and self.fields.get("name"))


@dataclass
class Document:
    slips: list[Slip]
    best: Slip
    pages: int
    scanned: bool
    turned: int = 0
    unread: list[int] = field(default_factory=list)                   # pages not looked at (the slip was found before)
    glanced: list[Slip] = field(default_factory=list)                 # slips of which only the name and the month were read


# ---------------------------------------------------------------------------------------------------- words into cells
def letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"\((?:[^()]{0,14})\)", "", str(text).lower()))


def digits_again(text: str) -> str:
    """"DED. TOTAL: 173S3.36": inside an amount (a digit first, paise last) a letter is a misread digit. An S may be an 8
    or a 5 (kept as "§"): `amounts` gives both, and only the sum of the slip can say which."""
    return re.sub(r"(?<![A-Za-z0-9])\d[\dSsOoIlB,]*[.,]\d\d(?![A-Za-z0-9])",
                  lambda m: m.group(0).translate(str.maketrans("SsOoIlB", "§§00118")), text)


def split_cell(cell: Cell) -> list[Cell]:
    """OCR joins neighbours ("38,900.00 PF-Employees", "Total Deduction in Rs. 2,310.00"): cut between a figure with
    decimals and words, the place taken in proportion to the letters."""
    cell = replace(cell, text=digits_again(cell.text))
    cuts = [m.start(1) for m in re.finditer(r"(?<=\d[.,:]\d\d)()\s*(?=[A-Za-z(#*])", cell.text)]
    cuts += [m.end() for m in re.finditer(rf"[A-Za-z).:]\s*(?={_MONEY}(?!\d))", cell.text)]
    if not cuts:
        return [cell]
    width, n, out, last = cell.x1 - cell.x0, max(1, len(cell.text)), [], 0
    for cut in sorted(set(cuts)) + [len(cell.text)]:
        piece = cell.text[last:cut]
        if piece.strip():
            out.append(replace(cell, text=piece.strip(), x0=cell.x0 + width * last / n, x1=cell.x0 + width * cut / n))
        last = cut
    return out


def rows_of(cells: list[Cell]) -> list[list[Cell]]:
    out: list[list[Cell]] = []
    for cell in sorted(cells, key=lambda c: (c.cy, c.x0)):
        last = out[-1] if out else None
        if last and abs(cell.cy - sum(c.cy for c in last) / len(last)) <= 0.5 * min(cell.height, max(c.height for c in last)):
            last.append(cell)
        else:
            out.append([cell])
    return [sorted(row, key=lambda c: c.x0) for row in out]


def from_words(words: list[Cell]) -> list[Cell]:
    """The words of a text layer joined into cells: a gap wider than a space starts a new one."""
    out: list[Cell] = []
    for row in rows_of(words):
        cells: list[Cell] = []
        for word in row:
            last = cells[-1] if cells else None
            near = 0.85 * min(word.height, last.height) if last else 0.0
            if last and word.x0 - last.x1 < near and not (_is_figure(last.text) and _is_figure(word.text)):
                cells[-1] = Cell(f"{last.text} {word.text}", last.x0, min(last.y0, word.y0), max(last.x1, word.x1),
                                 max(last.y1, word.y1))
            else:
                cells.append(word)
        out += cells
    return out


# ------------------------------------------------------------------------------------------------------------- captions
@functools.lru_cache(maxsize=1)
def _captions() -> dict[str, str]:
    """letters of a caption -> what it is the caption of; the first entry of the config wins."""
    out: dict[str, str] = {}
    for name, words in (config().get("captions") or {}).items():
        for w in words or []:
            out.setdefault(letters(w), str(name))
    return out


def _one_slip(a: str, b: str) -> bool:
    """The same word with one letter misread, lost or added."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]


def _alike(key: str) -> str:
    """Letters OCR takes for each other made one ("Nane" = "Name")."""
    return key.replace("rn", "n").translate(str.maketrans("mjlceg", "niiooq"))


@functools.lru_cache(maxsize=1)
def _alike_captions() -> dict[str, str]:
    out: dict[str, str] = {}
    for cap, kind in _captions().items():
        if len(cap) >= 4:
            out.setdefault(_alike(cap), kind)
    return out


@functools.lru_cache(maxsize=4096)
def _kind(key: str) -> str | None:
    known = _captions()
    if key in known:
        return known[key]
    if len(key) >= 4 and _alike(key) in _alike_captions():
        return _alike_captions()[_alike(key)]
    if len(key) >= 8:
        kind = next((kind for cap, kind in known.items() if len(cap) >= 8 and _one_slip(cap, key)), None)
        if kind or len(key) < 10:
            return kind
        near = difflib.get_close_matches(key, [cap for cap in known if len(cap) >= 10], 1, 0.8)
        return known[near[0]] if near else None                       # a blurred long caption ("Date af Jeinng")
    return None


def caption(text: str) -> tuple[str, str] | None:
    """(what it is the caption of, the rest of the cell), or None. "UAN No: 1012", "NetPay:", "DOJ 01/04/2019"."""
    text = text.replace("：", ":").strip(" |*")
    head, colon, tail = text.partition(":")
    kind = _kind(letters(head))
    if kind:
        if colon:
            return kind, tail.strip(" :-")
        rest = re.search(r"[\d₹].*$", head)                          # the caption and its figure in one cell
        return kind, rest.group(0).strip() if rest else ""
    for word in ("uan", "pan"):                                       # their values have one shape only: "IF UAN NO"
        if re.search(rf"(?i)\b{word}\b", head) and len(head.split()) <= 4 and not re.search(r"\d", head):
            return word, tail.strip(" :-")
    if colon:                                                         # another caption ("Name and address of Contractor:")
        return None
    words = head.split()
    for n in range(min(5, len(words) - 1), 0, -1):                   # "Emp.No.: " is above; here "Designation Clerk"
        kind = _kind(letters("".join(words[:n])))
        if kind and len(letters("".join(words[:n]))) >= 3:
            return kind, " ".join(words[n:]).strip(" :-")
    return None


# --------------------------------------------------------------------------------------------------- shapes of a value
def amounts(text: str) -> list[Decimal]:
    """Every figure of a cell. OCR takes "," for "." and back: the last group of two digits is the paise."""
    out = []
    if "§" in text:
        return amounts(text.replace("§", "8")) + amounts(text.replace("§", "5"))
    for piece in _FIGURE.findall(re.sub(r"(?i)\b(?:rs|inr)\b\.?|₹|/-", " ", text)):
        parts = [p for p in re.split(r"[,.:]", piece) if p]
        if not parts:
            continue
        paise = parts.pop() if len(parts) > 1 and len(parts[-1]) <= 2 else ""
        try:
            value = Decimal("".join(parts) + ("." + paise if paise else ""))
        except InvalidOperation:
            continue
        if value < Decimal(10) ** 8:
            out.append(value)
    return out


_UNITS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                    "sixteen seventeen eighteen nineteen".split())}
_UNITS |= {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000, "lakhs": 100000, "lakh": 100000, "lacs": 100000, "lac": 100000, "crore": 10000000}


def in_words(text: str) -> Decimal | None:
    """The whole rupees of "Rupees Forty Four Thousand Six Hundred Forty Six Only", glued or not; None as soon as one
    piece is no number word (a word half read says nothing)."""
    key = re.sub(r"[^a-z]", "", text.lower())
    if "pais" in key:
        return None
    start = re.search("rupees|inwords|payable|payment|pay", key)
    key = key[start.end():] if start else key
    key = re.sub("^(?:in)?(?:words)?(?:rupees)?|only.*$", "", key)
    total = part = 0
    seen = 0
    names = sorted([*_UNITS, *_SCALES, "and"], key=len, reverse=True)
    while key:
        word = next((w for w in names if key.startswith(w)), None)
        word_end = len(word) if word else 0
        if word is None:                                              # one letter misread in a long word
            word = next((w for w in names if len(w) >= 5 and len(key) >= len(w)
                         and sum(a != b for a, b in zip(w, key)) == 1), None)
            word_end = len(word) if word else 0
        if word is None:
            return None
        key = key[word_end:]
        if word == "and":
            continue
        seen += 1
        if word in _UNITS:
            part += _UNITS[word]
        elif word == "hundred":
            part = max(1, part) * 100
        else:
            total, part = total + max(1, part) * _SCALES[word], 0
    return Decimal(total + part) if seen >= 2 else None


def _is_figure(text: str) -> bool:
    return bool(amounts(text)) and len(letters(re.sub(r"(?i)\b(?:rs|inr)\b\.?", "", text))) <= 1


def _name(value: str) -> str | None:
    value = re.sub(r"\s+", " ", re.sub(r"^\W+|[^\w.)]+$", "", value)).strip()
    words = value.split()
    if not 3 <= len(letters(value)) <= 60 or re.search(r"\d", value) or len(words) > 7 or caption(value):
        return None
    not_names = {letters(w) for w in config().get("no_name_words") or []}
    return None if any(letters(w) in not_names for w in words) else value


def _code(value: str) -> str | None:
    value = value.strip(" :;.-")
    ok = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/_. -]{0,19}", value) and re.search(r"\d", value) and not _DATE.search(value)
    return value if ok and len(value.split()) <= 2 and not re.fullmatch(rf"{_MONEY}", value) else None


def _uan(value: str) -> str | None:
    digits = re.sub(r"[\s-]", "", value)
    m = re.match(r"\D{0,3}(\d{12})(?!\d)", digits)
    return m.group(1) if m else None


def _pan(value: str) -> str | None:
    m = _PAN.search(value.upper().replace(" ", ""))
    return m.group(0) if m else None


def _date(value: str) -> str | None:
    m = _DATE.search(value)
    return re.sub(r"\s*([-/.])\s*", r"\1", m.group(0)).strip() if m else None


def _designation(value: str) -> str | None:
    value = re.sub(r"\s+", " ", value).strip(" :-")
    return value if 2 <= len(letters(value)) <= 60 and not _DATE.search(value) and not caption(value) else None


def _employer(value: str) -> str | None:
    value = re.sub(r"\s+", " ", re.split(r",", value, maxsplit=1)[0]).strip(" :-.")
    return value if len(letters(value)) >= 4 and not _DATE.search(value) and not caption(value) else None


SHAPE = {"employer": _employer, "name": _name, "code": _code, "uan": _uan, "pan": _pan, "joining": _date, "designation": _designation}


# -------------------------------------------------------------------------------------------------------- one slip read
def _values(rows: list[list[Cell]]) -> dict[str, str]:
    """Identity: the rest of the caption's own cell, else the cell to its right, else the one below it."""
    found: dict[str, str] = {}
    for i, row in enumerate(rows):
        for k, cell in enumerate(row):
            hit = caption(cell.text)
            if hit is None:
                continue
            kinds = hit[0].split("+")                                 # "Emp No/Name: 7/A PERSON"
            rest = hit[1]
            if not rest:
                beside = next((c.text for c in row[k + 1:] if c.text.strip(" :.-：|")), "")
                rest = "" if caption(beside) else beside.strip(" :：|")
            pieces = [rest] if len(kinds) == 1 else (rest.split("/", len(kinds) - 1) if rest.count("/") >= len(kinds) - 1 else [])
            for kind, piece in zip(kinds, pieces):
                if kind in SHAPE and kind not in found:
                    value = SHAPE[kind](piece)
                    if value is None and len(kinds) == 1 and not hit[1]:
                        below = [c for r in rows[i + 1:i + 2] for c in r if min(c.x1, cell.x1) - max(c.x0, cell.x0) > 0.4 * min(c.x1 - c.x0, cell.x1 - cell.x0)]
                        value = SHAPE[kind](below[0].text) if below and not caption(below[0].text) else None
                    if value:
                        found[kind] = value
    return found


def _money(rows: list[list[Cell]]) -> dict[str, list[Decimal]]:
    """The figures that may be the gross, the deductions, the net and the basic pay, the likeliest first."""
    beside: dict[str, list[Decimal]] = {"gross": [], "deductions": [], "net": [], "basic": [], "rounding": []}
    below: dict[str, list[Decimal]] = {k: [] for k in beside}
    heads = _halves(rows)
    for i, row in enumerate(rows):
        totals = [k for k, c in enumerate(row) if (caption(c.text) or ("",))[0] == "total"]
        for k, cell in enumerate(row):
            hit = caption(cell.text)
            if hit is None:
                continue
            kind = hit[0]
            if kind == "total":                                       # "TOTAL .. TOTAL": whose total its half says
                kind = heads(cell, totals.index(k), len(totals))
            if kind not in beside:
                continue
            found = amounts(hit[1]) if hit[1] and _is_figure(hit[1]) else []
            for other in row[k + 1:]:
                if _is_figure(other.text):
                    found += amounts(other.text)
                elif len(letters(other.text)) >= 3:
                    break
            beside[kind] += found
            if not found and kind in ("net", "gross", "deductions"):  # a heading: the figure stands below it
                for later in rows[i + 1:i + 1 + int(config().get("rows_below", 14))]:
                    under = [c for c in later if min(c.x1, cell.x1 + cell.height) - max(c.x0, cell.x0 - cell.height) > 0 and _is_figure(c.text)]
                    if under:
                        below[kind] += amounts(under[0].text)
                        break
            if not found and kind == "basic" and any((caption(c.text) or ("",))[0] == "gross" for c in row[k + 1:]):
                for later in rows[i + 1:i + 3]:                       # "Basic | D.A. | H.R.A. | Gross", the figures in the next line
                    under = [c for c in later if min(c.x1, cell.x1) - max(c.x0, cell.x0) > 0 and _is_figure(c.text)]
                    if under:
                        below[kind] += amounts(under[0].text)
                        break
    out = {k: list(dict.fromkeys(beside[k] + below[k])) for k in beside}
    out["words"] = []                                                 # the net pay is printed a second time, in words
    for i, row in enumerate(rows):
        line = "".join(c.text for c in row)
        if "only" in letters(line) or "rupees" in letters(line):
            nearby = "".join(c.text for c in rows[i + 1]) if i + 1 < len(rows) else ""
            said = [in_words(line), in_words(line + nearby)]
            for c in row:                                             # the words may go on in the line below
                under = next((u.text for u in (rows[i + 1] if i + 1 < len(rows) else []) if u.x0 < c.x1 and u.x1 > c.x0), "")
                said += [in_words(c.text + under), in_words(c.text)]
            out["words"] += [w for w in said if w]
    return out


def _halves(rows: list[list[Cell]]):
    """Which half of the table a bare "Total" closes: the headings (Actual | Earnings | Deductions) in their order."""
    head: list[str] = []
    places: list[float] = []
    for row in rows:
        marked = [(kind[5:], c.x0) for c in row if (kind := (caption(c.text) or ("",))[0]).startswith("half_")]
        if any(k == "deductions" for k, _ in marked) and len(marked) >= 2:
            head, places = [k for k, _ in marked], [x for _, x in marked]
            break

    def whose(cell: Cell, nth: int, of: int) -> str:
        if not head:
            return "" if of < 2 else ("gross" if nth == of - 2 else "deductions" if nth == of - 1 else "")
        name = head[nth] if of == len(head) else head[min(range(len(head)), key=lambda q: abs(places[q] - cell.x0))]
        return {"earnings": "gross", "deductions": "deductions"}.get(name, "")
    return whose


def _that_add_up(money: dict[str, list[Decimal]]) -> tuple[Decimal, Decimal, Decimal] | None:
    """(gross, deductions, net) with net = gross - deductions, a rupee of the payroll's own rounding apart, or the printed
    rounding. Each row has its columns in the same order (this month, then the year to date): the first figures are
    tried first, and a net pay above this month's gross is the year's, never the month's. The net pay in words counts
    as a reading of it."""
    least = Decimal(str(config().get("least_net", 500)))
    first = next((g for g in money["gross"] if g >= least), None)
    said = money.get("words") or []
    nets = list(dict.fromkeys(money["net"][:8] + said[:3]))
    options = []
    for (i, g), (j, d), (k, n) in itertools.product(enumerate(money["gross"][:8]), enumerate(money["deductions"][:8]), enumerate(nets)):
        if n < least or g < n or n > first or (d == 0 and j > 0):
            continue
        if abs(g - d - n) <= 1 or any(0 < r < 100 and abs(abs(g - d - n) - r) < Decimal("0.02") for r in money["rounding"]):
            agrees = any(abs(n - w) < 1 for w in said)
            options.append(((not agrees, i + j + k, k), (g, d, n)))
    return min(options)[1] if options else None


_NAMED_MONTH = re.compile(r"([A-Za-z]{3,12})[\s,.'/-]*(20\d{2})(?!\d)")
_LONG_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")


def _blurred_title(text: str, titles: list[str]) -> tuple[str, tuple[int, int]] | None:
    """The month of a title that is only half readable ("Salary fer the momth ef May-2026", "..monthofMlay-2026"): the
    words before the month must still be a known title, and the month's name may be one letter off if only one month is."""
    for m in _NAMED_MONTH.finditer(text):
        before, word = letters(text[:m.start()]), m.group(1).lower()
        word = re.sub(r"^.*(?:month|mth|nth)(?:of|af|ef|sf|or)?", "", word) or word
        fits = [k for k, name in enumerate(_LONG_MONTHS) if word in (name, name[:3])]
        fits = fits or [k for k, name in enumerate(_LONG_MONTHS) if _one_slip(name, word)]
        lead = before + letters(m.group(1))[: len(m.group(1)) - len(word)]
        if len(fits) == 1 and len(lead) >= 8 and difflib.get_close_matches(lead, titles, 1, 0.75):
            return f"{_LONG_MONTHS[fits[0]].upper()} {m.group(2)}", (int(m.group(2)), fits[0] + 1)
    return None


def _period(rows: list[list[Cell]]) -> tuple[str | None, tuple[int, int] | None]:
    """The slip's month: in a cell or row that speaks of the pay month first; never a joining or birth date."""
    titles = [letters(t) for t in config().get("month_titles") or []]
    from datetime import date

    def month(text: str) -> tuple[str, tuple[int, int]] | None:
        # letters only and glued words ("PayslipForTheMonthOfMAY2026"): the words before the month are taken away
        up = re.sub(r"(?i)(?:for|the|month|of|slip|period|salary|pay)+(?=[a-z]{3})", " ", text).upper()
        for m in _MONTH.finditer(up):
            if re.search(r"\d[\s/-]*$", up[:m.start()]) and not re.search(r"\d\s*TO\s*\d", up):
                continue                                              # a day of the month, not the pay month
            year = int(m.group(2)) + (2000 if len(m.group(2)) == 2 else 0)
            number = next(k + 1 for k, name in enumerate(MONTHS) if m.group(1).startswith(name))
            if 2000 <= year <= date.today().year + 1:
                return f"{m.group(1)} {year}", (year, number)
        return None

    for row in rows:
        for k, cell in enumerate(row):
            if any(t in letters(cell.text) for t in titles):
                for text in (cell.text, " ".join(c.text for c in row[k:k + 3])):
                    hit = month(text)
                    if hit:
                        return hit
    whole = [letters(t) for t in config().get("whole_titles") or []]
    for row in rows:
        for cell in row:
            hit = _blurred_title(cell.text, whole)
            if hit and hit[1][0] <= date.today().year + 1:
                return hit
    return None, None


def letterhead(cells: list[Cell]) -> str | None:
    """The employer without "Ltd" ("City Medical College"): the print above the slip's month that holds a word such
    as College or Hospital (config employer_words)."""
    words = {letters(w) for w in config().get("employer_words") or []}
    rows = rows_of(cells)
    title = next((i for i, row in enumerate(rows) if _period([row])[1]), 0)
    for row in rows[max(0, title - 5):title]:
        text = re.sub(r"\s+", " ", " ".join(c.text for c in row)).strip(" ,.-")
        if not re.search(r"\d|:", text) and 2 <= len(text.split()) <= 8 and any(letters(w) in words for w in text.split()):
            return text
    return None


def read_slip(cells: list[Cell], page: int = 0) -> Slip:
    parts = [p for c in cells for p in split_cell(c) if p.text.strip()]
    rows = rows_of(parts)
    money = _money(rows)
    right = _that_add_up(money)
    slip = Slip(page=page, fields=_values(rows), cells=parts, text="\n".join(" ".join(c.text for c in r) for r in rows))
    first = lambda k: money[k][0] if money[k] else None  # noqa: E731
    if not right and money["words"] and any(abs(n - w) < 1 for n in money["net"] for w in money["words"]):
        money["net"].sort(key=lambda n: not any(abs(n - w) < 1 for w in money["words"]))   # the net the words confirm
    slip.money = dict(zip(("gross", "deductions", "net"), right or (first("gross"), first("deductions"), first("net"))))
    slip.adds_up = True if right else (False if None not in slip.money.values() else None)
    basic = first("basic")
    slip.basic = basic if basic and (slip.money["gross"] is None or basic <= slip.money["gross"]) else None
    slip.period, slip.when = _period(rows)
    slip.candidates = money                                           # type: ignore[attr-defined]
    return slip


# --------------------------------------------------------------------------------------------- which pages are a slip
def _signs(cells: list[Cell]) -> set[str]:
    text = "|".join(letters(c.text) for c in cells)
    return {str(kind) for kind, words in (config().get("slip_page") or {}).items() if any(letters(w) in text for w in words)}


def signs(cells: list[Cell]) -> int:
    """How many kinds of things that only a pay slip prints together the page shows (config slip_page)."""
    return len(_signs(cells))


def is_slip(cells: list[Cell]) -> bool:
    return len(cells) >= 12 and signs(cells) >= int(config().get("slip_page_min", 4))


def slips_on(cells: list[Cell], page: int) -> list[Slip]:
    """The slips of one page. Two months printed one below the other are cut at their titles (or, where a title is not
    readable, at the lines that name the employee), so that one month's net pay never gets the other month's name."""
    rows = rows_of(cells)
    starts, seen = [], set()
    for i, row in enumerate(rows):
        when = _period([row])[1]
        if when and when not in seen:
            seen.add(when)
            starts.append(i)
    named = [i for i, row in enumerate(rows) if any((caption(c.text) or ("",))[0] == "name" for c in row)]
    tall = max((c.y1 for c in cells), default=1.0) - min((c.y0 for c in cells), default=0.0)
    named = [i for k, i in enumerate(named) if k == 0 or rows[i][0].cy - rows[named[k - 1]][0].cy > 0.25 * tall]
    if len(starts) < 2 and len(named) >= 2 and sum(any((caption(c.text) or ("",))[0] == "net" for c in r) for r in rows) >= 2:
        starts = named
    if len(starts) < 2:
        return [read_slip(cells, page)]
    cuts = []
    for i in starts:
        lead = 0                                                      # the letterhead above the title, never a figure
        while lead < 4 and i - lead - 1 >= 0 and not any(_is_figure(c.text) for c in rows[i - lead - 1]):
            lead += 1
        cuts.append(i - lead)
    cuts = [0, *cuts[1:], len(rows)]
    return [read_slip([c for row in rows[a:b] for c in row], page) for a, b in itertools.pairwise(cuts)]


def _text_pages(path: str) -> list[list[Cell] | None]:
    """Each page's cells from its text layer; None = a picture page (or almost no text)."""
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # type: ignore[no-redef]
    out: list[list[Cell] | None] = []
    with fitz.open(path) as doc:
        for page in doc:
            words = [Cell(str(w[4]), *map(float, w[:4])) for w in page.get_text("words")]
            out.append(from_words(words) if sum(len(w.text) for w in words) >= 100 else None)
    return out


def _cells(tokens: list[Any]) -> list[Cell]:
    return [Cell(str(t.text), float(t.x0), float(t.y0), float(t.x1), float(t.y1)) for t in tokens if str(t.text).strip()]


def people(slips: list[Slip]) -> int:
    """How many different people the slips name. The same person is written in several ways ("S RAMESH", "Ramesh S",
    a letter misread): one longer word in common is enough."""
    found: list[list[str]] = []
    for slip in slips:
        words = [w for w in (letters(x) for x in (slip.fields.get("name") or "").split()) if len(w) >= 3]
        if not words:
            continue
        joined = "".join(words)
        for other in found:
            if difflib.SequenceMatcher(None, joined, "".join(other)).ratio() >= 0.75 \
                    or any(len(w) >= 4 and difflib.SequenceMatcher(None, w, o).ratio() >= 0.85 for w in words for o in other):
                break
        else:
            found.append(words)
    return len(found)


def _sure_of_name(slip: Slip, tokens: list[Any]) -> float:
    """How sure the reader was of the line that holds the name; 1.0 when that line is not found again."""
    name = letters(slip.fields.get("name") or "")
    return max((float(getattr(t, "confidence", 1.0)) for t in tokens if name and name in letters(str(t.text))), default=1.0)


def _worth_reading(texts: list[str]) -> bool:
    """After the shorter half of a page's lines (its labels and figures): one word of a pay slip among them is enough."""
    return signs([Cell(t, 0, 0, 1, 1) for t in texts if t]) >= 1


def _bare_totals(cells: list[Cell]) -> Slip | None:
    """
    The figures of a slip that prints no label above or beside its totals (a form filled into its columns).

    Taken only when they prove themselves: a row holds three amounts of which the third is the first less the second,
    AND the first two are each the exact sum of the amounts printed above them in their own column.
    """
    parts = [p for c in cells for p in split_cell(c) if p.text.strip()]
    paid = [(p, Decimal(re.sub(r"[^\d]", "", p.text)) / 100) for p in parts if re.fullmatch(r"\D{0,2}\d[\d,]*[.,]\d\d\D?", p.text.strip())]

    def is_sum(total: Cell, value: Decimal, least: int) -> bool:
        above = [v for p, v in paid if p.cy < total.cy - total.height / 2 and min(p.x1, total.x1) > max(p.x0, total.x0)]
        return len(above) >= least and sum(above) == value

    for row in rows_of(parts):
        line = [(p, v) for p, v in paid if any(p is c for c in row)]
        for i, (a, gross) in enumerate(line):
            for j, (b, less) in enumerate(line[i + 1:], i + 1):
                net = next((v for _, v in line[j + 1:] if v == gross - less), None)
                if net and net >= Decimal(str(config().get("least_net", 500))) and is_sum(a, gross, 4) and is_sum(b, less, 3):
                    slip = Slip(page=0, fields={}, cells=parts, text="\n".join(" ".join(c.text for c in r) for r in rows_of(parts)))
                    slip.money, slip.adds_up = {"gross": gross, "deductions": less, "net": net}, True
                    return slip
    return None


def _second_look(slip: Slip, image: Any) -> Slip:
    """A slip whose figures do not add up, or without a name, is read once more from a larger picture: at the usual size
    a digit may be misread (a real slip was refused for one). The figures of both readings compete; what adds up wins."""
    side = int(config().get("second_look_side") or 0)
    if image is None or not side or max(image.size) <= side * 0.6:
        return slip
    try:
        from app.agents.document_agent import scan_text

        again = read_slip(_cells(scan_text.level(scan_text._read_tokens(
            image, upright=True, side=side, recogniser=str(scan_text._scan_config("SALARY_SLIP").get("recogniser") or "")))), slip.page)
    except Exception as exc:  # noqa: BLE001 - the first reading stands
        logger.warning("salary slip second look failed: %s", type(exc).__name__)
        return slip
    if not again.adds_up and not slip.adds_up:
        both = {k: list(dict.fromkeys(slip.candidates[k] + again.candidates[k])) for k in slip.candidates}  # type: ignore[attr-defined]
        right = _that_add_up(both)
        if right:
            slip.money, slip.adds_up = dict(zip(("gross", "deductions", "net"), right)), True
        elif slip.money != again.money:                               # read differently: a misreading, not a finding
            slip.adds_up = None
    elif again.adds_up and not slip.adds_up:
        slip.money, slip.adds_up, slip.basic = again.money, True, again.basic or slip.basic
    slip.fields = {**again.fields, **slip.fields}
    slip.period, slip.when = (slip.period, slip.when) if slip.when else (again.period, again.when)
    return slip


def _glances(path: str, pages: list[int]) -> tuple[list[Slip], dict[int, dict], list[int]]:
    """(the slips on these picture pages, as far as their first lines tell; what was begun of each page; the pages looked
    at). Two pages in a row without a slip after one was seen end it: the rest is another paper."""
    from app.agents.document_agent import scan_text

    share, slips, begun, seen, others = float(config().get("glance_share") or 0), [], {}, [], 0

    def enough(texts: list[str]) -> bool:
        cells = [Cell(t, 0, 0, 1, 1) for t in texts if t]
        return any(_period([[c]])[1] for c in cells) and any((caption(c.text) or ("",))[0] == "name" for c in cells)

    pages = pages[: int(config().get("most_glances", 12))] if share else []
    for n, text, part in scan_text.glances(path, pages, document_type="SALARY_SLIP", share=share, enough=enough):
        seen.append(n)
        rows = rows_of(_cells(text.tokens))
        found = [c for row in rows[:-1] for c in row]                 # the last line may be cut in the middle
        signs_seen = _signs(found)
        if len(signs_seen) >= 2 and signs_seen & {"title", "person"}:
            slips += slips_on(found, n)
            others = 0
        else:
            others += 1
        begun[n] = part
        for old in sorted(begun, key=lambda p: max((s.when or (0, 0) for s in slips if s.page == p), default=(0, 0)))[:-2]:
            del begun[old]                                            # a page's picture is large: the two latest months are kept
        if slips and others >= 2:
            break
    return slips, begun, seen


def read_document(path: str, first_read: tuple[list[Any], Any, str] | None = None, *, pictures: bool = True, most: int | None = None,
                  every: bool = False, texts: dict[int, tuple[str, dict]] | None = None) -> Document | None:
    """
    The slip of a file, or None when no page is one (the older reader then does what it did).

    Pages with a text layer cost nothing and are looked at first; among their slips the latest month that adds up is
    taken. Otherwise the pictures are read one by one, and the reading stops at the first slip that is complete
    (`every`: all pages are read and every slip is listed). Of a page that is no slip only the upper part is read, and a
    page with hardly any words is not turned round; both are read in full if no slip is found otherwise.
    `first_read`: page one as the classifier already read it (its words, its picture, "few" words or ""), not read twice.
    `texts`: filled with each picture page read, for the older reader when no page turns out to be a slip.
    """
    from app.agents.document_agent import scan_text

    pages = [None] if scan_text.is_image(path) else _text_pages(path)
    typed = [s for n, cells in enumerate(pages) if cells and is_slip(cells) for s in slips_on(cells, n) if s.paid]
    todo = [n for n, cells in enumerate(pages) if cells is None]
    # WHOSE SLIPS AND WHICH MONTHS (2026-12-25): the first lines of every picture page are read before one is read in full.
    # Reading stopped at the first slip: the latest month was missed (April given, June in the file), and so was a second
    # person's slip behind it.
    glanced, begun, seen = _glances(path, [n for n in todo if n or not (first_read and first_read[0])]) \
        if pictures and not every and (len(todo) > 1 or typed and todo) else ([], {}, [])
    if typed and not (every and todo and pictures):
        best = max(typed, key=lambda s: (s.complete, bool(s.adds_up), s.when or (0, 0), -s.page))
        if not any((s.when or (0, 0)) > (best.when or (0, 0)) for s in glanced):
            return Document(typed, best, len(pages), scanned=False, unread=[] if every else [n for n in todo if n not in seen], glanced=glanced)
    if not pictures:                                                   # SALARY_SLIP_OCR_ENABLED=false
        return None
    slips: list[Slip] = []
    limit = int(config().get("most_pages_every" if every else "most_pages", 6))
    limit = min(limit, most) if most else limit
    alone, turned, read, several = len(todo) == 1, 0, 0, False         # several: a page held more than one month
    looks: dict[int, tuple[Any, list[Any]]] = {}                      # each slip's picture and words, for its spaces
    again: list[int] = []                                             # pages given up half read or not turned
    sure: dict[int, float] = {}                                       # how sure the reader was of each slip's name
    bare: list[Slip] = []                                             # figures without labels: only when no page is a slip
    done: set[int] = set()
    full = alone
    if glanced:                                                        # only slips are read, the latest month first
        when = {n: max((s.when or (0, 0) for s in glanced if s.page == n)) for n in {s.page for s in glanced}}
        first = [0] if 0 in todo and 0 not in when and 0 not in seen else []
        todo, full = first + sorted(when, key=lambda n: (when[n], -n), reverse=True), True
    elif seen:                                                         # no page names itself a slip: all are read, with more care
        full, begun = True, {}
    while todo or (again and not slips and not full):
        if not todo:
            todo, full, read = again, True, 0
        n = todo.pop(0)
        if read >= limit and (every or not slips):
            todo.insert(0, n)
            break
        read += 1
        done.add(n)
        image = None
        if n == 0 and first_read and first_read[0] and not (full and first_read[2]):
            tokens, image, why = first_read
            if why:
                again.append(n)
        else:
            tokens = []
            for text, info in scan_text.iter_scanned_pages(path, document_type="SALARY_SLIP", max_pages=1, pages=[n],
                                                           turn_few=full, worth=None if full else _worth_reading,
                                                           begun=begun.pop(n, None), **({"find_side": 0} if seen and not glanced else {})):
                tokens, image = getattr(text, "tokens", []), info.get("image")
                if not full and (info.get("part") or info.get("wrong_way")):
                    again.append(n)
                    if info.get("part"):
                        begun[n] = info["part"]
                elif texts is not None:
                    texts[n] = (str(text), {k: v for k, v in info.items() if k != "image"})
                turned += bool(info.get("rotated"))
        found = _cells(tokens)
        if not is_slip(found):
            unlabelled = _bare_totals(found) if len(bare) == 0 else None
            if unlabelled:
                unlabelled.page = n
                bare.append(unlabelled)
                if seen and not glanced and not every:                # they prove themselves, and no other page names itself a slip
                    break
            continue
        on_page = slips_on(found, n)
        for s in on_page:
            looks[id(s)] = (image, tokens)
        if len(on_page) > 1:
            slips += [s for s in on_page if s.paid]
            if every:
                continue
            if several or not todo or glanced and any(s.complete for s in slips):
                break
            several, todo = True, todo[-1:]                           # the latest month stands on the last page
            continue
        slip = on_page[0]
        if not slip.paid and "net" not in _signs(found):
            continue
        # figures that do not add up are looked at again now; only the name missing: the next month's page is read first
        if not slip.complete and not (slip.adds_up and todo and not slips):
            slip = _second_look(slip, image)
        slips.append(slip)
        sure[id(slip)] = _sure_of_name(slip, tokens)
        if slip.complete and len(slips) == 1 and todo and sure[id(slip)] < float(config().get("sure_name") or 0):
            continue                                                   # a letter of the name is in doubt: one page more
        if not every and (several or slip.complete or len(slips) >= int(config().get("most_slips", 2))):
            break
    slips = slips + typed or bare
    if not slips:
        return None
    latest = several or every or bool(glanced)
    best = max(slips, key=lambda s: (s.complete, bool(s.adds_up), bool(s.fields.get("name")), (s.when or (0, 0)) if latest else (0, 0), -s.page))
    clearer = max((s for s in slips if s.fields.get("name") and id(s) in sure), key=lambda s: sure[id(s)], default=best)
    if not every and best.fields.get("name") and sure.get(id(best), 1.0) < sure.get(id(clearer), 0.0) and people([best, clearer]) == 1 \
            and len(letters(best.fields["name"])) <= len(letters(clearer.fields["name"])) + 1:
        best.fields["name"] = clearer.fields["name"]                   # the same person, printed more clearly there
        looks[id(best)] = looks.get(id(clearer), looks.get(id(best)))
    for slip in slips if every else [best]:
        for key in ("name", "designation"):                           # "RAVIKUMARSHAH": the large copy joins words
            value = slip.fields.get(key) or ""
            if id(slip) in looks and any(len(letters(w)) >= 10 for w in value.split()):
                slip.fields[key] = scan_text.spaced_again(*looks[id(slip)], value)
    read_in_full = {s.page for s in slips}
    return Document(slips, best, len(pages), scanned=True, turned=turned,
                    unread=[n for n, cells in enumerate(pages) if cells is None and n not in seen and n not in done] if glanced else sorted(todo),
                    glanced=[s for s in glanced if s.page not in read_in_full])


__all__ = ["Cell", "Document", "Slip", "enabled", "is_slip", "people", "read_document", "read_slip"]
