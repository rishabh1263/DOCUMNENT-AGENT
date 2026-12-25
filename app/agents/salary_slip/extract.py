"""
Salary slip extraction.

Reads a form-style layout common to Indian payroll software (eHCMS, greytHR,
Keka and similar): a header of label/value pairs (Employee Code, Name, PAN,
UAN...), followed by an Earnings table and a Deductions table, each ending in
a "Total" row, and a Net Pay figure.

pypdf extracts this kind of PDF one CELL per line -- a caption on one line,
its value on the next -- not "Label : Value" on a single line the way the
text visually reads. This is the same pattern the crowded-header Driving
Licence layout produced, and is handled the same way: locate the caption,
then read the value from the line(s) immediately following it, rather than
searching the caption's own line.

Every caption is matched by MEANING through a synonym list, not one fixed
wording -- "Net Pay" on this payslip, "Net Salary" or "Take Home" on
another, mirroring the Sale Deed's First Party/Vendor/Seller captions.
Nothing here is tied to a specific employer, employee, or amount: the
extractor was built by reading one real payslip's structure, but every value
it looks for is found by its caption, never by its position on the page or
by matching this payslip's own numbers.

VERIFICATION STATUS: proven on one real slip (one payroll software, one
employer). The net-pay arithmetic check is the load-bearing signal -- it is
what a caller should trust, not the presence of fields alone.
"""

from __future__ import annotations

import functools
import logging
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path

from app.agents.salary_slip.schemas import SalarySlipResult, SalarySlipStatus, SlipRead

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=1)
def _cfg() -> dict:
    """Captions added in config (financial_documents.yaml salary_captions); {} when the file is unreadable."""
    try:
        import yaml

        path = Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
        return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("salary_captions") or {}
    except Exception:  # noqa: BLE001 - the built-in captions only, as before
        return {}


def _with(builtin: tuple[str, ...], key: str) -> tuple[str, ...]:
    """The built-in captions, then the config's, in that order (the built-in wording keeps priority)."""
    return builtin + tuple(str(c) for c in (_cfg().get(key) or []) if str(c) not in builtin)

_AMOUNT_RE = re.compile(
    r"^-?(?:"
    r"\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?"   # 1,23,456.00 -- grouped
    r"|\d+(?:\.\d{1,2})?"                   # 31986.00 -- plain, any length
    r")$"
)

# Caption synonyms. Each tuple is tried in order; the first that matches a
# line wins. Extending coverage to another payroll system means adding a
# variant here, not writing a new extractor.
# "Name of Workman" is the statutory FORM XIX wording used on contractor wage
# slips, which carry none of the corporate captions but are a real and common
# income document for contract-labour applicants.
_EMPLOYEE_NAME_CAPTIONS = (
    "Employee Name", "Name of Employee", "Emp Name",
    "Name of Workman", "Workman Name",
)
_EMPLOYEE_CODE_CAPTIONS = ("Employee Code", "Employee ID", "Emp Code", "Emp ID")
_DESIGNATION_CAPTIONS = ("Designation", "Job Title")
_DOJ_CAPTIONS = ("Date of Joining", "DOJ", "Joining Date")
_PAN_CAPTIONS = ("PAN No.", "PAN No", "PAN Number", "PAN")
_UAN_CAPTIONS = ("UAN NO.", "UAN No", "UAN Number", "UAN")

# The trailing FORM XIX variants are singular ("Gross Earning") or worded
# differently ("Net paid amount"); they are listed after the corporate
# captions so an ordinary payslip still matches on its own wording first.
_GROSS_CAPTIONS = (
    "Total Earnings", "Gross Earnings", "Total Salary", "Gross Salary",
    "Gross Earning", "Gross Wages",
)
_BASIC_CAPTIONS = (
    "Basic Salary", "Basic Pay", "BASIC", "Basic Wages",
)
_DEDUCTIONS_CAPTIONS = (
    "Total Deductions", "Total Deduction", "Deductions, if any",
)
_NET_PAY_CAPTIONS = (
    "Net Pay", "Net Salary", "Take Home Pay", "Net Amount",
    "Net paid amount", "Net Paid Amount",
)

# A company letterhead virtually always carries a legal-entity suffix. Used
# instead of "the first line on the page", because a form PDF's internal text
# order does not reliably put the letterhead first -- on a real slip it was
# roughly line 50 of over 100, with several unrelated tables ahead of it in
# extraction order despite appearing at the top of the printed page.
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(LIMITED|LTD\.?|PVT\.?\s*LTD\.?|PRIVATE\s+LIMITED|LLP|INC\.?|CORP(?:ORATION)?\.?)\b",
    re.IGNORECASE,
)

_MONTH_RE = re.compile(
    r"\b(JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|"
    r"AUG(?:UST)?|SEP(?:T(?:EMBER)?)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"
    r"\s*(\d{4})\b",                       # "JUNE 2025", and "JUNE2025" as OCR glues it
    re.IGNORECASE,
)


_GLUED_MONTH_RE = re.compile(
    r"(?:MONTHOF|PERIOD|FORTHEMONTH|SALARYFOR|PAYSLIPFOR)(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|"
    r"SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER|JAN|FEB|MAR|APR|JUN|JUL|AUG|SEPT|SEP|OCT|NOV|DEC)[-/,]?(\d{4})")

_CAPTIONED_SHORT_MONTH_RE = re.compile(
    r"\bMonth\s*[:\-]*\s*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*[-/\s']?(\d{2})\b", re.IGNORECASE)

#: A company suffix OCR glued to the name ("ACMEINDUSTRIESLIMITED").
_GLUED_SUFFIX_RE = re.compile(r"(?<=[A-Z])(PRIVATELIMITED|PVTLTD|LIMITED|LTD)$")


def _parse_amount(text: str) -> Decimal | None:
    text = (text or "").strip()
    if not _AMOUNT_RE.match(text):
        return None
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def _find_caption_line(lines: list[str], captions: tuple[str, ...]) -> int | None:
    """
    Index of the first line that IS one of the caption variants.

    An exact (case/punctuation-insensitive) match on the WHOLE line, not a
    substring search -- captions on this form are short, standalone cells,
    and a substring match risks matching a longer sentence that happens to
    contain the caption text.
    """
    normalised = {c.strip().lower().rstrip(".:") for c in captions}
    for i, line in enumerate(lines):
        key = line.strip().lower().rstrip(".:")
        if key in normalised:
            return i
    return None


def _value_inline(lines: list[str], captions: tuple[str, ...]) -> str | None:
    """
    The value sitting on the SAME line as its caption.

    Corporate payslips are tables, so the value is in the next cell and
    _value_after finds it. Statutory FORM XIX wage slips are printed forms
    instead, and read "Name of Workman:- GOPAL ...", with the caption and the
    value on one line separated by a colon, a dash, or both.

    Anchored at the start of the line rather than searched anywhere in it,
    which keeps the guarantee _find_caption_line is careful about: a sentence
    that merely mentions the caption partway through is not a value cell.
    """
    for caption in captions:
        pattern = re.compile(
            r"^\s*" + re.escape(caption) + r"\s*[:\-]+\s*(\S.*)$",
            re.IGNORECASE,
        )
        for line in lines:
            match = pattern.match(line)
            if match:
                value = match.group(1).strip()
                if value:
                    return value
    return None


#: Captions that start a NEW cell on an OCR'd two-column line, where a value ends.
_STOP_CAPTIONS = (
    "Bank Name", "BankName", "Bank A/c No", "Bank A/C No", "Account No", "UAN NO", "UAN No", "UAN",
    "PF No", "ESI No", "PAN No", "PAN", "Aadhar No", "Aadhaar No", "PaySlip No", "Payslip No",
    "Department", "Region", "Branch", "Location", "Designation", "Grade", "Date of Joining",
    "Paid Days", "Days Paid", "Employee Code", "Employee Name", "Regime Type", "RegimeType",
)


def _value_spaced(lines: list[str], captions: tuple[str, ...]) -> str | None:
    """
    An OCR'd line: "Employee Name  A PERSON  BankName AXIS BANK". The value is
    what follows the caption, up to the next known caption -- a value never runs
    into the next cell. Only consulted when the table and colon forms found nothing.
    """
    stops = _with(_STOP_CAPTIONS, "stop")
    stop = re.compile(r"\s+(?:" + "|".join(re.escape(c) for c in stops) + r")(?:\b|(?<=\.))\.?", re.IGNORECASE)
    for caption in captions:
        # the caption at the start of the line, or after a space mid-line (an OCR'd two-column header row puts
        # "Designation X  Date of Joining Y" on one line; 2026-11-12: joining date / UAN / code were read 0 times)
        pattern = re.compile(r"(?:^|\s)" + re.escape(caption) + r"\s*[:\-]*\s+(\S.*)$", re.IGNORECASE)
        for line in lines:
            match = pattern.search(line)
            if not match:
                continue
            value = stop.split(match.group(1), maxsplit=1)[0].strip(" :-")
            if value:
                return value
    return None


def _value_line_start(lines: list[str], captions: tuple[str, ...]) -> str | None:
    """A bare caption ("Name") only at the START of a line, its value up to the next known caption
    ("Name MR.ANIL K. Emp.No 10001" -> "MR.ANIL K."). Mid-line it is another cell's caption ("Bank Name")."""
    if not captions:
        return None
    stops = _with(_STOP_CAPTIONS, "stop")
    stop = re.compile(r"\s+(?:" + "|".join(re.escape(c) for c in stops) + r")(?:\b|(?<=\.))\.?", re.IGNORECASE)
    for caption in captions:
        pattern = re.compile(r"^\s*" + re.escape(caption) + r"\s*[:\-]*\s+(\S.*)$", re.IGNORECASE)
        for line in lines:
            match = pattern.match(line)
            if match:
                value = stop.split(match.group(1), maxsplit=1)[0].strip(" :-")
                if len(re.sub(r"[^A-Za-z]", "", value)) >= 3:
                    return value
    return None


def _unglue(text: str) -> str:
    """
    OCR drops the space inside a caption: "EmployeeName", "TotalEarnings", "NetPay", "Payslipforthe month of".
    Every known caption is put back in its spaced form (case and spacing free), so the parser reads an OCR'd slip as
    it reads a text layer. Only OCR'd text is touched (2026-11-12: name 7/36, net pay 12/36 on synthetic scans).
    """
    captions = set(_STOP_CAPTIONS)
    for group in (_EMPLOYEE_NAME_CAPTIONS, _EMPLOYEE_CODE_CAPTIONS, _DESIGNATION_CAPTIONS, _DOJ_CAPTIONS,
                  _PAN_CAPTIONS, _UAN_CAPTIONS, _GROSS_CAPTIONS, _BASIC_CAPTIONS, _DEDUCTIONS_CAPTIONS,
                  _NET_PAY_CAPTIONS):
        captions.update(group)
    for caption in sorted(captions, key=len, reverse=True):
        words = [re.escape(w) for w in caption.split()]
        if len(words) < 2:
            continue
        pattern = re.compile(r"(?<![A-Za-z])" + r"\s*".join(words) + r"(?![a-z])", re.IGNORECASE)
        text = pattern.sub(caption, text)
    return text


def _value_after(lines: list[str], captions: tuple[str, ...]) -> str | None:
    """
    The value for a caption: the next cell, or the rest of the same line.

    Whole-line captions are tried first so existing table-style payslips keep
    resolving exactly as before; the inline form is only consulted when that
    finds nothing.
    """
    index = _find_caption_line(lines, captions)
    if index is None:
        return _value_inline(lines, captions) or _value_spaced(lines, captions)

    for offset in range(1, 3):
        if index + offset >= len(lines):
            break
        candidate = lines[index + offset].strip()
        if candidate:
            return candidate

    return _value_inline(lines, captions)


def _header_row_cell(lines: list[str], index: int, caption: str) -> Decimal | None:
    """
    A HEADER ROW AND ITS FIGURES ON THE LINE BELOW: "Basic P.P. D.A H.R.A. Others* Gross" then
    "33205.00 0.00 13282.00 6641.00 8760.00 61888.00" (real hospital slip). When the caption is one of the header's
    words and the next line holds exactly as many amounts as the header has words, the caption's column is its value.
    Any other shape returns None (the caption's figure is looked for as before).
    """
    words = lines[index].split()
    key = caption.lower().strip(".:*")
    hits = [j for j, w in enumerate(words) if w.lower().strip(".:*") == key]
    if len(hits) != 1 or len(words) < 3 or index + 1 >= len(lines):
        return None
    figures = lines[index + 1].split()
    amounts = [_parse_amount(f) for f in figures]
    if len(figures) != len(words) or any(a is None for a in amounts):
        return None
    return amounts[hits[0]]


def _amount_after(lines: list[str], captions: tuple[str, ...]) -> Decimal | None:
    """
    The first genuine amount after a caption line.

    A caption is sometimes followed immediately by a label suffix like "(A)"
    on the same extracted line before the figure appears on a later one, so
    the caption line's own trailing text is tried first, then subsequent
    lines.
    """
    for caption in captions:
        for i, line in enumerate(lines):
            if caption.lower() not in line.lower():
                continue
            # case-insensitive, as the match above (2026-12-14: caption "BASIC" matched "3 Basic Wages 23218.00", the
            # case-sensitive split kept the WHOLE line and its digits glued into 3,23,218 -- row label + value)
            rest = line[line.lower().index(caption.lower()) + len(caption):]
            trailing = re.sub(r"[^\d.,]", "", rest)
            amount = _parse_amount(trailing) if trailing else None
            if amount is not None:
                return amount
            # AN OCR'D TABLE ROW keeps its columns on one line ("Total Earnings (A)
            # 31986.00 0.00 63972.00"): gluing the digits made it unparseable and
            # the search fell through to another caption's figure. The FIRST
            # amount after the caption is the current-month cell.
            for piece in re.findall(r"-?\d[\d,]*(?:\.\d{1,2})?", rest):
                amount = _parse_amount(piece)
                if amount is not None:
                    return amount
            cell = _header_row_cell(lines, i, caption)
            if cell is not None:
                return cell
            for offset in range(1, 4):
                if i + offset >= len(lines):
                    break
                amount = _parse_amount(lines[i + offset])
                if amount is not None:
                    return amount
    return None


def _find_employer_name(lines: list[str]) -> str | None:
    """
    The company-suffixed line most likely to be the genuine employer.

    A payslip processed through a third-party payroll vendor can print that
    vendor's own legally-suffixed name too ("Processed using XYZ Payroll
    Private Limited"), and this has not been tested against a real sample
    that does that -- the one real payslip available had only one
    company-suffixed name on the page at all, so this preference could not
    be exercised either way.

    Where more than one candidate exists, the genuine employer's letterhead
    is followed by a postal address (seen on the real sample: "SHRIRAM
    FINANCE LIMITED" then "6th Floor..., Navi Mumbai - 400710"), while a
    vendor credit line typically is not. A candidate followed within 3 lines
    by something PIN-code-shaped is preferred; when none qualifies, the
    first candidate in reading order is kept as before, so this is
    additive and cannot make an already-correct single-candidate case wrong.
    """
    candidates = [
        i for i, line in enumerate(lines[:200])
        if _COMPANY_SUFFIX_RE.search(line)
        or _GLUED_SUFFIX_RE.search(line.strip().upper().replace(" ", ""))
    ]
    # 2026-12-25: "Absent, LLP, Suspension" (a kind of leave) and "(Formerly known as ..)" are not the employer
    candidates = [i for i in candidates if not re.search(r"(?i),\s*LLP\s*,|\bformerly\b", lines[i])]
    # the glued suffix gets its space back ("ACMELIMITED" -> "ACME LIMITED")
    lines = [_GLUED_SUFFIX_RE.sub(lambda m: " " + m.group(1), l.strip())
             if _GLUED_SUFFIX_RE.search(l.strip()) else l for l in lines]
    if not candidates:
        return None

    pin_re = re.compile(r"\b\d{6}\b")
    for i in candidates:
        for offset in range(1, 4):
            if i + offset < len(lines) and pin_re.search(lines[i + offset]):
                return lines[i].strip()[:120]

    return lines[candidates[0]].strip()[:120]


def ocr_enabled() -> bool:
    """Whether a slip with no text layer is OCR'd (SALARY_SLIP_OCR_ENABLED, default on)."""
    import os

    return (os.getenv("SALARY_SLIP_OCR_ENABLED", "true") or "true").lower() == "true"


def max_ocr_pages() -> int:
    import os

    try:
        return max(1, int(os.getenv("SALARY_SLIP_OCR_PAGES", "2")))
    except ValueError:
        return 2


_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def _page_count(path: str) -> int:
    """Pages in a PDF (1 for an image or an unreadable file)."""
    if Path(path).suffix.lower() != ".pdf":
        return 1
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz  # type: ignore[no-redef]
        with fitz.open(path) as doc:
            return max(1, doc.page_count)
    except Exception:  # noqa: BLE001
        return 1


def _slip_header_lines(lines: list[str]) -> list[tuple[int, tuple[int, int] | None, str]]:
    """(line index, (year, month) or None when unreadable, period text) of each slip header (config slip_headers)."""
    headers = sorted({str(h) for h in (_cfg().get("slip_headers") or [])}, key=len, reverse=True)
    if not headers:
        return []
    pattern = re.compile(r"(?:" + "|".join(r"\s*".join(map(re.escape, h.split())) for h in headers) + r")"
                         r"\s*([A-Za-z]{3,9})\s*[-/,]?\s*(\d{4})?", re.IGNORECASE)
    from datetime import date

    out = []
    for i, line in enumerate(lines):
        m = pattern.search(line)
        if not m:
            continue
        word, year = m.group(1).upper(), m.group(2)
        month = next((k + 1 for k, name in enumerate(_MONTHS) if word.startswith(name)), None)
        when = None
        if month and year and 2000 <= int(year) <= date.today().year + 1:
            when = (int(year), month)
        out.append((i, when, f"{word} {year or ''}".strip()))
    return out


def _latest_slip(text: str) -> tuple[str, str | None]:
    """
    SEVERAL MONTHS' SLIPS IN ONE DOCUMENT (2026-12-14, a real hospital PDF: October 2025 to March 2026, two slips a
    page). Read as one text, the net pay of one month was reported with the period of another. Each slip is cut at
    its header (with the letterhead lines just above it) and the latest readable month is read on its own, the way an
    ITR bundle's latest assessment year is. One header, or none: the text is returned unchanged.
    """
    lines = text.split("\n")
    heads = _slip_header_lines(lines)
    dated = [h for h in heads if h[1] is not None]
    if len(heads) < 2 or not dated:
        return text, None
    starts = []
    for i, _when, _p in heads:
        lead = 0
        while lead < 3 and i - lead - 1 >= 0 and lines[i - lead - 1].strip() \
                and not re.search(r"\d", lines[i - lead - 1]):
            lead += 1
        starts.append(i - lead)
    latest = max(range(len(heads)), key=lambda k: heads[k][1] or (0, 0))
    end = starts[latest + 1] if latest + 1 < len(starts) else len(lines)
    segment = "\n".join(lines[starts[latest]:end])
    periods = ", ".join(p for _i, _w, p in heads)
    return segment, (f"This document holds more than one salary slip (periods read: {periods}); the latest, "
                     f"{heads[latest][2]}, was read.")


def _is_bundle(text: str) -> bool:
    """More than one slip: two slip headers, or two net-pay captions (OCR garbles a header: "BALARYFOR7HEMONTH")."""
    if len(_slip_header_lines(text.split("\n"))) >= 2:
        return True
    net = re.compile(r"(?<![A-Za-z])(?:" + "|".join(r"\s*".join(map(re.escape, c.split())) for c in _NET_PAY_CAPTIONS)
                     + r")(?![a-z])", re.IGNORECASE)
    return len(net.findall(text)) >= 2


def _slip_complete(text: str) -> bool:
    """Enough read to stop OCR'ing pages: the employee, the net pay, and net = gross - deductions."""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(text.strip()) < 100 or not _value_after(lines, _EMPLOYEE_NAME_CAPTIONS):
        return False
    gross, ded, net = (_amount_after(lines, c) for c in (_GROSS_CAPTIONS, _DEDUCTIONS_CAPTIONS, _NET_PAY_CAPTIONS))
    return None not in (gross, ded, net) and abs((gross - ded) - net) < Decimal("1.00")


def slip_by_place(path: str, first_read: tuple | None = None, *, most: int | None = None, every: bool = False) -> SalarySlipResult | None:
    """The slip on whichever of the first `most` pages it stands; None when none of them is a slip."""
    return _from_place(path, first_read, time.perf_counter(), most, every=every)


def _from_place(path: str, first_read: tuple | None, started: float, most: int | None = None,
                texts: dict | None = None, every: bool = False) -> SalarySlipResult | None:
    """The slip read by the place of its words (by_place.py), or None: no slip page found, several months on one page,
    or the reader is switched off -- the line reader below then does what it did."""
    from app.agents.salary_slip import by_place

    if not by_place.enabled():
        return None
    try:
        doc = by_place.read_document(path, first_read if ocr_enabled() else None, pictures=ocr_enabled(), most=most, texts=texts, every=every)
    except Exception as exc:  # noqa: BLE001 - the line reader still has its turn
        logger.warning("salary slip not read by place: %s", type(exc).__name__)
        return None
    if doc is None:
        return None
    slip = doc.best
    result = SalarySlipResult(status=SalarySlipStatus.SUCCESS, pages=doc.pages)
    if doc.scanned:
        result.warnings.append("Read by OCR (rapidocr" + (f", {doc.turned} page(s) auto-rotated" if doc.turned else "")
                               + "): check the figures against the slip.")
    if doc.pages > 1:
        others = [s.period for s in sorted(doc.slips + doc.glanced, key=lambda s: s.when or (0, 0)) if s is not slip and s.period and s.period != slip.period]
        result.warnings.append(f"The slip on page {slip.page + 1} of {doc.pages} was read"
                               + (f" (other months in the file: {', '.join(dict.fromkeys(others))})" if others else "") + ".")
    if doc.unread:
        result.warnings.append(f"Page(s) {', '.join(str(n + 1) for n in doc.unread)} not read: a slip was found before them. "
                               "Send all_slips=true to read every slip of the file.")
    if len(doc.slips) > 1:
        result.slips = [SlipRead(page=s.page + 1, pay_period=s.period, employee_name=s.fields.get("name"), gross_earnings=s.money.get("gross"),
                                 total_deductions=s.money.get("deductions"), net_pay=s.money.get("net"), net_pay_reconciles=s.adds_up)
                        for s in sorted(doc.slips, key=lambda s: s.page)]
    result.several_people = by_place.people(doc.slips + doc.glanced) > 1
    if result.several_people:
        result.warnings.append("The slips of this file name more than one person; check which are the applicant's.")
    result.employee_name = slip.fields.get("name")
    result.employee_code = slip.fields.get("code")
    result.designation = slip.fields.get("designation")
    result.date_of_joining = slip.fields.get("joining")
    result.pan_masked = slip.fields.get("pan")
    result.uan_number = slip.fields.get("uan")
    result.pay_period = slip.period
    cells = [c.text for row in by_place.rows_of(slip.cells) for c in row]
    result.employer_name = _find_employer_name([t for t in cells if len(re.sub(r"[^A-Za-z]", "", _COMPANY_SUFFIX_RE.sub("", t))) >= 3])
    result.employer_name = result.employer_name or slip.fields.get("employer")
    if result.employer_name is None:
        named = _value_after(cells, _with((), "employer"))
        result.employer_name = (re.split(r",|\s{2,}", named, maxsplit=1)[0].strip(" :-") or None) if named else None
    if result.employer_name is None:                                 # the file's slips share a letterhead: the one with no letter lost
        result.employer_name = max(filter(None, (by_place.letterhead(s.cells) for s in [slip, *doc.slips])), key=len, default=None)
    result.gross_earnings, result.total_deductions, result.net_pay = (slip.money.get(k) for k in ("gross", "deductions", "net"))
    result.net_pay_reconciles, result.basic_salary = slip.adds_up, slip.basic
    if slip.adds_up is not True:
        # the line reader on the same words: its figures are taken when THEY add up (a layout only it knows)
        lines = [l for l in _unglue(slip.text).split("\n") if l.strip()]
        gross, less, net = (_amount_after(lines, c) for c in (_with(_GROSS_CAPTIONS, "gross"), _with(_DEDUCTIONS_CAPTIONS, "deductions"), _NET_PAY_CAPTIONS))
        if None not in (gross, less, net) and net >= 500 and abs(gross - less - net) < Decimal("1.00"):
            result.gross_earnings, result.total_deductions, result.net_pay, result.net_pay_reconciles = gross, less, net, True
    # a later month whose figures do not add up: an older slip that does must not speak for it (a person looks)
    later = [s for s in doc.slips if s.adds_up is False and slip.when and (s.when or (0, 0)) > slip.when]
    if later and result.net_pay_reconciles:
        result.net_pay_reconciles = None
        result.warnings.append(f"The later slip of {later[0].period} (page {later[0].page + 1}) does not add up; check it.")
    return _finish(result, started)


def extract_salary_slip(path: str, first_page: str | None = None, first_read: tuple | None = None,
                        every: bool = False) -> SalarySlipResult:
    """Read a salary slip's identity, period and pay figures. `first_page`: the scan probe's own OCR of page 1
    (financial agent) -- used when it already reads a COMPLETE slip (name, and net = gross - deductions), so the page
    is not OCR'd a second time (2026-12-09); otherwise the slip is OCR'd as before. `first_read`: the same page's words
    and picture, for the reader by place (2026-12-25)."""
    started = time.perf_counter()

    if not Path(path).exists():
        return SalarySlipResult(status=SalarySlipStatus.FAILED, errors=[f"File not found: {path}"])

    texts: dict[int, tuple[str, dict]] = {}              # pages the reader by place has read already
    placed = _from_place(path, first_read, started, texts=texts, every=every)
    if placed is not None:
        return placed

    from app.agents.document_agent import scan_text

    text, pages, ocr_note = "", 0, None
    if not scan_text.is_image(path):
        try:
            from pypdf import PdfReader

            reader = PdfReader(path)
            pages = len(reader.pages)
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            # not readable as a PDF text layer -- the scan path below may still read it
            logger.warning("Could not read salary slip text layer: %s", exc)

    # A SCANNED OR PHOTOGRAPHED SLIP IS OCR'D INTO THE SAME PARSER (scan_text.py).
    # Measured: 0/7 fields from a real slip as an image before this path existed.
    # Whatever OCR reads still has to pass the parser's own checks -- net pay must
    # equal gross minus deductions -- or the slip is PARTIAL, never a quiet PASS.
    from app.services.doc_feature_flags import enabled as _flag

    if not _flag("SALARY_SLIP_REUSE_PROBE_OCR_ENABLED"):
        first_page = None
    page_count = _page_count(path)
    bundle_first = bool(first_page) and _is_bundle(_unglue(first_page)) and page_count > 1
    if len(text.strip()) < 100 and first_page and not bundle_first and _slip_complete(_unglue(first_page)):
        text = _unglue(first_page)
        pages = pages or 1
        ocr_note = "Read by OCR (the classifier's first-page read): check the figures against the slip."
    if len(text.strip()) < 100 and ocr_enabled():
        # PAGE BY PAGE, STOPPING EARLY (2026-11-12): a slip is one page; a scan of three months' slips was OCR'd in
        # full for the first month's figures. The next page is read only while the name / net pay are missing or the
        # net pay does not reconcile (config financial_documents.yaml scan_ocr.SALARY_SLIP.early_stop).
        # A BUNDLE (several months' slips, 2026-12-14): once page one shows more than one slip, the LAST page is read
        # next -- the latest month is usually there -- and the reading stops (_latest_slip picks the latest month).
        early = bool(scan_text._scan_config("SALARY_SLIP").get("early_stop", False))
        page_texts, engine, rotated = [], "rapidocr", 0
        if bundle_first:
            page_texts.append(first_page)
            order = [page_count - 1]
        else:
            order = list(range(max_ocr_pages()))
        index = 0
        while index < len(order):
            wanted = order[index]
            index += 1
            for page_text, info in ([texts[wanted]] if wanted in texts else scan_text.iter_scanned_pages(
                    path, document_type="SALARY_SLIP", max_pages=1, pages=[wanted])):
                page_texts.append(page_text)
                engine = info.get("engine", engine)
                rotated += bool(info.get("rotated"))
            joined = _unglue("\n".join(page_texts))
            if len(page_texts) == 1 and _is_bundle(joined) and page_count > 2:
                order = [page_count - 1]
                index = 0
                continue
            if early and not _is_bundle(joined) and _slip_complete(joined):
                break
            if _is_bundle(joined) and len(page_texts) >= 2:
                break
        if len("".join(page_texts).strip()) >= 100:
            text = _unglue("\n".join(page_texts))
            pages = pages or len(page_texts)
            ocr_note = (f"Read by OCR ({engine}"
                        + (f", {rotated} page(s) auto-rotated" if rotated else "")
                        + "): check the figures against the slip.")

    if len(text.strip()) < 100:
        return SalarySlipResult(
            status=SalarySlipStatus.UNSUPPORTED,
            pages=pages,
            warnings=[
                "No usable text could be read from this slip, from its text layer or "
                "by OCR. Upload a clearer scan or the original PDF."
            ],
            processing_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    text, bundle_note = _latest_slip(text)
    lines = [l for l in text.split("\n") if l.strip()]
    result = SalarySlipResult(status=SalarySlipStatus.SUCCESS, pages=pages)
    if ocr_note:
        result.warnings.append(ocr_note)
    if bundle_note:
        result.warnings.append(bundle_note)

    result.employer_name = _find_employer_name(lines)
    if result.employer_name is None:
        # a contractor's wage slip names its employer under a caption, without "Ltd" (config salary_captions.employer)
        named = _value_after(lines, _with((), "employer"))
        if named:
            result.employer_name = re.split(r",|\s{2,}", named, maxsplit=1)[0].strip(" :-") or None

    month_match = _MONTH_RE.search(text)
    if month_match:
        result.pay_period = f"{month_match.group(1).upper()} {month_match.group(2)}"
    else:
        # OCR glues a caption line's words ("PAYSLIPFORTHEMONTHOFMAY2026")
        glued = _GLUED_MONTH_RE.search(re.sub(r"\s+", "", text).upper())
        if glued:
            result.pay_period = f"{glued.group(1)} {glued.group(2)}"
        else:
            # a two-digit year, ONLY right after a "Month" caption ("Month:JAN26", real FORM XIX wage slip)
            short = _CAPTIONED_SHORT_MONTH_RE.search(text)
            if short:
                result.pay_period = f"{short.group(1).upper()} 20{short.group(2)}"

    result.employee_name = _value_after(lines, _EMPLOYEE_NAME_CAPTIONS) or _value_line_start(
        lines, _with((), "employee_name_line_start"))
    result.employee_code = _value_after(lines, _EMPLOYEE_CODE_CAPTIONS)
    result.designation = _value_after(lines, _DESIGNATION_CAPTIONS)
    result.date_of_joining = _value_after(lines, _DOJ_CAPTIONS)
    result.pan_masked = _value_after(lines, _PAN_CAPTIONS)
    result.uan_number = _value_after(lines, _UAN_CAPTIONS)

    result.gross_earnings = _amount_after(lines, _with(_GROSS_CAPTIONS, "gross"))
    result.total_deductions = _amount_after(lines, _with(_DEDUCTIONS_CAPTIONS, "deductions"))
    result.net_pay = _amount_after(lines, _NET_PAY_CAPTIONS)
    result.basic_salary = _amount_after(lines, _BASIC_CAPTIONS)

    return _finish(result, started, lines)


def _finish(result: SalarySlipResult, started: float, lines: list[str] | None = None) -> SalarySlipResult:
    """What follows from the figures: the allowances, the one check, the confidence and the status."""
    # The rest of the earnings, where both figures were read and the
    # subtraction makes sense. A basic line larger than the printed total
    # means one of the two was misread, and reporting a negative
    # allowance would publish that error as a figure.
    if (result.gross_earnings is not None
            and result.basic_salary is not None
            and result.gross_earnings >= result.basic_salary):
        result.allowances = result.gross_earnings - result.basic_salary

    # The one check a fabricated or misread slip cannot survive: net pay must
    # equal gross earnings minus deductions. Mirrors balance reconciliation
    # on a bank statement -- the arithmetic is the evidence, not the
    # presence of the fields.
    if (
        lines is not None                       # read by place: the check was made there, on every reading
        and result.gross_earnings is not None
        and result.total_deductions is not None
        and result.net_pay is not None
    ):
        expected = result.gross_earnings - result.total_deductions
        result.net_pay_reconciles = abs(expected - result.net_pay) < Decimal("1.00")
        if not result.net_pay_reconciles:
            # a PRINTED rounding ("PAISE ADJ 1.56": 61,888 - 29,079.56 + 1.56 = 32,810) -- read, never assumed
            adjustment = _amount_after(lines, _with((), "rounding_adjustment"))
            if adjustment is not None and adjustment < Decimal("100") and \
                    abs(expected + adjustment - result.net_pay) < Decimal("1.00"):
                result.net_pay_reconciles = True
                result.warnings.append(f"Net pay includes the printed rounding adjustment of {adjustment}.")

    present = sum(
        1 for v in (
            result.employer_name, result.employee_name, result.pay_period,
            result.gross_earnings, result.net_pay,
        ) if v is not None
    )
    result.confidence = round(present / 5, 4)

    required_missing = [
        n for n, v in (
            ("employee_name", result.employee_name),
            ("net_pay", result.net_pay),
        ) if v is None
    ]
    if required_missing:
        result.status = SalarySlipStatus.PARTIAL
        result.warnings.append(f"Required field(s) not found: {', '.join(required_missing)}")
    elif result.net_pay_reconciles is False:
        result.status = SalarySlipStatus.PARTIAL
        result.warnings.append(
            "Net pay does not equal gross earnings minus deductions; "
            "treat the figures as unverified"
        )

    result.processing_ms = round((time.perf_counter() - started) * 1000, 2)
    return result


__all__ = ["extract_salary_slip"]
