"""
ITR extraction.

Every ITR form -- ITR-1 through ITR-7 -- produces the SAME acknowledgement
(ITR-V) when filed. Rather than writing seven form-specific parsers, this
reads that common acknowledgement and records which form produced it. That is
both less code and more robust: a new form revision changes the return
schedules, not the acknowledgement layout.

OCR is used only when the PDF carries no text layer. An e-filed ITR-V is
always a digital PDF, so the fast path is the normal one.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.agents.itr.schemas import ITRResult, ITRStatus

logger = logging.getLogger(__name__)

MIN_CHARS_FOR_DIGITAL = 300

# The acknowledgement prints a caption and its value on separate lines, so a
# field is located by its caption and read from what follows.
_PAN_RE = re.compile(r"\b([A-Z]{3}[ABCFGHLJPTKE][A-Z]\d{4}[A-Z])\b")
_FORM_RE = re.compile(r"\bITR[-\s]?([1-7])\b", re.IGNORECASE)
_AY_RE = re.compile(r"\b(20\d{2}\s*-\s*\d{2})\b")
# 2026-12-21: the year under its own caption first ("Previous Year 2024-25 ... Assessment Year 2025-26" gave the
# previous year; a date "2025-07-31" gave "2025-07")
_AY_CAPTION_RE = re.compile(r"Assessment\s*Year\s*:?\s*\n?\s*(20\d{2})\s*-\s*(\d{4}|\d{2})(?!\d)", re.IGNORECASE)


def _assessment_year(text: str) -> str | None:
    """The year under "Assessment Year", else the first REAL assessment-year shape (2025-26: the second part is the
    next year) -- never a date or any 20xx-xx."""
    for found in _AY_CAPTION_RE.finditer(text):
        start, end = int(found.group(1)), int(found.group(2)[-2:])          # "2023-2024" -> 2023-24
        if (start + 1) % 100 == end:
            return f"{start}-{end:02d}"
    for m in _AY_RE.finditer(text):
        ay = re.sub(r"\s", "", m.group(1))
        start, end = ay.split("-")
        if (int(start) + 1) % 100 == int(end):
            return ay
    return None


def _latest_assessment_year(today=None) -> str:
    """The latest assessment year a return can be filed for today (FY April-March; AY = FY + 1)."""
    import datetime as _dt

    d = today or _dt.date.today()
    y = d.year if d.month >= 4 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"
_ACK_RE = re.compile(r"Acknowledgement\s*Number\s*:?\s*(\d{9,20})", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(\d{1,2}[-/][A-Za-z]{3}[-/]\d{4}|\d{1,2}[-/]\d{1,2}[-/]\d{4})\b")

_AMOUNT_RE = re.compile(r"^-?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?$|^-?\d+(?:\.\d{1,2})?$")


def _parse_amount(text: str) -> Decimal | None:
    value = (text or "").strip().replace(" ", "")
    # a sign printed as a marker in front ("(-) 12,345" is a refund): config itr.negative_markers / positive_markers
    for marker, sign in [(m, "-") for m in _itr_config().get("negative_markers") or []] + \
                        [(m, "") for m in _itr_config().get("positive_markers") or []]:
        marker = str(marker).replace(" ", "")
        if marker and value.startswith(marker) and len(value) > len(marker):
            value = sign + value[len(marker):]
            break
    if not value or not _AMOUNT_RE.match(value):
        return None
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None


def _date_in_acknowledgement(number: str | None) -> "datetime.date | None":
    """A 15-digit acknowledgement number ends in its filing date, DDMMYY (2026-12-23: the printed date on 48 of 48 real
    returns that carry both)."""
    if not number or len(number) != 15:
        return None
    try:
        found = datetime.strptime(number[-6:], "%d%m%y").date()
    except ValueError:
        return None
    return found if found <= datetime.now().date() else None


def _only_acknowledgement(text: str) -> str | None:
    """The acknowledgement number of a scan whose number stands off its caption's line: the one 15-digit number on the
    page that ends in a date. Two different ones say nothing."""
    if not _ACK_CAPTION.search(text):
        return None
    numbers = {n for n in re.findall(r"(?<!\d)\d{15}(?!\d)", text) if _date_in_acknowledgement(n)}
    return numbers.pop() if len(numbers) == 1 else None


def _parse_date(text: str) -> "datetime.date | None":
    raw = (text or "").strip()
    for fmt in ("%d-%b-%Y", "%d/%b/%Y", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def _value_after(lines: list[str], caption: str, within: int = 4) -> str | None:
    """
    The value printed beneath a caption.

    The acknowledgement is a two-column form flattened into text, so a
    caption's value is on one of the next few lines rather than the same one.
    Blank lines and the row numbers that label each figure are skipped.
    """
    target = caption.lower()
    for index, line in enumerate(lines):
        if target not in line.lower():
            continue
        for offset in range(1, within + 1):
            if index + offset >= len(lines):
                break
            candidate = lines[index + offset].strip()
            if not candidate:
                continue
            # Row numbers ("1", "2a") label the figure, they are not the value.
            if re.fullmatch(r"\d{1,2}[A-Za-z]?", candidate):
                continue
            return candidate
    return None


# Row labels on the acknowledgement run from 1 to about 17 and are printed
# immediately before each figure. They parse as perfectly good numbers, so
# taking the first amount after a caption returned the row label rather than
# the value -- "Net tax payable" came back as 4.
_MAX_ROW_LABEL = 30


def _amount_after(lines: list[str], caption: str, within: int = 6) -> Decimal | None:
    """
    The value beneath a caption, skipping the row label that precedes it.

    Both the label and the value are bare numbers, so they are told apart by
    shape: a label is a small plain integer with no grouping, and it is
    followed by another number. When only one number follows the caption, it
    is the value.
    """
    target = caption.lower()
    for index, line in enumerate(lines):
        if target not in line.lower():
            continue

        found: list[tuple[Decimal, str]] = []
        for offset in range(1, within + 1):
            if index + offset >= len(lines):
                break
            raw = lines[index + offset].strip()
            amount = _parse_amount(raw)
            if amount is not None:
                found.append((amount, raw))
            if len(found) >= 2:
                break

        if not found:
            continue
        if len(found) == 1:
            return found[0][0]

        first_value, first_raw = found[0]
        looks_like_row_label = (
            "," not in first_raw
            and "." not in first_raw
            and 0 < first_value <= _MAX_ROW_LABEL
        )
        return found[1][0] if looks_like_row_label else first_value
    return None


def _multiline_value(lines: list[str], caption: str, stop_at: tuple[str, ...]) -> str | None:
    """Collect the lines under a caption until the next known caption."""
    target = caption.lower()
    for index, line in enumerate(lines):
        if target != line.strip().lower():
            continue
        collected: list[str] = []
        for follow in lines[index + 1:]:
            stripped = follow.strip()
            if not stripped:
                continue
            if any(stripped.lower().startswith(s.lower()) for s in stop_at):
                break
            collected.append(stripped)
            if len(collected) >= 10:
                break
        joined = " ".join(collected)
        joined = re.sub(r"\s*,\s*", ", ", joined)
        return re.sub(r"\s{2,}", " ", joined).strip(" ,-") or None
    return None


def _page_texts(path: str) -> list[str]:
    """
    Every page's text layer. READ ONCE PER FILE (2026-12-14): one request read the same 10-page bundle's text 4-5
    times (classifier, title check, extractor, other-PANs check) at ~2 s a page -- ~25 s before any OCR. Cached on
    (path, size, modified time), so a changed file is read again; a copy is returned.
    """
    try:
        stat = os.stat(path)
        key = (str(path), stat.st_size, stat.st_mtime_ns)
    except OSError:
        key = None
    return list(_page_texts_cached(key, path)) if key else list(_read_page_texts(path))


@lru_cache(maxsize=8)
def _page_texts_cached(key: tuple, path: str) -> tuple[str, ...]:
    return _read_page_texts(path)


def _read_page_texts(path: str) -> tuple[str, ...]:
    from pypdf import PdfReader

    try:
        return tuple((page.extract_text() or "") for page in PdfReader(path).pages)
    except Exception as exc:
        logger.warning("Could not read ITR PDF: %s", exc)
        return ()


def _ocr_texts(path: str, pages: int | None = None) -> list[str]:
    """OCR fallback for a scanned acknowledgement. `pages`: read only this many (the classifier's first-page look)."""
    try:
        from pdf2image import convert_from_path

        from app.agents.document_agent import preprocess as PP
        from app.agents.document_agent.ocr import get_engine
    except ImportError as exc:
        logger.debug("ITR OCR unavailable: %s", exc)
        return []

    # A PHOTOGRAPHED / SCANNED ITR UPLOADED AS AN IMAGE is read as that image:
    # rasterising it as a PDF produced nothing, and every image ITR read as
    # "unreadable" (real samples ITR.jpeg, ITR_2.jpeg).
    if Path(path).suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"):
        try:
            from PIL import Image

            images = [Image.open(path)]
        except Exception as exc:
            logger.warning("Could not open ITR image: %s", exc)
            return []
    else:
        try:
            # ONLY THE PAGES THAT WILL BE READ (2026-11-02, audit G7): every page was rendered at 200 DPI and all but
            # max_ocr_pages() thrown away -- time and memory spent on a long scan for nothing
            images = convert_from_path(path, dpi=200, first_page=1, last_page=max(1, pages or max_ocr_pages()))
        except Exception as exc:
            logger.warning("Could not rasterise ITR PDF: %s", exc)
            return []

    engine = get_engine()
    out: list[str] = []
    for image in images[: (pages or max_ocr_pages())]:
        try:
            tokens, _ = engine.read_array(PP.to_array(PP.standard(image.convert("RGB"))))
        except Exception as exc:
            logger.warning("ITR OCR failed on a page: %s", exc)
            out.append("")
            continue
        ordered = sorted(tokens, key=lambda t: (t.cy, t.x0))
        lines: list[list] = [[ordered[0]]] if ordered else []
        for token in ordered[1:]:
            last = lines[-1][-1]
            if abs(token.cy - last.cy) <= max(6.0, last.height * 0.6):
                lines[-1].append(token)
            else:
                lines.append([token])
        out.append("\n".join(
            " ".join(t.text for t in sorted(line, key=lambda x: x.x0))
            for line in lines
        ))
    return out


def max_ocr_pages() -> int:
    raw = (os.getenv("ITR_MAX_OCR_PAGES") or "").strip()
    try:
        return int(raw) if raw else 3
    except ValueError:
        return 3


def ocr_enabled() -> bool:
    return (os.getenv("ITR_OCR_ENABLED", "true") or "true").lower() == "true"


#: field -> the caption it is read under (the evidence: where on the acknowledgement a value came from)
_CAPTIONS = {
    "acknowledgement_number": "Acknowledgement Number", "assessment_year": "Assessment Year",
    "pan": "PAN", "name": "Name", "total_income": "Total Income", "net_tax_payable": "Net tax payable",
    "total_tax_and_interest_payable": "Total tax, interest and Fee payable", "taxes_paid": "Taxes Paid",
    "tax_payable_or_refundable": "Tax Payable /(-) Refundable",
}


def _evidence(result: ITRResult, texts: list[str], source: str) -> None:
    """For each field read: the page its caption is on and how the page was read. Never a value of a PAN."""
    method = "OCR" if source == "SCANNED" else "TEXT_LAYER"
    for field, caption in _CAPTIONS.items():
        if getattr(result, field, None) is None:
            continue
        page = next((i for i, t in enumerate(texts, start=1) if caption.lower() in t.lower()), None)
        result.evidence[field] = {"page": page, "method": method, "caption": caption}


@lru_cache(maxsize=1)
def _itr_config() -> dict:
    import yaml

    path = Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("itr") or {}


def _tolerance() -> Decimal:
    return Decimal(str(_itr_config().get("reconciliation_tolerance_rupees")))


def _reconcile(result: ITRResult) -> None:
    """(total tax, interest and fee payable) - (taxes paid) = (tax payable / (-) refundable), within the configured
    tolerance. A mismatch is a misread or an inconsistent document: PARTIAL (a person reviews), the values kept."""
    payable, paid, net = (result.total_tax_and_interest_payable, result.taxes_paid,
                          result.tax_payable_or_refundable)
    if payable is None or paid is None or net is None:
        result.reconciliation = "INCOMPLETE" if any(v is not None for v in (payable, paid, net)) else "NOT_ATTEMPTED"
        # 2026-12-21: figures not read are not figures that agree -- a person reviews (it stayed SUCCESS and the loan
        # file marked the return verified with no tax figures read; real itr_18 / itr_25)
        result.status = ITRStatus.PARTIAL
        result.warnings.append("The tax figures could not all be read; they could not be checked against each other.")
        return
    diff = abs((payable - paid) - net)
    rounding = Decimal(str(_itr_config().get("payable_rounding_rupees") or 0))
    rounded = rounding > 0 and net % rounding == 0 and diff <= rounding / 2      # s.288B rounding of the printed amount
    if diff <= _tolerance() or rounded:
        result.reconciliation = "RECONCILED"
        return
    result.reconciliation = "MISMATCH"
    result.status = ITRStatus.PARTIAL
    result.warnings.append("The acknowledgement's figures do not add up (tax payable - taxes paid differs from the "
                           "payable / refundable amount): review the document; nothing was corrected.")


def _barcode_pan(text: str, acknowledgement: str | None) -> str | None:
    """
    The PAN printed a second time, under the ITR-V's barcode: PAN + 2 digits + acknowledgement number + a hash
    (2026-12-23: on 31 of 31 real verified returns it is the return's own PAN and number). Only when it carries THIS
    acknowledgement's number.
    """
    if not acknowledgement:
        return None
    flat = re.sub(r"[ \t]", "", text)
    for m in re.finditer(r"([A-Za-z]{5}\d{4}[A-Za-z])\d{2}" + re.escape(acknowledgement), flat):
        pan = m.group(1).upper()
        if _PAN_RE.fullmatch(pan):
            return pan
    return None


def _own_pan(text: str, acknowledgement: str | None, scan: bool) -> str | None:
    """
    WHOSE RETURN IT IS. The first PAN anywhere was taken: when OCR lost the PAN row's last letter that was another
    person's (2026-12-23, a real return answered with a stranger's PAN). In order: the PAN row; the barcode line, when
    the row's first nine characters or another print of the same PAN confirm it; any PAN but the verifier's
    ("having PAN ..." may be a partner or a parent). On a scan a row and a barcode that disagree give None: read again.
    """
    core = _PAN_RE.pattern.strip("\\b")
    row = re.search(r"(?m)^\W*PAN\s*[:\-]?\s*" + core + r"\b", text)
    bar = _barcode_pan(text, acknowledgement) if scan else None
    if row:
        return None if bar and bar != row.group(1) else row.group(1)
    if bar and (re.search(r"PAN\W{0,3}" + bar[:9], re.sub(r"[ \t]", "", text)) or re.search(rf"\b{bar}\b", text)):
        return bar
    for found in _PAN_RE.finditer(text):
        if not scan or not re.search(r"having\s*PAN\s*$", text[:found.start()], re.IGNORECASE):
            return found.group(1)
    return None


def _placed(texts: list[str]) -> dict[str, Decimal | None]:
    """The figures by where they stand, when one of the pages is an acknowledgement read by OCR."""
    from app.agents.itr.place import by_place

    pages = [t for t in texts if getattr(t, "tokens", None) and _ACK_CAPTION.search(t)]
    return by_place(pages[0].tokens) if len(pages) == 1 else {}


def _name_beside(texts: list[str]) -> str | None:
    """The name printed beside its caption. By lines alone, a name standing a little above "Name" was passed over and
    the address under it was answered (2026-12-23, a real photo)."""
    from app.agents.itr.figures import name_inline
    from app.agents.itr.place import beside

    pages = [t for t in texts if getattr(t, "tokens", None) and _ACK_CAPTION.search(t)]
    return name_inline(["Name " + (beside(pages[0].tokens, "Name") or "")]) if len(pages) == 1 else None


def _verifier_with_pan(text: str, pan: str | None) -> str | None:
    """"... and verified by RAVI SHAH having PAN ABCDE1234F": the holder, when that PAN is the return's own. OCR often
    prints the words of this line joined."""
    m = re.search(r"veri(?:fi|\ufb01)ed\s*by\W*([A-Z][A-Z .]{2,60}?)\s*having\s*PAN\W*([A-Z]{5}\d{4}[A-Z])", text, re.IGNORECASE)
    if not m or not pan or m.group(2).upper() != pan:
        return None
    return re.sub(r"\s+", " ", m.group(1)).strip(" .").upper()


def _parse(texts: list[str], source: str, pages: int) -> ITRResult:
    """Every field from the page texts. The text-layer readings come first; the OCR-shaped readings
    (app/agents/itr/figures.py) are added as candidates and the acknowledgement's arithmetic picks among them."""
    from app.agents.itr import figures as FG

    joined = "\n".join(texts)
    lines = [l for l in joined.split("\n")]
    result = ITRResult(status=ITRStatus.SUCCESS, source_kind=source, pages=pages)

    ack = _ACK_RE.search(joined)
    result.acknowledgement_number = ack.group(1) if ack else _only_acknowledgement(joined) if source == "SCANNED" else None

    # the form under "Form Number", not the first ITR-n of the header's list of forms (it always said ITR-1)
    form = FG.form_number(joined) or None
    if not form and source != "SCANNED":               # on a scan that list is no answer: 3 real ITR-4 said ITR-1
        found = _FORM_RE.search(joined)
        form = f"ITR-{found.group(1)}" if found else None
    result.form_number = form

    result.assessment_year = _assessment_year(joined)

    # "fling" (OCR); "Date offiling" (OCR glued the words, 2026-12-14: 2 of 3 pages of a real bundle)
    # "fillng" (OCR, real scan) too: f + 1-4 letters + "ng"
    filing = re.search(r"Date\s*of\s*f\w{1,4}ng\s*:?\s*([0-9A-Za-z/-]+)", joined, re.IGNORECASE)
    result.filing_date = ((_parse_date(filing.group(1)) if filing else None)
                          or _date_in_acknowledgement(result.acknowledgement_number))

    result.pan = _own_pan(joined, result.acknowledgement_number, source == "SCANNED")

    name = (_name_beside(texts) or _verifier_with_pan(joined, result.pan)) if source == "SCANNED" else None
    name = name or _multiline_value(lines, "Name", stop_at=("Address", "Status", "PAN")) or FG.name_inline(lines)
    # "verified" as OCR / a plain text layer prints it, and "veriﬁed" with the PDF ligature (only the ligature
    # matched before 2026-11-12: a scanned acknowledgement's verifier was never read)
    verified = re.search(r"and\s+veri(?:fi|ﬁ)ed\s+by\s*\n?\s*([A-Z][A-Z\s]{2,60})", joined)
    # 2026-12-21: the name ends before "HAVING PAN ..." (it ran on into the PAN) and at the line's end
    by = re.split(r"\s+(?:HAVING|PAN|IN\s+THE\s+CAPACITY)\b", verified.group(1), flags=re.IGNORECASE)[0] if verified else None
    result.verified_by = re.sub(r"\s+", " ", by).strip() or None if by else None
    if not name and result.verified_by and result.pan:
        # the verifier is the assessee when the verification line carries the return's own PAN
        own = re.search(r"veri(?:fi|ﬁ)ed\s+by[\s\S]{0,80}?having\s+PAN\s+([A-Z0-9]{10})", joined)
        if own and own.group(1) == result.pan:
            name = re.sub(r"\s+(having|PAN)\b.*$", "", result.verified_by)
    if name and result.verified_by and " " in result.verified_by.strip():
        # OCR drops a space in the name ("KAVITANAIR"); the verification line, carrying the same name, keeps it
        spaced = re.sub(r"\s+(having|PAN)\b.*$", "", result.verified_by).strip()
        if (re.sub(r"\s", "", spaced).upper() == re.sub(r"\s", "", name).upper()
                and spaced.count(" ") > name.strip().count(" ")):
            name = spaced
    if name:
        result.name = re.sub(r"\s+", " ", name).upper()
        from app.agents.document_agent.normalize import name_key

        result.name_match_key = name_key(result.name)

    result.address = _multiline_value(
        lines, "Address", stop_at=("Status", "Form Number", "Filed u/s")
    )
    header = FG.inline_header(joined) if source == "SCANNED" else {}
    result.status_of_taxpayer = header.get("status_of_taxpayer") if header else _value_after(lines, "Status")
    result.filed_under_section = header.get("filed_under_section") if header else _value_after(lines, "Filed u/s")

    old = {
        "total_income": _amount_after(lines, "Total Income"),
        "net_tax_payable": _amount_after(lines, "Net tax payable"),
        "total_tax_and_interest_payable": _amount_after(lines, "Total tax, interest and Fee payable"),
        "taxes_paid": _amount_after(lines, "Taxes Paid"),
        "tax_payable_or_refundable": _amount_after(lines, "Tax Payable /(-) Refundable"),
    }
    new = FG.read_figures(joined, scan=source == "SCANNED")
    placed = _placed(texts) if source == "SCANNED" else {}
    # ON A SCAN THE ROW-AWARE READING COMES FIRST (2026-12-14, real scans): OCR prints "Total Income 1A 7,03,560" on
    # one line; the caption-then-next-lines reader skipped that line and took a number six lines down -- 7,03,560 was
    # reported as 3,700 (Taxes Paid), 6,99,070 as 5,000 and 4,72,050 as 0, each with a PASS. A text layer keeps its order.
    first, second = (new, old) if source == "SCANNED" else (old, new)
    if source == "SCANNED":
        # ... and on a scan its lone small number is a ROW LABEL ("Total Income" -> 5, a real photo), never a figure
        old = {f: (None if v is not None and 0 < v <= _MAX_ROW_LABEL else v) for f, v in old.items()}
        second = old
        # 2026-12-23: nor when the arithmetic would hold with it -- rows 6 and 7 differ by a rupee (app/agents/itr/place)
        first = {f: ([None] if v and v[0] is None else v) for f, v in new.items()}

    def _as_list(reading, field):
        value = reading.get(field)
        return list(value) if isinstance(value, list) else ([value] if value is not None else [])

    candidates = {f: list(dict.fromkeys(_as_list(first, f) + _as_list(second, f))) for f in FG.FIGURES}
    if "total_income" in candidates and _as_list(new, "total_income"):
        # 2026-12-21: on a text layer the caption reader matched "Gross Total Income" / "Total income as per earlier
        # return" (a substring); the rule reader honours itr_captions' exclusions -- it leads for total income
        candidates["total_income"] = list(dict.fromkeys(_as_list(new, "total_income") + candidates["total_income"]))
    # where the amount stands on the page decides, for every row that was found there
    candidates.update({f: [placed[f]] for f in FG.FIGURES if f in placed})
    net = placed.get("tax_payable_or_refundable")
    if net:                                            # a "(-)" OCR lost: only the arithmetic can give it back
        candidates["tax_payable_or_refundable"] = [net, -net]
    candidates = {f: v for f, v in candidates.items() if v}
    rounding = Decimal(str(_itr_config().get("payable_rounding_rupees") or 0))
    chosen = FG.choose(candidates, _tolerance(), rounding)
    for field in FG.FIGURES:
        setattr(result, field, chosen.get(field))
    zero = FG.lost_zero({**new, **{f: [v] for f, v in placed.items()}}, chosen, _tolerance()) if source == "SCANNED" else None
    if zero:
        setattr(result, zero, Decimal("0"))

    result.current_year_business_loss = (placed["current_year_business_loss"] if "current_year_business_loss" in placed
                                         else FG.read_row(joined, "current_year_business_loss", scan=True)
                                         if source == "SCANNED" else _amount_after(lines, "Current Year business loss"))
    result.book_profit_mat = _amount_after(lines, "Book Profit under MAT")

    mode = re.search(r"generated\s+through\s*\n?\s*([A-Za-z\s]{3,40})mode", joined)
    result.verification_mode = mode.group(1).strip() if mode else None

    _evidence(result, texts, source)
    if zero and zero in result.evidence:
        result.evidence[zero]["read_as"] = "blank cell; 0 by the return's own arithmetic"
    _reconcile(result)
    return result


def _complete(result: ITRResult) -> bool:
    """Enough read to stop OCR'ing pages: who, which year, the income, and figures that add up."""
    return bool(result.pan and result.assessment_year and result.name and result.total_income is not None
                and result.reconciliation == "RECONCILED")


def _filled(result: ITRResult) -> int:
    return sum(1 for f in ("acknowledgement_number", "assessment_year", "pan", "name", "total_income",
                           "taxes_paid", "tax_payable_or_refundable") if getattr(result, f) is not None)


def _held(result: ITRResult) -> tuple:
    """What a read says, to tell whether a further page changed it."""
    from app.agents.itr import figures as FG

    return tuple(getattr(result, f) for f in ("acknowledgement_number", "pan", "assessment_year", "name", *FG.FIGURES))


def _second_look(result: ITRResult, texts: list[str], seen: dict[str, Any], pages: int) -> ITRResult:
    """
    The chosen acknowledgement read AGAIN, larger, when the first read left something open (_larger_look); else, or when
    that settles nothing, the first read stands.
    """
    cfg = _itr_config().get("second_look") or {}
    if not cfg.get("enabled", False) or _complete(result):
        return result
    from app.agents.document_agent import scan_text

    ack = [t for t in texts if _ACK_CAPTION.search(t)] or texts
    page = next((t for t in ack if t in seen and _parse([t], "SCANNED", pages).acknowledgement_number
                 == result.acknowledgement_number), None)
    if page is None:
        return result
    return _larger_look(result, seen[page], pages, cfg)


def _name_with_spaces(result: ITRResult, seen: dict[str, Any]) -> ITRResult:
    """The holder's name as separate words again, when the page read joined them."""
    from app.agents.document_agent import scan_text
    from app.agents.document_agent.normalize import name_key

    page = next((t for t in seen if result.acknowledgement_number and result.acknowledgement_number in t.replace(" ", "")), None)
    if not result.name or page is None:
        return result
    try:
        name = scan_text.spaced_again(seen[page], getattr(page, "tokens", None), result.name)
    except Exception as exc:  # noqa: BLE001 - the name as read stands
        logger.debug("ITR name line read failed: %s", exc)
        return result
    if name != result.name:
        result.name, result.name_match_key = name, name_key(name)
    return result


def _larger_look(result: ITRResult, image: Any, pages: int, cfg: dict) -> ITRResult:
    """
    The whole page read at larger sizes (second_look.page_sides), for what is still open after that. A larger read is
    taken only when it is complete and agrees with the first on every one of PAN / year / acknowledgement number the
    first one read. A PAN the first read did not see must be read alike at two sizes or stand under the barcode too.
    """
    from app.agents.document_agent import scan_text

    reads: list[tuple[str, ITRResult]] = []
    for side in cfg.get("page_sides") or []:
        try:
            text = scan_text.larger_text(image, int(side))
        except Exception as exc:  # noqa: BLE001 - the first read stands
            logger.debug("ITR larger read failed: %s", exc)
            break
        if not text:
            continue
        reads.append((text, _parse([text], "SCANNED", pages)))
        for seen_text, again in reads:
            agrees = all(not getattr(result, f) or getattr(result, f) == getattr(again, f)
                         for f in ("pan", "assessment_year", "acknowledgement_number"))
            sure = (bool(result.pan) or sum(1 for _, r in reads if r.pan and r.pan == again.pan) >= 2
                    or bool(again.pan and _barcode_pan(seen_text, again.acknowledgement_number) == again.pan))
            if _complete(again) and again.acknowledgement_number and agrees and sure:
                again.warnings.append("The page was read a second time at a larger size.")
                return again
    return result


def _reread_as_scan(result: ITRResult, path: str, texts: list[str], pages: int) -> ITRResult:
    """
    A TEXT LAYER THAT CANNOT BE TRUSTED (2026-12-23: scanner software's own bad OCR, or amounts drawn as pictures): the
    acknowledgement page is read as the picture it is. Taken only when that read is complete and does not contradict
    the text layer about whose return it is.
    """
    cfg = _itr_config().get("second_look") or {}
    if not cfg.get("enabled", False) or not ocr_enabled() or _complete(result):
        return result
    wanted = [i for i, t in enumerate(texts) if _ACK_CAPTION.search(t or "")
              and _parse([t], "DIGITAL", pages).assessment_year == result.assessment_year][:1]
    if not wanted:
        return result
    from app.agents.document_agent import scan_text

    seen: dict[str, Any] = {}
    for text, info in scan_text.iter_scanned_pages(path, document_type="ITR", max_pages=1, pages=wanted):
        seen[text] = info.get("image")
    if not any(t.strip() for t in seen):
        return result
    again = _second_look(_best_acknowledgement(list(seen), "SCANNED", pages), list(seen), seen, pages)
    same = all(not getattr(result, f) or getattr(result, f) == getattr(again, f) for f in ("pan", "assessment_year"))
    if _complete(again) and again.acknowledgement_number and same:
        again.warnings.append("The PDF's own text was incomplete; the acknowledgement was read by OCR.")
        return again
    return result


def _pages_worth_reading(path: str, pages: list[int], year: str) -> list[int]:
    """
    The pages after a complete acknowledgement that may hold a LATER year's return, from ONE OCR of the pages' top
    right corners, where an acknowledgement prints its year (config itr.page_peek; 2026-12-23: two further pages were read in full, 3-5 s, to learn they were not one).
    A page is left out only when its corner is upright and shows neither a later year nor an acknowledgement
    whose year cannot be read.
    """
    from app.agents.document_agent import scan_text

    cfg = _itr_config().get("page_peek") or {}
    if not cfg.get("enabled", False):
        return pages
    left, bottom = float(cfg.get("left", 0.5)), float(cfg.get("bottom", 0.25))
    upright = bool(scan_text._scan_config("ITR").get("upright", False))
    out: list[int] = []
    try:
        from PIL import Image

        from app.agents.document_agent import preprocess as PP

        corners = [(index, image.crop((int(image.width * left), 0, image.width, max(1, int(image.height * bottom)))))
                   for index, image in zip(pages, scan_text._iter_rasterise(path, max_pages=len(pages), pages=pages))]
        if len(corners) != len(pages):
            return pages
        sheet = Image.new("RGB", (max(c.width for _, c in corners), sum(c.height for _, c in corners)), "white")
        spans, y = [], 0
        for index, corner in corners:
            sheet.paste(corner, (0, y))
            spans.append((index, y, y + corner.height))
            y += corner.height
        shrink = PP.standard(sheet).height / sheet.height       # the tokens' places are on the downsized sheet
        read = scan_text._read_tokens(sheet, upright=upright)
        for index, top, end in spans:
            tokens = [t for t in read if top * shrink <= t.cy < end * shrink]
            text = scan_text._tokens_to_lines(tokens) if tokens else ""
            years = [re.sub(r"\s", "", y) for y in _AY_RE.findall(text)]
            heading = re.search(r"acknowledg|assessmentyear", re.sub(r"[^a-z]", "", text.lower()))
            turned = bool(tokens) and scan_text._wrong_way(PP.standard(sheet), tokens, 0) != ""
            if turned or any(y > year for y in years) or (heading and not years):
                out.append(index)
    except Exception as exc:  # noqa: BLE001 - every page is read in full instead
        logger.debug("ITR page peek failed: %s", exc)
        return pages
    return out


def _best_acknowledgement(texts: list[str], source: str, pages: int) -> ITRResult:
    """
    A BUNDLE (computation of income + returns of several years, 6-10 pages) holds more than one acknowledgement:
    each acknowledgement page is read on its own and the latest assessment year wins (then the most fields read).
    One acknowledgement, or none (a computation sheet only): the whole document is read as one.
    """
    ack_pages = [t for t in texts if re.search(r"acknowledgement\s*number", t, re.IGNORECASE)]
    if len(ack_pages) <= 1:
        return _parse(texts, source, pages)
    parsed = [_parse([t], source, pages) for t in ack_pages]
    return max(parsed, key=lambda r: ((r.assessment_year or ""), r.reconciliation == "RECONCILED", _filled(r)))


def _finish(result: ITRResult, started: float) -> ITRResult:
    # Required for the document to be usable: without a PAN and an assessment
    # year the return cannot be tied to an applicant or a period.
    required = {
        "pan": result.pan,
        "assessment_year": result.assessment_year,
        "name": result.name,
        "total_income": result.total_income,             # 2026-12-21: the figure the loan uses
    }
    missing = [k for k, v in required.items() if v is None or v == ""]   # 2026-12-21: an income of 0 is read, not missing
    present = sum(
        1 for v in (
            result.acknowledgement_number, result.form_number,
            result.assessment_year, result.pan, result.name,
            result.total_income, result.status_of_taxpayer,
        ) if v is not None
    )
    result.confidence = round(present / 7, 4)

    if missing:
        result.status = ITRStatus.PARTIAL
        result.warnings.append(f"Required field(s) not found: {', '.join(missing)}")

    result.processing_ms = round((time.perf_counter() - started) * 1000, 2)
    return result


#: A page with less text than this is a picture (a scanned acknowledgement inside a text-layer bundle).
_IMAGE_PAGE_MAX_CHARS = 50
_ACK_CAPTION = re.compile(r"acknowledgement\s*number", re.IGNORECASE)
#: path -> the OCR of its picture pages, read once per request: the title check reads them, the extractor reuses them
_IMAGE_PAGE_READS: dict[str, list[str]] = {}


def image_only_pages(texts: list[str]) -> list[int]:
    """0-based pages with (almost) no text layer."""
    return [i for i, t in enumerate(texts) if len((t or "").strip()) < _IMAGE_PAGE_MAX_CHARS]


def needs_image_page_read(texts: list[str]) -> bool:
    """
    A BUNDLE WHOSE ACKNOWLEDGEMENT IS A PICTURE (2026-12-14, 3 of the owner's 35 real ITRs): the CA's computation of
    income / P&L pages carry a text layer, the ITR-V itself is a scanned page with none. The text layer has no
    acknowledgement, so it was refused as NOT_AN_ITR without the picture page ever being read.
    """
    return (ocr_enabled() and bool(image_only_pages(texts))
            and not any(_ACK_CAPTION.search(t or "") for t in texts))


def _latest_year_page(path: str, pages: list[int]) -> int | None:
    """
    The picture page with the latest assessment year, from an OCR of each page's YEAR BOX only (config
    itr.bundle_year_box). None -- every page is then read in full, as before -- when the band is off, or when a
    page's year cannot be read (a page whose year is unknown might be the latest).
    """
    try:
        left, top, right, bottom = (float(v) for v in (_itr_config().get("bundle_year_box") or []))
    except (TypeError, ValueError):
        return None
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return None
    from app.agents.document_agent import scan_text

    upright = bool(scan_text._scan_config("ITR").get("upright", False))
    years: dict[int, str] = {}
    try:
        for index, image in zip(pages, scan_text._iter_rasterise(path, max_pages=len(pages), pages=pages)):
            width, height = image.size
            band = image.crop((int(width * left), int(height * top), int(width * right), max(1, int(height * bottom))))
            tokens = scan_text._read_tokens(band, upright=upright)
            if not tokens:
                continue                       # a blank page: nothing to read on it
            found = _AY_RE.search(scan_text._tokens_to_lines(tokens))
            if not found:
                return None
            years[index] = re.sub(r"\s", "", found.group(1))
    except Exception as exc:  # noqa: BLE001 - every page is read in full instead
        logger.debug("ITR bundle header read failed: %s", exc)
        return None
    return max(years, key=lambda i: years[i]) if years else None


def read_image_pages(path: str, texts: list[str]) -> list[str]:
    """
    OCR of the picture pages (at most max_ocr_pages). ALL of them, no early stop: a bundle carries the returns of
    several years (a real one: AY 2023-24, 2024-25 and 2025-26 on pages 1, 4 and 8) and the latest year wins
    (_best_acknowledgement) -- stopping at the first complete page returned the oldest.
    """
    key = _file_key(path)
    if key in _IMAGE_PAGE_READS:
        return _IMAGE_PAGE_READS[key]
    from app.agents.document_agent import scan_text

    wanted = image_only_pages(texts)[: max(1, max_ocr_pages())]
    if len(wanted) > 1:
        latest = _latest_year_page(path, wanted)
        if latest is not None:
            wanted = [latest]          # only that page is read in full
    out = [text for text, _info in
           scan_text.iter_scanned_pages(path, document_type="ITR", max_pages=len(wanted), pages=wanted)]
    if len(_IMAGE_PAGE_READS) > 16:
        _IMAGE_PAGE_READS.clear()
    _IMAGE_PAGE_READS[key] = out
    return out


def _file_key(path: str) -> tuple:
    """2026-12-21: the cache key is the path AND the file's size / modified time -- another file written to the same
    path never gets the old one's text."""
    try:
        st = Path(path).stat()
        return (path, st.st_size, st.st_mtime_ns)
    except OSError:
        return (path, None, None)


def extract_itr(path: str) -> ITRResult:
    """Read an ITR acknowledgement. Digital PDFs need no OCR; a scan is OCR'd page by page and stops early."""
    started = time.perf_counter()

    if not Path(path).exists():
        return ITRResult(status=ITRStatus.FAILED, errors=[f"File not found: {path}"])

    texts = _page_texts(path) if Path(path).suffix.lower() == ".pdf" else []
    pages = len(texts)
    joined = "\n".join(texts)

    if len(joined.strip()) >= MIN_CHARS_FOR_DIGITAL:
        if needs_image_page_read(texts):
            pictures = [t for t in read_image_pages(path, texts) if t.strip()]
            _IMAGE_PAGE_READS.pop(_file_key(path), None)
            result = _best_acknowledgement(pictures, "SCANNED", pages) if pictures else None
            if result is not None and (result.acknowledgement_number or result.pan):
                result.warnings.append("The acknowledgement is a scanned page inside a text-layer document; "
                                       "it was read by OCR.")
                return _finish(result, started)
        return _finish(_reread_as_scan(_best_acknowledgement(texts, "DIGITAL", pages), path, texts, pages), started)

    if not ocr_enabled():
        return ITRResult(
            status=ITRStatus.REQUIRES_OCR,
            source_kind="SCANNED",
            pages=pages,
            warnings=[
                "No text layer. OCR is disabled for ITR; route this to the "
                "asynchronous queue or set ITR_OCR_ENABLED=true."
            ],
            processing_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    # SCANNED / PHOTOGRAPHED: page by page (app/agents/document_agent/scan_text.py), stopping at the first page set
    # whose read is complete -- an acknowledgement is one page; the pages after it were OCR'd for nothing.
    from app.agents.document_agent import scan_text

    early = bool(scan_text._scan_config("ITR").get("early_stop", False))
    ocr_texts: list[str] = []
    result: ITRResult | None = None
    seen: dict[str, Any] = {}
    looked: dict[tuple, ITRResult] = {}        # what a read holds -> its second look: the same read is never looked at twice
    for text, info in scan_text.iter_scanned_pages(path, document_type="ITR", max_pages=max(1, max_ocr_pages())):
        ocr_texts.append(text)
        seen[text] = info.get("image")
        if not "\n".join(ocr_texts).strip():
            continue
        # 2026-12-21: a bundle of several years is judged page by page and the LATEST year wins (the pages were
        # joined and page 1 -- the oldest -- won); stop early only on the latest year a return can exist for, or when
        # the file has one page
        result = _best_acknowledgement(ocr_texts, "SCANNED", max(pages, len(ocr_texts)))
        if early and result.acknowledgement_number and not _complete(result):
            held = _held(result)
            if held not in looked:
                looked[held] = _second_look(result, ocr_texts, seen, result.pages or pages)
            result = looked[held]
        if early and _complete(result) and (pages <= 1 or result.assessment_year == _latest_assessment_year()):
            break
        if early and _complete(result):
            rest = list(range(len(ocr_texts), min(pages, max(1, max_ocr_pages()))))
            later = _pages_worth_reading(path, rest, result.assessment_year) if rest else []
            if later != rest:
                for text, info in (scan_text.iter_scanned_pages(path, document_type="ITR", max_pages=len(later),
                                                                pages=later) if later else ()):
                    ocr_texts.append(text)
                    seen[text] = info.get("image")
                if later:
                    result = _best_acknowledgement(ocr_texts, "SCANNED", max(pages, len(ocr_texts)))
                break

    if result is None:
        return ITRResult(
            status=ITRStatus.FAILED,
            source_kind="SCANNED",
            pages=pages,
            errors=["No readable text in the document."],
            processing_ms=round((time.perf_counter() - started) * 1000, 2),
        )
    # a further page can bring the first read back: its second look, when one was made, still stands
    result = looked.get(_held(result)) or _second_look(result, ocr_texts, seen, result.pages or pages)
    return _finish(_name_with_spaces(result, seen), started)


__all__ = ["extract_itr", "ocr_enabled", "max_ocr_pages"]
