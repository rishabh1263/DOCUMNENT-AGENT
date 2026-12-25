"""
Financial Agent.

Owns financial-document processing: routing to the right extractor,
normalising the result, and surfacing the figures underwriting needs.

It does NOT reimplement extraction. The bank statement parser, the ITR
extractor and the salary slip extractor stay exactly where they are and keep
their own APIs; this agent classifies, delegates and normalises. Replacing a
working parser with a generic one would lose the balance reconciliation and
grid reconstruction that took real documents to get right.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import time
from decimal import Decimal
from pathlib import Path

from app.agents.financial.schemas import (
    FinancialDocumentType, FinancialResult, FinancialStatus, IncomeSignals,
)

logger = logging.getLogger(__name__)

# Captions that identify each document class. Checked against the first pages
# only, because a bank statement narration can mention "salary" and an ITR can
# mention a bank.
_ITR_MARKERS = (
    "INCOME TAX RETURN ACKNOWLEDGEMENT", "ITR-V", "ACKNOWLEDGEMENT NUMBER",
    "ASSESSMENT YEAR", "FILED U/S",
)
_SALARY_MARKERS = (
    "SALARY SLIP", "PAY SLIP", "PAYSLIP", "SALARY STATEMENT",
    "EARNINGS", "NET PAY", "GROSS SALARY", "DATE OF JOINING",
    # Statutory contractor wage slips (Contract Labour Act FORM XIX), which
    # share none of the captions above. Kept in step with the class markers in
    # verification/basic.py: the two classifiers disagreeing about what a wage
    # slip looks like is how a document gets classified in one place and
    # rejected in the other.
    "WAGE SLIP", "FORM XIX", "NAME OF WORKMAN", "BASIC WAGES",
    "GROSS EARNING", "NET PAID AMOUNT", "RATE OF DAILY WAGES",
)
_BANK_MARKERS = (
    "STATEMENT OF ACCOUNT", "ACCOUNT STATEMENT", "TXN DATE",
    "TRANSACTION DATE", "CLOSING BALANCE", "WITHDRAWAL", "DEPOSIT",
    "IFSC",
)
_SALE_DEED_MARKERS = (
    "SALE DEED", "DEED OF SALE", "CONVEYANCE", "SUB-REGISTRAR",
    "FIRST PARTY", "SECOND PARTY", "STAMP DUTY", "SCHEDULE OF PROPERTY",
)


def _head_text(path: str, pages: int = 2) -> str:
    """Text of the first pages, for classification only. Read once per file and page count (2026-12-14: the same
    pages were read twice per request, ~2 s a page on a heavy PDF); a changed file is read again."""
    try:
        stat = os.stat(path)
        return _head_text_cached((str(path), stat.st_size, stat.st_mtime_ns), path, pages)
    except OSError:
        return _read_head_text(path, pages)


@functools.lru_cache(maxsize=16)
def _head_text_cached(key: tuple, path: str, pages: int) -> str:
    return _read_head_text(path, pages)


def _read_head_text(path: str, pages: int) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join(
            (page.extract_text() or "") for page in reader.pages[:pages]
        ).upper()
    except Exception as exc:
        logger.debug("Could not read %s for classification: %s", path, exc)
        return ""


_ANY_PAN = re.compile(r"\b([A-Z]{3}[ABCFGHLJPTKE][A-Z]\d{4}[A-Z])\b")


def _other_pans(path: str, holder: str | None) -> set[str]:
    """PANs in a TEXT-LAYER ITR other than the holder's (a scan's OCR reads are not used: a misread digit would look
    like a second PAN). Empty when unreadable."""
    try:
        from app.agents.itr.extract import _page_texts

        text = " ".join(_page_texts(path)).upper()
    except Exception:  # noqa: BLE001
        return set()
    if len(text) < 300 or not holder:
        return set()
    return {p for p in _ANY_PAN.findall(text) if p != str(holder).upper()}


_ITR_TITLES = ("INCOMETAXRETURNACKNOWLEDGEMENT", "ITRV", "INDIANINCOMETAXRETURN")


def _itr_titled(path: str) -> bool:
    """A TEXT-LAYER PDF carries an ITR's own title (or an acknowledgement number beside an ITR-1..7 form number).
    A scan (little or no text layer) is not judged here: its first-page OCR probe / the extractor decide."""
    text = _head_text(path, pages=3)
    if len(text) < 300:
        return True
    compact = re.sub(r"[^A-Z0-9]", "", text)
    if any(t in compact for t in _ITR_TITLES) or (
            "ACKNOWLEDGEMENTNUMBER" in compact and re.search(r"ITR[1-7]", compact) is not None):
        return True
    # A BUNDLE WHOSE ACKNOWLEDGEMENT IS A PICTURE (2026-12-14): the computation pages have text, the ITR-V page is a
    # scan. Its picture pages are read (once; the extractor reuses the read) and judged like a scan's first page.
    try:
        from app.agents.itr.extract import _page_texts, needs_image_page_read, read_image_pages

        texts = _page_texts(path)
        if not needs_image_page_read(texts):
            return False
        pictures = re.sub(r"[^A-Z0-9-]", "", " ".join(read_image_pages(path, texts)).upper())
    except Exception as exc:  # noqa: BLE001 - no picture read: judged on the text layer, as before
        logger.debug("ITR picture-page check unavailable: %s", exc)
        return False
    return _scanned_kind(pictures) is FinancialDocumentType.ITR


def _itr_sanity(raw) -> tuple[list[str], list[str]]:
    """(impossible, doubtful) findings on an ITR's own values (2026-12-04 prod audit + research):
      * impossible (FAIL): an assessment year not of the form YYYY-YY with the second year the first + 1; an
        assessment year that has not begun (a return for AY Y-(Y+1) can be filed only from 1 April Y); a filing date
        after today, or before 1 April of the assessment year's first year.
      * doubtful (REVIEW): an acknowledgement number that is not 15 digits (every e-filing acknowledgement is; a
        scan's OCR can drop or add one -- a person checks it on the portal, it is never refused for that alone)."""
    from datetime import date as _date

    impossible, doubtful = [], []
    today = _date.today()
    ay = str(getattr(raw, "assessment_year", None) or "").replace(" ", "")
    ay_start = None
    if ay:
        m = re.fullmatch(r"(20\d{2})-(\d{2})", ay)
        if not m or int(m.group(2)) != (int(m.group(1)) + 1) % 100:
            impossible.append(f"assessment year '{ay}' is not a valid assessment year")
        else:
            ay_start = _date(int(m.group(1)), 4, 1)
            if ay_start > today:
                impossible.append(f"assessment year {ay} has not begun; no return for it can have been filed")
    filed = getattr(raw, "filing_date", None)
    if filed:
        if filed > today:
            impossible.append(f"filing date {filed.isoformat()} is after today")
        elif ay_start and filed < ay_start:
            impossible.append(f"filing date {filed.isoformat()} is before assessment year {ay} began")
    ack = re.sub(r"\D", "", str(getattr(raw, "acknowledgement_number", None) or ""))
    if ack and len(ack) != 15:
        doubtful.append(f"acknowledgement number has {len(ack)} digits, not 15")
    return impossible, doubtful


#: on a scan's first page, at least two of these (compacted, OCR merges words) say ITR -- one alone does not:
#: "ASSESSMENT YEAR" is printed on a Form 16 / 26AS too
_SCAN_ITR_MARKERS = ("INCOMETAXRETURN", "ITRV", "ACKNOWLEDGEMENTNUMBER", "ASSESSMENTYEAR", "FILEDUS", "E-FILING",
                     "EFILING", "VERIFICATIONFORM")


#: the same for a scanned SALARY / WAGE SLIP (2026-12-09 production test DEF-A: a scanned salary slip had no probe, went
#: through the bank-statement OCR for ~50-60 s and came back UNKNOWN / UNSUPPORTED). Compacted _SALARY_MARKERS, plus
#: the captions every slip prints; two or more needed, as for the ITR.
_SCAN_SALARY_MARKERS = tuple(dict.fromkeys(
    [re.sub(r"[^A-Z0-9-]", "", m) for m in _SALARY_MARKERS]
    + ["TOTALEARNINGS", "TOTALDEDUCTIONS", "NETSALARY", "BASICSALARY", "PAYPERIOD", "EMPLOYEECODE", "EMPLOYEEID",
       "PROVIDENTFUND", "PROFESSIONALTAX"]))


_FIRST_PAGE_RAW: dict[str, str] = {}      # path -> the probe's raw first-page text, for the extractor (one request)
_FIRST_PAGE_READ: dict[str, tuple] = {}   # path -> the same page's words with their places, its picture (2026-12-25)


def _forget_first_page(path: str) -> None:
    """A person's page is not kept once its request is answered."""
    _FIRST_PAGE_RAW.pop(path, None)
    _FIRST_PAGE_READ.pop(path, None)


def _scanned_first_page(path: str) -> str | None:
    """The compacted first-page OCR text of a PDF with no usable text layer -- ONE read, shared by every scan probe
    (None when OCR is off or the read fails). The raw text is kept for the salary-slip extractor (2026-12-09: the
    page was OCR'd twice, ~25 s each on a laptop CPU)."""
    try:
        from app.agents.document_agent import scan_text
        from app.agents.itr.extract import ocr_enabled

        if not ocr_enabled():
            return None
        # 2026-12-25: read as the slip reader needs it (size, level rows, upright), so page one is read once
        from app.agents.salary_slip.extract import _page_count

        page = next(iter(scan_text.iter_scanned_pages(path, document_type="SALARY_SLIP", max_pages=1, pages=[0],
                                                      turn_few=_page_count(path) == 1)), None)
        raw = str(page[0]) if page else ""
        _FIRST_PAGE_RAW[path] = raw
        if page:
            _FIRST_PAGE_READ[path] = (list(getattr(page[0], "tokens", [])), page[1].get("image"), page[1].get("wrong_way") or "")
        return re.sub(r"[^A-Z0-9-]", "", raw.upper())
    except Exception as exc:  # noqa: BLE001 - no first-page read: the later probes decide as before
        logger.debug("scanned first-page probe unavailable: %s", exc)
        return None


def _scanned_kind(text: str | None) -> FinancialDocumentType | None:
    """ITR or salary slip from a scan's first-page text; the ITR keeps priority (an ITR names salary income, a slip
    never prints the ITR's acknowledgement captions)."""
    if not text:
        return None
    if sum(1 for m in _SCAN_ITR_MARKERS if m in text) >= 2:
        return FinancialDocumentType.ITR
    if sum(1 for m in _SCAN_SALARY_MARKERS if m in text) >= 2:
        return FinancialDocumentType.SALARY_SLIP
    return None


def _scanned_itr(path: str) -> bool:
    """Whether a PDF with no usable text layer shows an ITR on its first page (one OCR read)."""
    return _scanned_kind(_scanned_first_page(path)) is FinancialDocumentType.ITR


def _looks_like_pdf(path: str) -> bool:
    return Path(path).suffix.lower() == ".pdf"


def classify_financial(path: str) -> tuple[FinancialDocumentType, float]:
    """
    Identify which financial document this is.

    Scored rather than first-match, because the vocabularies overlap: a salary
    slip names a bank account, and an ITR names both.
    """
    text = _head_text(path)
    if not text:
        return FinancialDocumentType.UNKNOWN, 0.0

    scores = {
        FinancialDocumentType.ITR: sum(0.25 for m in _ITR_MARKERS if m in text),
        FinancialDocumentType.SALARY_SLIP: sum(
            0.20 for m in _SALARY_MARKERS if m in text
        ),
        FinancialDocumentType.BANK_STATEMENT: sum(
            0.18 for m in _BANK_MARKERS if m in text
        ),
        FinancialDocumentType.SALE_DEED: sum(
            0.20 for m in _SALE_DEED_MARKERS if m in text
        ),
    }

    best = max(scores, key=scores.get)
    confidence = min(1.0, scores[best])
    if confidence < 0.20:
        return FinancialDocumentType.UNKNOWN, confidence
    return best, round(confidence, 4)


def _bank_statement_checks(raw) -> list[dict] | None:
    """
    Named checks for the shared scoring layer. Never raises.

    A failure to describe the evidence must not fail the upload -- the
    verdict is already decided; this only explains it.
    """
    try:
        from app.agents.verification.bank_statement_checks import checks_for

        return [
            {
                "name": c.name, "outcome": c.outcome, "weight": c.weight,
                "reason_code": c.reason_code, "reason": c.reason,
                "hard_gate": c.hard_gate, "gate_verdict": c.gate_verdict,
            }
            for c in checks_for(raw)
        ]
    except Exception:
        logger.exception("bank statement checks could not be built")
        return None


def _from_bank_statement(path: str) -> FinancialResult:
    from app.agents.bank_statement import extract_bank_statement

    raw = extract_bank_statement(path)
    detail = raw.model_dump(mode="json")
    # Already surfaced at the top level or in `signals` -- kept once, not
    # twice, so the response does not repeat itself.
    for key in ("account_number_masked", "period", "closing_balance",
                "total_credit", "total_debit"):
        detail.pop(key, None)

    months = raw.period.months_covered or 0.0
    average_credit = None
    if raw.total_credit is not None and months >= 0.5:
        average_credit = (raw.total_credit / Decimal(str(months))).quantize(
            Decimal("0.01")
        )

    status_map = {
        "SUCCESS": FinancialStatus.SUCCESS,
        "PARTIAL": FinancialStatus.PARTIAL,
        "REQUIRES_OCR": FinancialStatus.REQUIRES_OCR,
        "UNSUPPORTED": FinancialStatus.UNSUPPORTED,
        "FAILED": FinancialStatus.FAILED,
    }

    note = None
    if raw.balance_reconciles is None:
        note = "completeness could not be established; treat figures as unverified"
    elif raw.balance_reconciles is False:
        note = "movements do not reconcile with the running balance"

    from app.agents.bank_statement import income as bank_income
    from app.agents.bank_statement import signals as bank_signals

    return FinancialResult(
        document_type=FinancialDocumentType.BANK_STATEMENT,
        status=status_map.get(raw.status.value, FinancialStatus.PARTIAL),
        # The account holder, so cross-document identity can use it. This
        # is the ONLY new thing on this path: `name` is already what
        # `mapping._NAME_FIELDS` reads and what `check_name` compares, so
        # nothing bank-specific is added to KYC. None when the statement
        # did not label its holder, which the identity check already
        # handles as one fewer source.
        name=raw.account_holder,
        account_number_masked=raw.account_number_masked,
        evidence=bank_signals.derive(raw) or None,
        income_evidence=bank_income.income_evidence(raw),
        period_start=raw.period.start,
        period_end=raw.period.end,
        signals=IncomeSignals(
            average_monthly_credit=average_credit,
            closing_balance=raw.closing_balance,
            total_credits=raw.total_credit,
            total_debits=raw.total_debit,
            months_covered=months,
            source_document=FinancialDocumentType.BANK_STATEMENT,
        ),
        verified=raw.balance_reconciles,
        verification_note=note,
        # The evidence behind the verdict, so the workflow can explain a
        # REVIEW instead of returning one with an empty reason list.
        verification_checks=_bank_statement_checks(raw),
        detail=detail,
        processing_ms=raw.processing_ms,
        confidence=1.0 if raw.balance_reconciles else 0.0,
        errors=list(raw.errors),
        warnings=list(raw.warnings),
    )


def _from_itr(path: str) -> FinancialResult:
    from app.agents.itr import extract_itr

    raw = extract_itr(path)
    detail = raw.model_dump(mode="json")
    for key in ("pan", "name", "name_match_key", "verified_by", "address"):   # 2026-12-21: + verifier, address
        detail.pop(key, None)

    status_map = {
        "SUCCESS": FinancialStatus.SUCCESS,
        "PARTIAL": FinancialStatus.PARTIAL,
        "REQUIRES_OCR": FinancialStatus.REQUIRES_OCR,
        "UNSUPPORTED": FinancialStatus.UNSUPPORTED,
        "FAILED": FinancialStatus.FAILED,
    }

    # The acknowledgement number and PAN are what tie the return to a filing
    # and a person, so their presence is the verification signal here.
    #
    # NOT READ IS NOT FAILED (the sale-deed rule below). False here becomes
    # VERIFICATION_INTEGRITY_FAILED -- an accusation -- and on real samples it
    # fired for scanned ITRs whose fields simply could not be read. Unread is
    # "not established" (None): the document goes to REVIEW with the missing
    # fields named, never to an integrity failure nobody established.
    #
    # 2026-12-04 prod audit: the acknowledgement number and the PAN alone made a return "verified" -- one whose figures
    # do not reconcile (extract._reconcile -> PARTIAL) or with no name PASSed. Verified now also needs the holder's
    # name and an extraction that completed (SUCCESS: the figures reconcile, the required fields are read). Anything
    # short of it is still None (REVIEW, the gap named), never an accusation.
    complete = getattr(raw.status, "value", raw.status) == "SUCCESS"
    verified = True if (raw.acknowledgement_number and raw.pan and raw.name and complete) else None
    impossible, doubtful = _itr_sanity(raw)
    others = _other_pans(path, raw.pan)
    if others:
        # PAGES FROM ANOTHER RETURN (2026-12-04 prod audit): every genuine sample -- 1 to 10 pages -- carries exactly
        # one PAN; a second one means pages of another person's return, or an edited page. A person looks.
        doubtful.append(f"{len(others)} other PAN(s) in the document besides the holder's: pages from another return?")
    if doubtful and verified:
        verified = None                     # REVIEW: a value a person should look at (e.g. an OCR-misread digit)
    if impossible:
        verified = False                    # FAIL: a value no genuine return can carry

    return FinancialResult(
        document_type=FinancialDocumentType.ITR,
        status=status_map.get(raw.status.value, FinancialStatus.PARTIAL),
        pan=raw.pan,
        name=raw.name,
        name_match_key=raw.name_match_key,
        signals=IncomeSignals(
            declared_annual_income=raw.total_income,
            source_document=FinancialDocumentType.ITR,
        ),
        verified=verified,
        verification_note=(
            None if verified
            else "; ".join(impossible) if impossible
            else "; ".join(doubtful) if doubtful
            else "acknowledgement number or PAN missing; the return cannot be tied to a filing"
            if not (raw.acknowledgement_number and raw.pan)
            else "the holder's name was not read" if not raw.name
            else "the return's figures do not reconcile or a required field is missing"
        ),
        detail=detail,
        processing_ms=raw.processing_ms,
        confidence=raw.confidence,
        errors=list(raw.errors),
        warnings=list(raw.warnings),
    )


def _from_sale_deed(path: str) -> FinancialResult:
    """
    Route through the Sale Deed extractor.

    Scoped to what real samples proved readable: an e-Stamp certificate
    cover page (English, SHCIL/NEWIMPACC-style template) that precedes some
    UP property registrations. `article_type` and `registration_reference`
    extract reliably when that page is present and legible. The deed BODY
    -- the actual conveyance text and full property schedule -- is not read;
    on every real sample tested it was handwritten, in a regional script, or
    too poor a scan for OCR, in English or Hindi.

    `verified` is deliberately conservative: True only when every party and
    the registration reference were all recovered, since there is no
    arithmetic check (like a bank statement's balance) to confirm a partial
    read is trustworthy.
    """
    from app.agents.sale_deed import extract_sale_deed
    from app.agents.sale_deed.schemas import SaleDeedStatus

    raw = extract_sale_deed(path)
    detail = raw.model_dump(mode="json")

    status_map = {
        SaleDeedStatus.SUCCESS: FinancialStatus.SUCCESS,
        SaleDeedStatus.PARTIAL: FinancialStatus.PARTIAL,
        SaleDeedStatus.UNSUPPORTED: FinancialStatus.UNSUPPORTED,
        SaleDeedStatus.FAILED: FinancialStatus.FAILED,
    }

    # `verified=True` only on the two fields PROVEN reliable on real samples
    # (article_type, registration_reference). first_party/second_party are
    # known to carry OCR noise even when present -- one real deed returned
    # "YANO. MO RESH KUMAR SALUJA" for a genuine name -- so their mere
    # presence must not be read as confirmation. Presence without a
    # correctness check is exactly the "wrong reported as verified" failure
    # this project has repeatedly had to catch elsewhere; it is not repeated
    # here on purpose.
    core_complete = bool(raw.article_type and raw.registration_reference)
    verified = True if core_complete else (
        None if raw.status != SaleDeedStatus.FAILED else False
    )

    return FinancialResult(
        document_type=FinancialDocumentType.SALE_DEED,
        status=status_map.get(raw.status, FinancialStatus.PARTIAL),
        signals=IncomeSignals(source_document=FinancialDocumentType.SALE_DEED),
        verified=verified,
        verification_note=(
            "party names, if present, are not independently confirmed -- "
            "treat them as unverified even when this result is verified=True"
            if core_complete
            else "e-Stamp cover page not found or not fully legible; the "
                 "deed body itself is out of scope"
        ),
        detail=detail,
        processing_ms=raw.processing_ms,
        confidence=raw.confidence,
        errors=list(raw.errors),
        warnings=list(raw.warnings),
    )


def _from_salary_slip(path: str, every: bool = False) -> FinancialResult:
    """
    Route through the Salary Slip extractor.

    `verified` mirrors the net-pay reconciliation: True only when net pay
    equals gross earnings minus deductions, the one check a fabricated or
    misread slip cannot survive. Presence of the identity fields alone is
    not treated as verification, the same principle applied everywhere else
    in this project.
    """
    from app.agents.salary_slip import extract_salary_slip

    raw = extract_salary_slip(path, first_page=_FIRST_PAGE_RAW.pop(path, None), first_read=_FIRST_PAGE_READ.pop(path, None),
                              every=every)
    return _slip_result(raw)


def _slip_behind(path: str, first_page: str | None, every: bool = False) -> FinancialResult | None:
    """A SLIP BEHIND ANOTHER PAPER (2026-12-25, a real upload: the ID card first, three slips after it, answered
    UNSUPPORTED). Only for a file nothing else was recognised in, and not when page one speaks of a bank statement."""
    if first_page is None or any(re.sub(r"[^A-Z0-9-]", "", m) in first_page for m in _BANK_MARKERS):
        return None
    from app.agents.salary_slip.extract import slip_by_place

    raw = slip_by_place(path, _FIRST_PAGE_READ.get(path), most=None if every else 2, every=every)
    return _slip_result(raw) if raw is not None else None


def _slip_result(raw) -> FinancialResult:
    from app.agents.salary_slip.schemas import SalarySlipStatus

    detail = raw.model_dump(mode="json")
    for key in ("employee_name", "employer_name", "gross_earnings", "net_pay"):
        detail.pop(key, None)

    status_map = {
        SalarySlipStatus.SUCCESS: FinancialStatus.SUCCESS,
        SalarySlipStatus.PARTIAL: FinancialStatus.PARTIAL,
        SalarySlipStatus.UNSUPPORTED: FinancialStatus.UNSUPPORTED,
        SalarySlipStatus.FAILED: FinancialStatus.FAILED,
    }

    verified = raw.net_pay_reconciles
    note = None
    if verified is None:
        note = "gross earnings, deductions or net pay could not all be read; treat as unverified"
    elif verified is False:
        note = "net pay does not equal gross earnings minus deductions"
    if verified and raw.several_people:
        verified, note = None, "the slips in this file name more than one person"
    elif verified and not raw.employee_name:                  # right figures of nobody in particular: a person looks
        verified, note = None, "the figures add up, but no employee name was found on the slip"

    return FinancialResult(
        document_type=FinancialDocumentType.SALARY_SLIP,
        status=status_map.get(raw.status, FinancialStatus.PARTIAL),
        name=raw.employee_name,
        name_match_key=(
            re.sub(r"[^A-Z]", "", raw.employee_name.upper())
            if raw.employee_name else None
        ),
        employer_name=raw.employer_name,
        signals=IncomeSignals(
            monthly_net_salary=raw.net_pay,
            monthly_gross_salary=raw.gross_earnings,
            source_document=FinancialDocumentType.SALARY_SLIP,
        ),
        verified=verified,
        verification_note=note,
        detail=detail,
        processing_ms=raw.processing_ms,
        confidence=raw.confidence,
        errors=list(raw.errors),
        warnings=list(raw.warnings),
    )


def process_financial_document(
    path: str, document_type: FinancialDocumentType | None = None, every: bool = False
) -> FinancialResult:
    """
    Route a financial document to its extractor and normalise the result.

    `document_type` is an optional hint; detection is automatic. `every`: of a file of salary slips, read them all.
    """
    started = time.perf_counter()

    if not Path(path).exists():
        return FinancialResult(
            document_type=FinancialDocumentType.UNKNOWN,
            status=FinancialStatus.FAILED,
            errors=[f"File not found: {path}"],
        )

    detected, confidence = classify_financial(path)
    kind = document_type or detected

    # A scanned document has no text layer, so caption matching cannot see it.
    # Bank statements are the only financial class routinely submitted as
    # scans, and their extractor already handles OCR, so an unclassifiable PDF
    # is offered to it rather than rejected outright.
    # A SCANNED ITR, BEFORE THE BANK PROBE (2026-12-04, owner's samples: five scanned ITRs that extract 8/8 fields
    # with the ITR hint came back UNKNOWN / UNSUPPORTED without it, after 8-104 s in the bank-statement OCR). One
    # first-page OCR read, matched against the ITR captions on the compacted text (OCR merges words).
    # A SCANNED SALARY SLIP likewise (2026-12-09, DEF-A): the SAME first-page read decides ITR first, then salary slip
    # -- one OCR pass for both probes, before the slow bank-statement OCR.
    if kind is FinancialDocumentType.UNKNOWN and _looks_like_pdf(path):
        first_page = _scanned_first_page(path)
        scanned = _scanned_kind(first_page)
        if scanned is not None:
            kind, confidence = scanned, 0.5
        else:
            behind = _slip_behind(path, first_page, every)
            if behind is not None:
                _forget_first_page(path)
                behind.processing_ms = round((time.perf_counter() - started) * 1000, 2)
                return behind

    if kind is FinancialDocumentType.UNKNOWN and _looks_like_pdf(path):
        probe = _from_bank_statement(path)
        # Genuine transaction rows are required here, not merely
        # "this scanned PDF was accepted for OCR" (REQUIRES_OCR/SUCCESS with
        # zero rows). The looser check previously claimed every scanned PDF
        # as a bank statement candidate before a Sale Deed ever got a turn,
        # since a scanned deed is indistinguishable from a scanned statement
        # until something has actually tried to read it.
        if (
            probe.status is not FinancialStatus.FAILED
            and probe.detail.get("transaction_count", 0) > 0
        ):
            probe.warnings.append(
                "No text layer to classify from; routed to the bank statement "
                "extractor, which handles scans."
            )
            probe.processing_ms = round((time.perf_counter() - started) * 1000, 2)
            return probe

        # Sale deeds are almost always scanned with no text layer either, so
        # the same "no text to classify from" gap applies. Tried only after
        # the bank-statement probe declines, since that probe is cheap when
        # it fails fast and a genuine bank scan should not be mistaken for
        # a sale deed.
        deed_probe = _from_sale_deed(path)
        if deed_probe.status not in (FinancialStatus.FAILED, FinancialStatus.UNSUPPORTED):
            deed_probe.warnings.append(
                "No text layer to classify from; routed to the sale deed "
                "extractor, which found a recognisable e-Stamp cover page."
            )
            deed_probe.processing_ms = round((time.perf_counter() - started) * 1000, 2)
            return deed_probe

    if kind is FinancialDocumentType.UNKNOWN:
        _forget_first_page(path)
        return FinancialResult(
            document_type=FinancialDocumentType.UNKNOWN,
            status=FinancialStatus.UNSUPPORTED,
            confidence=confidence,
            warnings=[
                "Could not identify this as a bank statement, ITR or salary "
                "slip. A scanned document with no text layer cannot be "
                "classified this way; route it to OCR first."
            ],
            processing_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    # NOT AN ITR, EVEN WHEN ASKED FOR ONE (2026-12-04 prod audit, owner's samples): a profit & loss statement and a
    # CA's "computation of income" sent as ITR were read as a partial ITR (REVIEW). A text-layer PDF is an ITR only
    # when it carries the return's own title -- every genuine sample does (21 / 21), neither of those does.
    if kind is FinancialDocumentType.ITR and not _itr_titled(path):
        return FinancialResult(
            document_type=FinancialDocumentType.UNKNOWN,
            status=FinancialStatus.UNSUPPORTED,
            confidence=confidence,
            errors=["NOT_AN_ITR: no Income Tax Return acknowledgement / ITR-V / ITR form title on the document "
                    "(a computation of income, a profit & loss statement, Form 16 or 26AS is not a filed return)"],
            processing_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    handlers = {
        FinancialDocumentType.BANK_STATEMENT: _from_bank_statement,
        FinancialDocumentType.ITR: _from_itr,
        FinancialDocumentType.SALARY_SLIP: _from_salary_slip,
        FinancialDocumentType.SALE_DEED: _from_sale_deed,
    }

    result = _from_salary_slip(path, every) if kind is FinancialDocumentType.SALARY_SLIP and every else handlers[kind](path)
    _forget_first_page(path)
    if document_type is None:
        result.warnings.append(
            f"classified as {kind.value} (confidence {confidence})"
        )
    result.processing_ms = round((time.perf_counter() - started) * 1000, 2)
    return result


__all__ = [
    "process_financial_document", "classify_financial",
]
