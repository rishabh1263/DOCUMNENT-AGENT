"""
Document classification from OCR tokens.

Keyword-and-pattern based: no model call, sub-millisecond, and explainable.
A PAN regex hit is near-decisive; DL keywords plus a state-coded number are
equally strong. Below threshold the document is UNKNOWN rather than guessed.
"""

from __future__ import annotations

import re

from app.agents.document_agent.schemas import DocumentType, OCRToken
from app.agents.document_agent.validate import PAN_HOLDER_CHARS
from app.core.text_match import approx_contains, fuzzy_contains

# Full-strength markers plus the DEGRADED variants actually observed on a
# corpus of 76 real customer PAN images. Photocopies and phone photos of
# rotated cards routinely yield only a fragment -- "ACCOUNTNUMBER" without
# "PERMANENT", or "GOVT" without ".OFINDIA" -- which scored 0.00 and left the
# document UNSUPPORTED even though the PAN number itself was readable.
_PAN_MARKERS = [
    ("INCOMETAXDEPARTMENT", 0.35),
    ("PERMANENTACCOUNTNUMBER", 0.35),
    ("INCOMETAX", 0.30),
    ("ACCOUNTNUMBER", 0.30),
    ("TAXDEPARTMENT", 0.25),
    ("आयकर", 0.15),
    ("GOVT.OFINDIA", 0.05),
    ("GOVTOFINDIA", 0.05),
]

# A well-formed PAN is the strongest signal a PAN card can carry: five
# letters, four digits, one letter, with a valid holder-type character in
# position four. It is far more specific than any printed caption, so it
# classifies on its own when the captions are unreadable.
_EPIC_NUMBER_RE = re.compile(r"\b[A-Z]{3}\d{7}\b")
_PAN_NUMBER_RE = re.compile(rf"\b[A-Z]{{3}}[{PAN_HOLDER_CHARS}][A-Z]\d{{4}}[A-Z]\b")

# The MRZ is the definitive passport marker: two 44-character lines over a
# restricted alphabet appear on no other identity document.
_MRZ_RE = re.compile(r"P[<A-Z0-9]{5,}<{2,}")
#: An AADHAAR number as printed on the card / e-Aadhaar: twelve digits in three groups of four ("4821 7365 9012"), or
#: masked ("XXXX XXXX 9012"); OCR may drop the spaces ("482173659012", seen 2026-12-14). Twelve digits as one
#: number, never longer (lookarounds); the first digit is never 0 or 1. The grouping is the structure; no single-group number on a PAN / licence / EPIC / passport
#: has it. Aadhaar is not a type this agent reads, so it only ever names ANOTHER document on the page (2026-12-12: a PAN
#: slot fed a PAN and an Aadhaar in one photo or one PDF was VERIFIED as a single PAN).
_AADHAAR_NUMBER_RE = re.compile(r"(?<![0-9X])(?:[2-9]\d{3}|XXXX) ?(?:\d{4}|XXXX) ?\d{4}(?![0-9])")

_PASSPORT_MARKERS = [
    ("REPUBLICOFINDIA", 0.20),
    ("PASSPORT", 0.30),
    ("PASSPORTNO", 0.30),
    ("TYPE/TYPE", 0.10),
    ("PLACEOFISSUE", 0.15),
    ("DATEOFEXPIRY", 0.15),
]

_VOTER_MARKERS = [
    ("ELECTIONCOMMISSIONOFINDIA", 0.35),
    ("ELECTORPHOTOIDENTITYCARD", 0.35),
    ("ELECTORSPHOTOIDENTITYCARD", 0.35),
    ("ELECTIONCOMMISSION", 0.25),
    ("IDENTITYCARD", 0.10),
    ("भारतनिर्वाचनआयोग", 0.15),
    ("ELECTORSNAME", 0.15),
]

_DL_MARKERS = [
    ("DRIVINGLICENCE", 0.40),
    ("DRIVINGLICENSE", 0.40),
    ("MOTORDRIVING", 0.20),
    ("AUTHORISATIONTODRIVE", 0.25),
    ("VALIDTILL", 0.10),
    ("DLNO", 0.20),
    ("COV", 0.05),
]

_PAN_NUMBER = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_DL_NUMBER = re.compile(r"\b[A-Z]{2}[0-9]{2}[0-9A-Z]{9,13}\b")


# Whether a caption appears despite OCR damage. Applied only to long, highly
# specific captions (masthead phrases 15+ characters). A worn or
# low-resolution scan routinely drops or doubles one or two characters in a
# caption -- "COMMISSION" read as "COMMSSSION" -- and exact substring matching
# then scores the document as UNKNOWN even though every other signal (a
# legible EPIC number, the identity-card caption) says otherwise. Restricted
# to long keywords because fuzzy matching a short one like "DOB" would match
# almost anything and defeat the point of the check.
_fuzzy_contains = fuzzy_contains


def _score_markers(
    markers: tuple[tuple[str, float], ...], compact: str
) -> float:
    """
    Sum marker weights, falling back to fuzzy matching for long captions.

    Exact substring containment is tried first because it is free; fuzzy
    matching only runs for markers long enough that a couple of character
    errors cannot produce a false positive.
    """
    total = 0.0
    for keyword, weight in markers:
        key = keyword.upper().replace(" ", "")
        if key in compact:
            total += weight
        elif len(key) >= 15 and _fuzzy_contains(key, compact, max_errors=2):
            total += weight
    return total


#: Words a financial document prints and an identity card never does
#: (compared on the separator-free upper-case text).
_FINANCIAL_MARKERS = (
    "STATEMENTOFACCOUNT", "ACCOUNTSTATEMENT", "OPENINGBALANCE", "CLOSINGBALANCE", "TRANSACTION",
    "WITHDRAWAL", "DEPOSIT", "IFSC", "CHEQUE", "NARRATION",
    "SALARYSLIP", "PAYSLIP", "EARNINGS", "DEDUCTIONS", "NETPAY", "GROSSSALARY",
    "ACKNOWLEDGEMENT", "ASSESSMENTYEAR", "TOTALINCOME", "TAXPAYABLE",
)


def _dl_config_markers() -> tuple[tuple[str, float], ...]:
    """classify_markers from <app>/config/dl_formats.yaml, read once per file change; () when absent (e.g. the PAN
    API package, which copies this file without the DL config)."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "config" / "dl_formats.yaml"
    try:
        mtime = path.stat().st_mtime
        if _DL_MARKER_CACHE.get("mtime") != mtime:
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            _DL_MARKER_CACHE.update(mtime=mtime, markers=tuple(
                (str(k), float(w)) for k, w in (data.get("classify_markers") or [])))
        return _DL_MARKER_CACHE["markers"]
    except Exception:  # noqa: BLE001 - classification never fails on a config problem
        return ()


_DL_MARKER_CACHE: dict = {}


#: A licence number with its year: state, RTO, year of issue, seven digits ("MH31 20175796720", "KA-42 2020 0004221").
_DL_NUMBER_WITH_YEAR = re.compile(r"\b[A-Z]{2}[- ]?\d{2}[- ]?(?:19|20)\d{2}[- ]?\d{7}\b")


def _aadhaar_number_on_page(tokens: list[OCRToken]) -> bool:
    """An Aadhaar number on one printed LINE (tokens on the same row joined left to right; OCR may split the three
    groups). Letters are a barrier, never dropped: dates and numbers from different captions on one row must not
    join into three groups of four."""
    rows: list[list[OCRToken]] = []
    for t in sorted(tokens, key=lambda t: t.cy):
        if rows and abs(rows[-1][0].cy - t.cy) <= max(rows[-1][0].height, t.height, 4.0) * 0.6:
            rows[-1].append(t)
        else:
            rows.append([t])
    for row in rows:
        text = " ".join(t.text for t in sorted(row, key=lambda t: t.x0)).upper()
        text = re.sub(r"[^0-9X\s]", "|", text)                      # anything else separates
        text = re.sub(r"\s+", " ", text)
        if _AADHAAR_NUMBER_RE.search(text):
            return True
    return False


_SECOND_CACHE: dict = {}


def _second_config() -> dict:
    """<app>/config/second_document.yaml, read once per file change; {} when absent (numbers alone then decide)."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "config" / "second_document.yaml"
    try:
        mtime = path.stat().st_mtime
        if _SECOND_CACHE.get("mtime") != mtime:
            import yaml

            _SECOND_CACHE.update(mtime=mtime, config=yaml.safe_load(path.read_text(encoding="utf-8")) or {})
        return _SECOND_CACHE["config"] if _SECOND_CACHE["config"].get("enabled", True) else {}
    except Exception:  # noqa: BLE001 - classification never fails on a config problem
        return {}


def _printed_documents(tokens: list[OCRToken], doc_type: DocumentType | None) -> list[str]:
    """The OTHER documents this page names by what is printed on them (owner 2026-12-23: any two documents in one slot
    -> REVIEW; a PAN with an Aadhaar whose number was covered was not seen as two). Rules: second_document.yaml."""
    config = _second_config()
    own = getattr(doc_type, "value", None)
    compact = re.sub(r"[^A-Z0-9]", "", " ".join(t.text for t in tokens).upper())
    ends = {re.split(r"[^A-Z]+", t.text.upper().strip(" .:"))[-1] for t in tokens}
    year_lines = [m.group(1) for t in tokens
                  for m in [re.fullmatch(r"([A-Z]{6,})(?:19|20)\d{2}", re.sub(r"[^A-Z0-9]", "", t.text.upper()))] if m]
    out = []
    # A PAGE OF UNKNOWN TYPE MAY BE THE SLOT'S OWN CARD (the back of a licence prints "Driving Licence"): it is never
    # called another PAN / voter / licence / passport by its captions; one that is readable is classified as that type
    own_cards = {t.value for t in _MASTHEADS} if doc_type in (DocumentType.UNKNOWN, None) else set()
    for name, rule in (config.get("documents") or {}).items():
        if name == own or name in own_cards or own in (rule.get("ignore_on") or []) or any(w in compact for w in rule.get("unless") or []):
            continue
        score = sum(float(w) for marker, w in (rule.get("text") or {}).items() if marker in compact)
        score += sum(float(w) for marker, w in (rule.get("line") or {}).items() if marker in ends)
        score += sum(float(w) for marker, w in (rule.get("year_line") or {}).items()
                     if any(approx_contains(marker, line, 2) for line in year_lines))
        if score >= float(config.get("needed", 1.0)):
            out.append(str(name))
    wordy = (config.get("wordy_page") or {}).get(own) or {}
    if not out and wordy and len(compact) > int(wordy.get("more_than", 10 ** 9)) \
            and not any(w in compact for w in wordy.get("unless") or []):
        out.append("OTHER_DOCUMENT")
    return out


def other_documents(tokens: list[OCRToken], doc_type: DocumentType) -> list[str]:
    """Every OTHER document on this page: by its own number (_numbered_documents), or by what is printed on it
    (_printed_documents). A page of UNKNOWN type is judged by both too: it may be page 2 of a card's PDF."""
    if not tokens:
        return []
    found = _numbered_documents(tokens, doc_type)
    return found + [name for name in _printed_documents(tokens, doc_type) if name not in found]


def _numbered_documents(tokens: list[OCRToken], doc_type: DocumentType) -> list[str]:
    """The OTHER identity documents whose own identifier is printed on this page: a PAN number on a licence, a
    licence number on a PAN, an EPIC, a passport MRZ. Only structural identifiers count -- never a caption -- so a
    single card does not report itself; [] when the page holds one document."""
    if not tokens:
        return []
    if doc_type in (DocumentType.UNKNOWN, None):
        # a page this agent cannot read as a card can still be an Aadhaar: in an "Aadhaar then PAN" PDF the first page
        # must count as another document, or reading every page would PASS the PAN on page 2 (2026-12-14)
        return ["AADHAAR"] if _aadhaar_number_on_page(tokens) else []
    blob = " ".join(t.text for t in tokens).upper()
    spaced = re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9ऀ-ॿ]", " ", blob)).strip()
    found = {
        DocumentType.PAN: bool(_PAN_NUMBER_RE.search(spaced)),
        DocumentType.VOTER_ID: bool(_EPIC_NUMBER_RE.search(spaced)),
        DocumentType.DRIVING_LICENCE: bool(_DL_NUMBER_WITH_YEAR.search(spaced)),
        DocumentType.PASSPORT: bool(_MRZ_RE.search(blob.replace(" ", ""))),
    }
    out = [t.value for t, hit in found.items() if hit and t is not doc_type]
    # AN e-PAN PRINTS THE LINKED AADHAAR, MASKED, IN ITS OWN TABLE ROW ("Aadhaar Number XXXXXXXX3213", 2026-12-16):
    # on a PAN page a masked number beside that caption is the e-PAN's row, not an Aadhaar card
    compact_blob = re.sub(r"[^A-Z0-9]", "", blob)
    epan_row = (doc_type is DocumentType.PAN and "AADHAARNUMBER" in compact_blob
                and re.search(r"X{4,}\d{4}", compact_blob) is not None
                and not re.search(r"(?<![X\d])\d{4}\s?\d{4}\s?\d{4}(?!\d)", blob))
    if _aadhaar_number_on_page(tokens) and not epan_row:
        out.append("AADHAAR")
    # TWO CARDS OF THE SAME TYPE (review 2026-12-02): two PANs / EPICs / licences of different people -- two DISTINCT
    # numbers of this type, more than two characters apart (one number misread twice is not two cards). The passport
    # is left out: its number is printed and in the MRZ.
    same = {DocumentType.PAN: _PAN_NUMBER_RE, DocumentType.VOTER_ID: _EPIC_NUMBER_RE,
            DocumentType.DRIVING_LICENCE: _DL_NUMBER_WITH_YEAR}.get(doc_type)
    if same is not None:
        numbers = sorted({re.sub(r"[^A-Z0-9]", "", m.group(0)) for m in same.finditer(spaced)})
        if any(sum(a != b for a, b in zip(x, y)) + abs(len(x) - len(y)) > 2
               for i, x in enumerate(numbers) for y in numbers[i + 1:]):
            out.append(doc_type.value)
    return out


#: A phone's status-bar clock at the START of a token ("6:03pm", "12:52 4G VoLTE 85%"), with no date in the token
#: (a gallery caption carries a date and sits at the bottom).
_STATUS_CLOCK = re.compile(r"^\s*\d{1,2}[:.]\d{2}(?:\s*[AaPp]\.?\s*[Mm]\.?)?(?:\s|$)")
_HAS_DATE = re.compile(r"\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{2,4}")
_MASTHEADS = {DocumentType.PAN: _PAN_MARKERS, DocumentType.VOTER_ID: _VOTER_MARKERS,
              DocumentType.DRIVING_LICENCE: _DL_MARKERS, DocumentType.PASSPORT: _PASSPORT_MARKERS}


def shown_on_a_screen(tokens: list[OCRToken], doc_type: DocumentType) -> bool:
    """A phone's status-bar clock ABOVE the document's own masthead: the document was photographed off a phone
    screen (owner 2026-12-01: still a pass, flagged for audit). Only this signal: colour moire and line patterns
    were measured and overlap genuine cards (passport guilloche, black-and-white PAN copies)."""
    markers = [k.upper().replace(" ", "") for k, _ in (_MASTHEADS.get(doc_type) or [])]
    if not tokens or not markers:
        return False
    tops = [t.y0 for t in tokens if any(m in re.sub(r"[^A-Z0-9ऀ-ॿ/]", "", t.text.upper()) for m in markers)]
    if not tops:
        return False
    masthead = min(tops)
    return any(t.y1 <= masthead and _status_clock(t.text) and not _HAS_DATE.search(t.text) for t in tokens)


def _status_clock(text: str) -> bool:
    """A real clock at the start of the token, followed by nothing, am/pm, a space -- or, when the recogniser glued
    the status bar into one token ("12:524GVoLTE85%"), by the battery's percent sign."""
    m = re.match(r"\s*(\d{1,2})[:.](\d{2})(.*)$", text or "")
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return False
    rest = m.group(3)
    return bool(_STATUS_CLOCK.search(text)) or "%" in rest


def classify(tokens: list[OCRToken]) -> tuple[DocumentType, float]:
    """Return (document_type, confidence 0-1)."""
    if not tokens:
        return DocumentType.UNKNOWN, 0.0

    blob = " ".join(t.text for t in tokens).upper()
    compact = re.sub(r"[^A-Z0-9\u0900-\u097F]", "", blob)

    # Structural identifier regexes (PAN/EPIC/MRZ) need real word boundaries
    # to anchor `\b`, but `compact` strips every separator -- including the
    # spaces between OCR tokens -- so the whole blob becomes one unbroken
    # run of word characters. `\b` then only matches at the very start or
    # end of the string, so an identifier sitting anywhere in the middle
    # (the overwhelmingly common case) was silently never matched. This is
    # why two worn Voter ID cards with a perfectly legible EPIC number
    # ("ZAX0399947") scored 0.15-0.25 and were rejected as UNKNOWN: the
    # +0.40 structural boost never fired. `spaced` keeps one space between
    # tokens instead of deleting it, which restores real boundaries.
    spaced = re.sub(r"[^A-Z0-9\u0900-\u097F]", " ", blob)
    spaced = re.sub(r"\s+", " ", spaced).strip()

    pan_score = _score_markers(tuple(_PAN_MARKERS), compact)

    # Structural evidence, independent of caption legibility.
    if _PAN_NUMBER_RE.search(spaced):
        pan_score += 0.45
    dl_score = _score_markers(tuple(_DL_MARKERS), compact)
    passport_score = _score_markers(tuple(_PASSPORT_MARKERS), compact)
    # THE MRZ KEEPS ITS FILLERS. `spaced` turns every non-alphanumeric into a
    # space, '<' included, so the MRZ pattern (which is made of '<') could
    # never match there and a legible MRZ added nothing. Matched on the blob,
    # where the OCR kept the '<' runs ("P<INDKAUSHAL<<SUKHDEEP<<<<").
    if _MRZ_RE.search(blob.replace(" ", "")):
        passport_score += 0.50

    voter_score = _score_markers(tuple(_VOTER_MARKERS), compact)

    # A well-formed EPIC number is strong structural evidence, the same way a
    # PAN number is: three letters and seven digits in that exact shape is not
    # a pattern other identity documents carry.
    if _EPIC_NUMBER_RE.search(spaced):
        voter_score += 0.40

    if _PAN_NUMBER.search(blob.replace(" ", "")):
        pan_score += 0.40
    # The licence number is looked for in the SPACED text too (2026-11-27, real Karnataka Form-7 card): joined
    # without spaces, "DLNo.KA4220200004221DOI:..." has no word boundary after the number, so the +0.25 never
    # fired and an upright card with no "Driving Licence" masthead classified UNKNOWN -- the same \b trap the
    # EPIC comment above describes. Plus the DL-only issuer words from app/config/dl_formats.yaml.
    if _DL_NUMBER.search(blob.replace(" ", "")) or _DL_NUMBER.search(spaced):
        dl_score += 0.25
    dl_score += _score_markers(_dl_config_markers(), compact)

    # A FINANCIAL DOCUMENT IS NOT A PAN CARD. Bank statements, salary slips and
    # ITRs print the holder's PAN number (+0.85), and their own words hit the
    # PAN captions: "Account Number" (0.30) on every statement, "Income Tax"
    # (0.30) on every ITR -- the demo bank statement, the demo salary slip and
    # an ITR all classified as PAN (2026-10-05). A PAN card carries none of
    # the markers below; two of them on one page say it is not a card.
    # ... unless the card itself is there too, beside the statement (its whole masthead, 2026-12-23): two documents
    masthead = _second_config().get("pan_card_masthead") or []
    card_too = bool(masthead) and all(m in compact for m in masthead) and "ASSESSMENTYEAR" not in compact
    if sum(1 for marker in _FINANCIAL_MARKERS if marker in compact) >= 2 and not card_too:
        pan_score = 0.0

    best = max(pan_score, dl_score, voter_score, passport_score)
    if best < 0.30:
        return DocumentType.UNKNOWN, best

    if passport_score == best:
        return DocumentType.PASSPORT, min(1.0, passport_score)
    if voter_score == best:
        return DocumentType.VOTER_ID, min(1.0, voter_score)
    if dl_score == best:
        return DocumentType.DRIVING_LICENCE, min(1.0, dl_score)
    return DocumentType.PAN, min(1.0, pan_score)


__all__ = ["classify"]