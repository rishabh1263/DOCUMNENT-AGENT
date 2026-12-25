"""
Fast document verification.

Answers one question cheaply: is this a readable document of the class the
caller claims it is?

WHAT THIS IS NOT
    It is not an authenticity check. It cannot tell a well-made forgery from a
    genuine card, because that needs photo-level analysis of substrate,
    microprint and security features. Calling this "real or fake" would
    overstate it, and a credit officer relying on that framing would be
    misled.

    What it does catch is the common case: the wrong document uploaded, an
    unreadable scan, a blank page, and an identifier that does not match the
    published format for its type.

There are two verification entry points:

    quick_verify()
        Legacy/public-compatible path. Owns its OCR pass.

    quick_verify_from_tokens()
        Shared-evidence path for the unified Document Agent. The caller owns
        OCR and supplies the already-recognised OCR tokens and optional image.
        This function NEVER invokes OCR.

The shared-evidence path exists so the unified Document Agent can perform:

    upload -> OCR -> classification -> extraction -> verification

without running OCR twice.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import time
from enum import Enum

from pydantic import BaseModel, Field

from app.core.text_match import FUZZY_WINDOW, build_index, caption_matches

logger = logging.getLogger(__name__)


from app.agents.verification import slots as _slots


class DocumentClass(str, Enum):
    PAN = "PAN"
    DRIVING_LICENCE = "DRIVING_LICENCE"
    VOTER_ID = "VOTER_ID"
    PASSPORT = "PASSPORT"
    AADHAAR = "AADHAAR"
    MARK_SHEET = "MARK_SHEET"
    SALE_DEED = "SALE_DEED"
    SALARY_SLIP = "SALARY_SLIP"
    BANK_STATEMENT = "BANK_STATEMENT"
    ITR = "ITR"
    UNKNOWN = "UNKNOWN"


# Captions that identify each class. Checked against compact OCR text and
# scored rather than first-match because document vocabularies overlap.
_MARKERS: dict[DocumentClass, tuple[tuple[str, float], ...]] = {
    DocumentClass.PAN: (
        ("INCOMETAXDEPARTMENT", 0.35),
        ("PERMANENTACCOUNTNUMBER", 0.35),
        ("INCOMETAX", 0.25),
        ("ACCOUNTNUMBER", 0.25),
        ("GOVTOFINDIA", 0.05),
    ),
    DocumentClass.DRIVING_LICENCE: (
        ("DRIVINGLICENCE", 0.40),
        ("DRIVINGLICENSE", 0.40),
        ("AUTHORISATIONTODRIVE", 0.25),
        ("VALIDTILL", 0.10),
        ("DLNO", 0.20),
    ),
    DocumentClass.VOTER_ID: (
        ("ELECTIONCOMMISSIONOFINDIA", 0.35),
        ("ELECTORPHOTOIDENTITYCARD", 0.35),
        # Real cards print the possessive ("ELECTOR'S PHOTO IDENTITY CARD"),
        # which compacts to an extra S mid-caption. The identity classifier in
        # document_agent/classify.py already carries both spellings; this
        # table did not, so the same card scored differently depending on
        # which classifier looked at it.
        ("ELECTORSPHOTOIDENTITYCARD", 0.35),
        ("ELECTIONCOMMISSION", 0.25),
        ("ELECTORSNAME", 0.15),
    ),
    DocumentClass.PASSPORT: (
        ("PASSPORT", 0.30),
        ("REPUBLICOFINDIA", 0.20),
        ("PLACEOFISSUE", 0.15),
    ),
    DocumentClass.AADHAAR: (
        ("UNIQUEIDENTIFICATIONAUTHORITY", 0.35),
        ("AADHAAR", 0.30),
        ("GOVERNMENTOFINDIA", 0.10),
        ("MERAAADHAARMERIPEHCHAN", 0.20),
    ),
    DocumentClass.MARK_SHEET: (
        ("STATEMENTOFMARKS", 0.30),
        ("MARKSHEET", 0.30),
        ("MARKSSTATEMENT", 0.30),
        ("BOARDOFSECONDARYEDUCATION", 0.25),
        ("SECONDARYSCHOOLEXAMINATION", 0.25),
        ("CENTRALBOARDOFSECONDARY", 0.25),
        ("ROLLNO", 0.10),
        ("TOTALMARKS", 0.15),
        ("GRADE", 0.05),
        ("SUBJECT", 0.05),
    ),
    DocumentClass.SALE_DEED: (
        ("SALEDEED", 0.35),
        ("DEEDOFSALE", 0.35),
        ("CONVEYANCEDEED", 0.30),
        ("SUBREGISTRAR", 0.20),
        ("STAMPDUTY", 0.15),
        ("VENDOR", 0.10),
        ("PURCHASER", 0.10),
        ("SCHEDULEOFPROPERTY", 0.20),
    ),
    DocumentClass.SALARY_SLIP: (
        ("SALARYSLIP", 0.35),
        ("PAYSLIP", 0.35),
        ("SALARYSTATEMENT", 0.30),
        ("NETPAY", 0.20),
        ("GROSSSALARY", 0.20),
        ("EARNINGS", 0.10),
        ("DEDUCTIONS", 0.10),
        ("DATEOFJOINING", 0.15),
        # Statutory contractor wage slips (Contract Labour Act FORM XIX).
        # Common for contract-labour applicants and worded nothing like a
        # corporate payslip: "Wage Slip", "Name of Workman", "Basic Wages",
        # "Gross Earning", "Net paid amount". A real sample scored 0.15 on
        # the captions above, fell through to UNKNOWN, and that cost a full
        # OCR pass on a PDF whose text layer was already readable.
        ("WAGESLIP", 0.35),
        ("FORMXIX", 0.30),
        ("NAMEOFWORKMAN", 0.30),
        ("BASICWAGES", 0.25),
        ("NETPAIDAMOUNT", 0.25),
        ("RATEOFDAILYWAGES", 0.25),
        ("GROSSEARNING", 0.20),
    ),
    DocumentClass.BANK_STATEMENT: (
        ("STATEMENTOFACCOUNT", 0.30),
        ("ACCOUNTSTATEMENT", 0.30),
        ("TXNDATE", 0.20),
        ("TRANSACTIONDATE", 0.20),
        ("VALUEDATE", 0.15),
        ("CLOSINGBALANCE", 0.20),
        ("OPENINGBALANCE", 0.15),
        ("WITHDRAWAL", 0.15),
        ("DEPOSIT", 0.10),
        ("NARRATION", 0.15),
        ("DEBIT", 0.10),
        ("CREDIT", 0.10),
        ("BALANCE", 0.10),
        ("ACCOUNTNUMBER", 0.10),
        ("IFSC", 0.15),
        ("BRANCH", 0.05),
    ),
    DocumentClass.ITR: (
        ("INCOMETAXRETURNACKNOWLEDGEMENT", 0.40),
        ("ACKNOWLEDGEMENTNUMBER", 0.25),
        ("ASSESSMENTYEAR", 0.20),
        ("FILEDU", 0.10),
    ),
}


# Identifier formats.
_IDENTIFIERS: dict[DocumentClass, tuple[re.Pattern, str]] = {
    DocumentClass.PAN: (
        re.compile(
            r"\b[A-Z]{3}[ABCFGHLJPTKE][A-Z]\d{4}[A-Z]\b"
        ),
        "five letters, four digits, one letter",
    ),
    DocumentClass.VOTER_ID: (
        # the current EPIC (three letters, seven digits) OR the older state-issued number ("MH/01/002/123456"), which
        # validate.validate_epic already accepts -- 2026-12-04: a genuine voter card came back IDENTIFIER_NOT_FOUND
        re.compile(r"\b[A-Z]{3}\d{7}\b|\b[A-Z]{2,3}\s?/\s?\d{2,3}\s?/\s?\d{2,3}\s?/\s?\d{4,7}\b"),
        "three letters and seven digits (or the older state number, e.g. MH/01/002/123456)",
    ),
    DocumentClass.AADHAAR: (
        re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
        "twelve digits",
    ),
    DocumentClass.PASSPORT: (
        re.compile(r"\b[A-Z]\d{7}\b"),
        "one letter and seven digits",
    ),
    DocumentClass.DRIVING_LICENCE: (
        re.compile(
            r"\b[A-Z]{2}[-\s]?\d{2}[-\s]?\d{4,11}\b"
        ),
        "state code, RTO code and serial",
    ),
}


MIN_TOKENS = 4
MIN_CLASS_SCORE = 0.30

#: MRZ line 2 after compaction: number (letter + 7 digits), its check digit,
#: nationality (3, OCR may read IND as 1N0), DOB + check, sex, expiry + check.
#: MRZ LINE 1 on the RAW text (fillers kept): "P<" then the issuing state and the
#: name, separated and padded by "<" runs. The "<<" separator plus a long filler run
#: is a passport signature no other Indian identity document carries; checked on the
#: raw text because compaction strips every "<". Tolerates a garbled state code.
_MRZ_LINE1 = re.compile(r"P<[A-Z0-9<]{3}[A-Z0-9<]*<<[A-Z0-9<]*<{5,}")
_MRZ_LINE2 = re.compile(r"[A-Z]\d{7}\d[A-Z0-9]{3}\d{6}\d[MF]\d{6}\d")
_MRZ_EXPIRY = re.compile(r"[A-Z]\d{7}\d[A-Z0-9]{3}\d{6}\d[MF](\d{6})(\d)")


def _mrz_expiry(compact: str):
    """
    A passport's expiry FROM ITS MRZ, when the printed caption was not read.
    Trusted only when the expiry's own ICAO check digit verifies (the existing
    parser, document_agent/fields/mrz.py); otherwise None -- never a guess.
    """
    match = _MRZ_EXPIRY.search(compact or "")
    if not match:
        return None
    from app.agents.document_agent.fields import mrz

    expiry, check = match.group(1), match.group(2)
    if not mrz.verify(expiry, check):
        return None
    return mrz.parse_mrz_date(expiry, future_window=True)


def _mrz_expiry_check(detected, compact: str, checks: list, reasons: list) -> None:
    """The passport expiry check from the MRZ, when no caption produced one."""
    if detected is not DocumentClass.PASSPORT or any(
            getattr(c, "name", None) == "document_not_expired" for c in checks):
        return
    expiry = _mrz_expiry(compact)
    if expiry is None:
        # AN MRZ IS THERE BUT ITS EXPIRY DOES NOT VERIFY: said specifically, never
        # passed -- the expiry stays unestablished (no document_not_expired check)
        match = _MRZ_EXPIRY.search(compact or "")
        if match and "MRZ_CHECK_DIGIT_FAILED" not in reasons:
            reasons.append("MRZ_CHECK_DIGIT_FAILED")
        # A PASSPORT WITH NO ESTABLISHED EXPIRY IS NOT A PASS: neither a printed
        # expiry nor a check-digit-verified MRZ expiry was read, so whether it is
        # still valid is unknown -- REVIEW, said as such (never assumed valid)
        if "EXPIRY_NOT_ESTABLISHED" not in reasons:
            reasons.append("EXPIRY_NOT_ESTABLISHED")
        return
    from datetime import date as _date

    valid = expiry >= _date.today()
    checks.append(QuickCheck(name="document_not_expired", passed=valid,
                             detail=f"expiry from the MRZ (check digit verified): {expiry.isoformat()}"))
    if not valid:
        reasons.append("DOCUMENT_EXPIRED")


_SIGNATURE_CAPTIONS = (
    "SIGNATURE",
    "SIGN",
    "HOLDERSSIGNATURE",
    "SIGNATUREOFHOLDER",
    "SIGNATURETHUMB",
    "THUMBIMPRESSION",
    "HASTAKSHAR",
)


def _caption_letters(text) -> str:
    """The letters of an OCR token, for the signature-caption match -- with "SIGNATURE" added when the token is a
    near-miss of it (2026-12-15: "Sigature" on a real PAN was not a caption, so the card's signature was never looked
    at and it went to review). Near-miss: a 7-10 letter stretch at least 80 % like SIGNATURE."""
    import difflib

    letters = re.sub(r"[^A-Z]", "", str(text or "").upper())
    if "SIGN" in letters or len(letters) < 7:
        return letters
    for size in range(7, 11):
        for i in range(0, max(1, len(letters) - size + 1)):
            if difflib.SequenceMatcher(None, letters[i:i + size], "SIGNATURE").ratio() >= 0.8:
                return letters + "SIGNATURE"
    return letters


_SIGNATURE_EXPECTED = {
    DocumentClass.PAN,
    DocumentClass.DRIVING_LICENCE,
    DocumentClass.PASSPORT,
    DocumentClass.VOTER_ID,
}


BLANK_PAGE_TOKENS = 2

POOR_SCAN_CONFIDENCE = 0.55


_EXPIRY_LABELS = {
    DocumentClass.DRIVING_LICENCE: (
        "VALIDTILL",
        "VALIDUPTO",
        "VALIDTO",
        "EXPIRY",
    ),
    DocumentClass.PASSPORT: (
        "DATEOFEXPIRY",
        "VALIDUNTIL",
        "EXPIRY",
    ),
}


_DATE_IN_TEXT = re.compile(
    r"\b(\d{1,2})[-/.](\d{1,2}|[A-Za-z]{3})[-/.](\d{2,4})\b"
)


def _latest_plausible_date(
    text: str,
    expiry_labels: tuple[str, ...] = (),
):
    """
    Find an expiry date anchored to its expiry caption.

    We intentionally do not search the whole document when expiry labels are
    available because birth and issue dates are unrelated to expiry.
    """
    from datetime import date as _date
    from datetime import datetime as _dt

    window = text or ""

    if expiry_labels:
        positions = [
            match.end()
            for label in expiry_labels
            for match in re.finditer(
                re.escape(label),
                window,
                re.IGNORECASE,
            )
        ]

        if not positions:
            return None

        window = " ".join(
            text[position:position + 40]
            for position in positions
        )

    best = None

    for match in _DATE_IN_TEXT.finditer(window):
        raw = "-".join(match.groups())

        for fmt in (
            "%d-%m-%Y",
            "%d-%b-%Y",
            "%d-%m-%y",
            "%d-%b-%y",
        ):
            try:
                parsed = _dt.strptime(
                    raw,
                    fmt,
                ).date()
            except ValueError:
                continue

            if (
                1990
                <= parsed.year
                <= _date.today().year + 60
            ):
                if best is None or parsed > best:
                    best = parsed

            break

    return best


def rotate_enabled() -> bool:
    """Whether to retry a sideways document."""
    return (
        os.getenv(
            "VERIFY_TRY_ROTATIONS",
            "true",
        )
        or "true"
    ).lower() == "true"


def min_confidence() -> float:
    raw = (
        os.getenv("VERIFY_MIN_CONFIDENCE") or ""
    ).strip()

    try:
        return float(raw) if raw else 0.30
    except ValueError:
        return 0.30


def _ink_below(
    image,
    token,
    height_factor: float = 2.2,
) -> float:
    """
    Estimate whether there is ink below a signature caption.

    This detects the presence of marks only. It does not authenticate a
    signature or establish that the marks belong to the document holder.
    """
    try:
        import numpy as np

        top = int(token.y1)
        bottom = int(
            token.y1
            + token.height * height_factor
        )

        caption_width = max(
            1.0,
            token.x1 - token.x0,
            image.width * 0.35,
        )

        left = int(
            max(
                0,
                token.x0 - caption_width * 0.2,
            )
        )

        right = int(
            min(
                image.width,
                token.x1 + caption_width * 1.4,
            )
        )

        if bottom <= top or right <= left:
            return 0.0

        crop = image.convert("L").crop(
            (
                left,
                top,
                right,
                bottom,
            )
        )

        pixels = np.asarray(
            crop,
            dtype="uint8",
        )

        if pixels.size == 0:
            return 0.0

        return float(
            (pixels < 128).sum()
        ) / float(pixels.size)

    except Exception as exc:
        logger.debug(
            "Signature strip could not be measured: %s",
            exc,
        )
        return 0.0


def signature_ink_threshold() -> float:
    raw = (
        os.getenv(
            "VERIFY_SIGNATURE_MIN_INK"
        )
        or ""
    ).strip()

    try:
        return float(raw) if raw else 0.02
    except ValueError:
        return 0.02


def _passed(by_name: dict, name: str) -> bool:
    return name not in by_name or by_name[name].passed


def _readable(by_name: dict) -> bool:
    """Something was actually read: the page is not blank and it is legible."""
    return _passed(by_name, "page_not_blank") and _passed(by_name, "document_legible")


def _could_not_establish(by_name: dict) -> bool:
    """
    "COULD NOT ESTABLISH": a blank or illegible page, or nothing identified on a page
    that could not be read. Not evidence the document is false -> REVIEW, never FAIL
    (unreadable != invalid: a mis-rasterised genuine scan was being rejected, 2026-10-06).
    """
    # a BLANK SIGNATURE SPACE on an ID card goes to a person, never a FAIL (2026-12-03: genuine variants print none)
    return (not _readable(by_name) or not _passed(by_name, "document_class_identified")
            or not _passed(by_name, "signature_not_blank"))


# a date also read WITHOUT its slashes ("05082000" on a small scanned card, 2026-12-16) -- a plausible ddmmyyyy only
_VALUE_LINE = re.compile(r"\d{2}\s*[/-]\s*\d{2}\s*[/-]\s*\d{4}|[A-Z]{5}\s*\d{4}\s*[A-Z]|\b[0-3]\d[01]\d(?:19|20)\d{2}\b")


# ...and the caption misread ("Date of Bith", 2026-12-16)
_DOB_CAPTION = re.compile(r"B[I1]R?TH|BIRT|DATE\s*OF\s*B|\bDOB\b|D\.O\.B|जन्म")
_PRINT_WORDS = re.compile(r"BIRTH|BIRT|BIT|DATE|DAT|NAME|NAM|FATHER|SIGN|INCOME|ACCOUNT|NUMBER|CARD|INDIA|PAN")


def _printed(token) -> bool:
    """Card print (kept out of a signature strip): read with confidence, or a value / a caption word."""
    text = str(getattr(token, "text", "") or "")
    if float(getattr(token, "confidence", 1.0) or 0.0) >= 0.75:
        return True
    return bool(_VALUE_LINE.search(text.upper()) or _PRINT_WORDS.search(re.sub(r"[^A-Z]", "", text.upper())))


def _covered_patches(rgb, *, flat_std=3.0, min_w=0.10, min_h=0.04, min_fill=0.80, min_step=18.0, min_sides=3,
                     work_width=480) -> list:
    """Flat, filled, axis-aligned rectangles with a clear step on >= 3 sides: a sticker / white or black box laid
    over the card (2026-12-21, real PANs with the signature covered). Boxes (x, y, w, h) in image pixels."""
    import cv2
    import numpy as np

    h0, w0 = rgb.shape[:2]
    scale = work_width / float(w0) if w0 > work_width else 1.0
    img = cv2.resize(rgb, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else rgb
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (3, 3), 0).astype(np.float32)
    H, W = g.shape
    m = cv2.boxFilter(g, -1, (7, 7))
    std = np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (7, 7)) - m * m, 0))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((std < flat_std).astype(np.uint8), connectivity=4)
    out, k = [], 4
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue                                  # touches the picture's edge: a margin, not a box on the card
        if w < min_w * W or h < min_h * H or area < min_fill * w * h:
            continue
        level = float(np.median(g[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i]))
        sides = [g[y:y + h, max(0, x - 3 - k):max(0, x - 3)], g[y:y + h, x + w + 3:x + w + 3 + k],
                 g[max(0, y - 3 - k):max(0, y - 3), x:x + w], g[y + h + 3:y + h + 3 + k, x:x + w]]
        if sum(1 for e in sides if e.size and abs(float(np.median(e)) - level) >= min_step) >= min_sides:
            out.append((int(x / scale), int(y / scale), int(w / scale), int(h / scale)))
    return out


def _signature_covered(image, tokens) -> bool:
    """A covered box where the holder signs: from the last printed value (date of birth / PAN number, or the date
    caption) down to the card's bottom. Any failure -> False (the earlier checks decide)."""
    try:
        import numpy as np

        card = _card_tokens([t for t in tokens or [] if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0])
        values = [t for t in card if _VALUE_LINE.search(str(getattr(t, "text", "")).upper())
                  or _DOB_CAPTION.search(str(getattr(t, "text", "")).upper())]
        if image is None or not values:
            return False
        anchor = max(values, key=lambda t: t.y1)
        line = sorted(t.y1 - t.y0 for t in card)[len(card) // 2]
        top = anchor.y0 - 2.5 * line
        left, right = min(t.x0 for t in card), max(t.x1 for t in card)
        # THE SIGNATURE CAPTION, when read, is printed UNDER the signature: a cover starts above it (2026-12-22, a
        # levelled photo: the plain desk below the card, framed by the levelling fill, was taken for a sticker)
        caption = next((t for t in card if any(c in _caption_letters(getattr(t, "text", ""))
                                               for c in _SIGNATURE_CAPTIONS)), None)
        for x, y, w, h in _covered_patches(np.asarray(image.convert("RGB"))):
            inside = max(0.0, min(y + h, image.height) - max(y, top))
            on_card = max(0.0, min(x + w, right) - max(x, left)) >= 0.6 * w   # not the photo around a held card
            near = y <= anchor.y1 + 3 * line                                    # where the holder signs, not below
            if caption is not None and y >= caption.y1 + 0.5 * line:
                # WHOLLY below the caption -- the plain space under the card. Not a box level with it: a real PAN
                # (2026-12-22) had its signature covered beside the "Digitally Signed" note, which reads as a caption
                continue
            if inside >= 0.6 * h and on_card and near:
                return True
        return False
    except Exception:  # noqa: BLE001 - not judged here
        logger.debug("covered-signature check failed", exc_info=True)
        return False


def _signed_below_values(image, tokens) -> bool:
    """A signature on a card whose "Signature" caption the OCR did not read (2026-12-15: 6 of 31 genuine PANs --
    old layouts, phone-screen photos -- went to review for "no signature"). The holder signs below the last printed
    value (the PAN number on the old card, the date of birth on the new): that strip, the card's own printed words
    whited out, judged like a signature upload. Ink there -> signed. Any failure -> False (a person looks)."""
    try:
        import io

        from PIL import ImageDraw

        from app.agents.signature import presence

        card = _card_tokens([t for t in tokens or [] if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0])
        # ...or the DATE-OF-BIRTH CAPTION when its value was not read (2026-12-16: a phone-screen PAN whose date was
        # too blurred to read anchored on the PAN number, two lines higher -- the strip judged was empty, the signature
        # beside "Date of Birth" was never looked at)
        values = [t for t in card if _VALUE_LINE.search(str(getattr(t, "text", "")).upper())
                  or _DOB_CAPTION.search(str(getattr(t, "text", "")).upper())]
        if image is None or not values:
            return False
        anchor = max(values, key=lambda t: t.y1)
        line = sorted(t.y1 - t.y0 for t in card)[len(card) // 2]
        stamp_top = min([t.y0 for t in tokens if t not in card and t.y0 > anchor.y1] or [image.height])
        box = (int(max(0, min(t.x0 for t in card))), int(max(0, anchor.y0 - 0.5 * line)),
               int(min(image.width, max(t.x1 for t in card))), int(min(stamp_top, anchor.y1 + 3.5 * line)))
        if box[2] - box[0] < 20 or box[3] - box[1] < 8:
            return False
        strip = image.convert("RGB").crop(box)
        draw = ImageDraw.Draw(strip)
        for t in card:                       # the card's own print in the strip is not a signature
            # ...but handwriting the OCR turned into a junk word ("kbss/xel" 0.56, "224347" 0.70 on real PANs)
            # is the signature: kept. Print reads >= 0.75 or is a value / caption.
            if t.y1 > box[1] and t.y0 < box[3] and _printed(t):
                draw.rectangle([t.x0 - box[0] - 2, t.y0 - box[1] - 2, t.x1 - box[0] + 2, t.y1 - box[1] + 2],
                               fill="white")
        def judge(picture) -> dict:
            buf = io.BytesIO()
            picture.save(buf, "PNG")
            return presence.check(buf.getvalue(), ocr=lambda grey: (0, 0.0), source="capture")

        blank_codes = (presence.SIGNATURE_PRESENCE_BLANK, presence.SIGNATURE_PRESENCE_DOT,
                       presence.SIGNATURE_PRESENCE_LINE)
        verdict = judge(strip)
        if not (verdict["status"] == presence.REJECTED and any(r in blank_codes for r in verdict["reasons"])):
            return True                                  # ink there (as before)
        if strip.height >= 120:
            return False
        # LOOKS BLANK ON A SMALL STRIP (2026-12-16): a phone-screen PAN's faint signature, 57 px high, merged into one
        # "line" -- twice the size its strokes stood apart. Enlarged once; anything but blank there = signed.
        # (Measured on the 32 real PANs: the upload checker's other verdicts -- cut off, picture, blurred -- are not
        # reliable on a strip of a CARD, so only blank / dot / line decide, as before.)
        from PIL import Image as _Image

        big = judge(strip.resize((strip.width * 2, strip.height * 2), _Image.LANCZOS))
        if not (big["status"] == presence.REJECTED and any(r in blank_codes for r in big["reasons"])):
            return True
        return _signed_beside_birth_date(image, tokens, card, values, line, judge, blank_codes)
    except Exception:  # noqa: BLE001 - not established: a person looks
        logger.debug("signature strip below the values could not be judged", exc_info=True)
        return False


_DATE_VALUE = re.compile(r"\d{2}\s*[/-]\s*\d{2}\s*[/-]\s*\d{4}|\b[0-3]\d[01]\d(?:19|20)\d{2}\b")


def _signed_beside_birth_date(image, tokens, card, values, line, judge, blank_codes) -> bool:
    """THE NEW-DESIGN PAN signs BESIDE the date-of-birth block (2026-12-18: at 1024 px the faint "Signature" caption
    is not read and the strip under the date is empty; the ink sits right of "Date of Birth / 07/04/2005", under the
    father's name). That space: right of the date block's text, from under the line above the date caption down to
    the date's bottom; the card's own print whited out. Only blank / dot / line count as unsigned, as below."""
    from PIL import ImageDraw

    # the date block ONLY: the "Date of Birth" caption and a date -- never the PAN number, which also matches
    # _VALUE_LINE and would move the space up beside the QR code
    dob = [t for t in values if _DOB_CAPTION.search(str(getattr(t, "text", "")).upper())
           or _DATE_VALUE.search(str(getattr(t, "text", "")).upper())]
    if image is None or not dob:
        return False
    top_of_block = min(t.y0 for t in dob)
    # down to the TOP of the date value: the faint printed caption "Signature" sits on the date's line (the OCR does
    # not read it at 1024 px, so it is not whited out -- taken as ink, an unsigned card passed); the ink is above it
    dates = [t for t in dob if _DATE_VALUE.search(str(getattr(t, "text", "")).upper()) and t.y0 >= top_of_block]
    bottom = min(t.y0 for t in dates) if dates else max(t.y1 for t in dob)
    above = [t.y1 for t in card if t.y1 <= top_of_block - 0.2 * line]
    if not above:
        return False
    y0 = max(above) + 0.2 * line                     # under the father's-name line: never up into the QR / photo
    x0 = max(t.x1 for t in dob) + 0.5 * line
    card_width = max(t.x1 for t in card) - min(t.x0 for t in card)
    x1 = min(image.width, x0 + 0.5 * card_width)
    box = (int(x0), int(y0), int(x1), int(min(image.height, bottom)))
    if box[2] - box[0] < 20 or box[3] - box[1] < 8:
        return False
    strip = image.convert("RGB").crop(box)
    draw = ImageDraw.Draw(strip)
    for t in tokens or []:                           # every printed word in that space is the card's, not ink
        if t.y1 > box[1] and t.y0 < box[3] and t.x1 > box[0] and t.x0 < box[2] and _printed(t):
            draw.rectangle([t.x0 - box[0] - 2, t.y0 - box[1] - 2, t.x1 - box[0] + 2, t.y1 - box[1] + 2], fill="white")
    verdict = judge(strip)
    return not (verdict["status"] == "REJECTED" and any(r in blank_codes for r in verdict["reasons"]))


def _apply_signature_policy(image, tokens, checks: list, reasons: list, document_class=None) -> None:
    """THE CARD'S SIGNATURE UNDER THE HRMS RULE (owner 2026-12-02: "hrms ka reference leke docs agent me apply"),
    documents.yaml signature.policy = lenient:

      no signature caption read   -> the signature is not judged at all (no failed check, no reason): an unread
                                     caption is the OCR's limit, not the card's fault
      ink under the caption       -> passes (as before)
      the strip looks blank       -> the strip itself is judged like an HRMS signature upload (presence.check,
                                     lenient): visible (faint pencil, a light stroke) -> passes; blank -> the check
                                     `signature_not_blank` fails and the document goes to REVIEW (could not be
                                     established) -- never a FAIL on this alone

    STRICT keeps the earlier behaviour (an advisory check and reason, never a FAIL by itself)."""
    from app.agents.signature import config as _sig_config

    if _sig_config.policy() != "lenient":
        return
    # A COVERED SIGNATURE (2026-12-21, real PANs: a sticker over the signature space was VERIFIED -- the covered
    # space's edges read as ink): a card that must carry a signature with a box laid over where it signs -> REVIEW
    cls_ = str(getattr(document_class, "value", document_class) or "").upper()
    if cls_ in _sig_config.card_signature_required() and not _sig_config.card_not_judged(
            " ".join(str(getattr(t, "text", "")) for t in tokens or [])) and _signature_covered(image, tokens):
        reasons[:] = [r for r in reasons if r not in ("SIGNATURE_CAPTION_MISSING", "SIGNATURE_STRIP_BLANK")]
        checks[:] = [c for c in checks if c.name not in ("signature_present", "signature_not_blank")]
        checks.append(QuickCheck(name="signature_not_blank", passed=False,
                                 detail="the signature space on the card is covered (masked)"))
        return
    if "SIGNATURE_CAPTION_MISSING" in reasons:
        reasons[:] = [r for r in reasons if r != "SIGNATURE_CAPTION_MISSING"]
        checks[:] = [c for c in checks if c.name != "signature_present"]
        # A CARD THAT MUST CARRY A SIGNATURE (owner 2026-12-15, "sign hona hi chahiye -- manual review me"): no
        # signature on it at all goes to a person (REVIEW), never a pass and never a reject. Not for a variant
        # printed without one (Instant e-PAN, a company PAN -- signature.card_not_judged_*).
        cls = str(getattr(document_class, "value", document_class) or "").upper()
        if cls in _sig_config.card_signature_required() and not _sig_config.card_not_judged(
                " ".join(str(getattr(t, "text", "")) for t in tokens or [])) \
                and not _signed_below_values(image, tokens):
            checks.append(QuickCheck(name="signature_not_blank", passed=False,
                                     detail="no signature found on the card"))
        return
    if "SIGNATURE_STRIP_BLANK" not in reasons or image is None:
        return
    if _sig_config.card_not_judged(" ".join(str(getattr(t, "text", "")) for t in tokens or [])):
        # a variant printed without a holder signature (Instant e-PAN, a company PAN): nothing to judge
        reasons[:] = [r for r in reasons if r != "SIGNATURE_STRIP_BLANK"]
        checks[:] = [c for c in checks if c.name != "signature_present"]
        return
    caption = next((t for t in tokens or [] if any(c in _caption_letters(getattr(t, "text", ""))
                                                    for c in _SIGNATURE_CAPTIONS)), None)
    if caption is None:
        return                   # 2026-12-03: no caption found -> nothing was looked at; never judged blank
    blank = True
    if caption is not None:
        try:
            import io

            from app.agents.signature import presence

            # BOTH SIDES OF THE CAPTION: a PAN prints "Signature" UNDER the signature, a licence or passport above it
            # -- blank only when both strips are blank (a FAIL must never come from looking at the wrong side)
            width = max(1.0, caption.x1 - caption.x0, image.width * 0.35)
            left, right = int(max(0, caption.x0 - width * 0.2)), int(min(image.width, caption.x1 + width * 1.4))
            reach = caption.height * 2.2
            strips = [(left, int(max(0, caption.y0 - reach)), right, int(caption.y0)),
                      (left, int(caption.y1), right, int(min(image.height, caption.y1 + reach)))]
            judged = []
            for box in strips:
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    continue
                buf = io.BytesIO()
                image.crop(box).convert("RGB").save(buf, "PNG")
                verdict = presence.check(buf.getvalue(), ocr=lambda grey: (0, 0.0), source="capture")
                judged.append(verdict["status"] == presence.REJECTED and any(
                    r in (presence.SIGNATURE_PRESENCE_BLANK, presence.SIGNATURE_PRESENCE_DOT,
                          presence.SIGNATURE_PRESENCE_LINE) for r in verdict["reasons"]))
            blank = bool(judged) and all(judged)
        except Exception:  # noqa: BLE001 - not judged: the earlier advisory stands, never a failure
            logger.debug("signature strip re-check failed", exc_info=True)
            return
    if blank:
        checks.append(QuickCheck(name="signature_not_blank", passed=False,
                                 detail="the signature space on the card is blank"))
        return
    reasons[:] = [r for r in reasons if r != "SIGNATURE_STRIP_BLANK"]
    for c in checks:
        if c.name == "signature_present":
            c.passed = True
            c.detail = "a light signature under the caption (lenient policy)"


def _hard_failed(by_name: dict) -> bool:
    """
    FAIL ONLY ON POSITIVE EVIDENCE:
      - the document is expired;
      - it was identified as a DIFFERENT class than requested (a mismatch counts only
        when a class WAS identified -- "requested X, found UNKNOWN" is not a mismatch);
      - it was READ and is no supported document at all (legible meeting notes are the
        wrong document; an illegible scan is not -- that is REVIEW).
    """
    if not _passed(by_name, "document_not_expired"):
        return True
    identified = _passed(by_name, "document_class_identified")
    if not _passed(by_name, "matches_requested_class") and identified:
        return True
    return not identified and _readable(by_name)


def _verdict_from_text_ungated(
    text: str,
    requested_class: str | None,
    started: float,
) -> "QuickVerification":
    """
    Classify and verify a document from an existing text layer.
    """
    compact = re.sub(
        r"[^A-Z0-9]",
        "",
        text.upper(),
    )

    spaced = re.sub(
        r"\s{2,}",
        " ",
        re.sub(
            r"[^A-Z0-9\s/-]",
            " ",
            text.upper(),
        ),
    )

    detected, score = classify(compact, raw=text.upper())

    checks: list[QuickCheck] = [
        QuickCheck(
            name="document_legible",
            passed=True,
            detail=(
                f"{len(text)} characters in the text layer"
            ),
        ),
        QuickCheck(
            name="document_class_identified",
            passed=(
                detected
                is not DocumentClass.UNKNOWN
            ),
            detail=(
                f"{detected.value} "
                f"(score {score})"
            ),
        ),
    ]

    reasons: list[str] = []

    if detected is DocumentClass.UNKNOWN:
        reasons.append(
            "DOC_CLASS_UNRECOGNISED"
        )

    identifier = None

    pattern = _IDENTIFIERS.get(detected)

    if pattern is not None:
        match = pattern[0].search(spaced)

        identifier = (
            match.group(0) if match else (_repaired_pan(detected, spaced) or _repaired_epic(detected, spaced))
        )

        checks.append(
            QuickCheck(
                name="identifier_format_valid",
                passed=identifier is not None,
                detail=(
                    f"found {identifier}"
                    if identifier
                    else (
                        "no value matching "
                        f"{pattern[1]}"
                    )
                ),
            )
        )

        if identifier is None:
            reasons.append(
                "IDENTIFIER_NOT_FOUND"
            )

    if requested_class:
        wanted = (
            requested_class
            .upper()
            .replace("-", "_")
        )

        if wanted not in {
            "AUTO",
            "ANY",
        }:
            # One of the classes the assertion accepts, not one class.
            # ADDRESS_PROOF is a checklist SLOT: a licence, a passport and a
            # voter ID each satisfy it. A plain class name still resolves to
            # itself, so this is no looser -- a PAN against ADDRESS_PROOF is
            # still a mismatch.
            matched = _slots.satisfies(wanted, detected.value)

            checks.append(
                QuickCheck(
                    name="matches_requested_class",
                    passed=matched,
                    detail=(
                        f"requested {wanted}, "
                        f"found {detected.value}"
                    ),
                )
            )

            if not matched:
                reasons.append(
                    "DOC_CLASS_MISMATCH"
                )

    by_name = {
        check.name: check
        for check in checks
    }

    hard = (
        "document_class_identified",
        "matches_requested_class",
    )

    if any(
        not by_name[name].passed
        for name in hard
        if name in by_name
    ):
        status = "FAIL"

    elif "IDENTIFIER_NOT_FOUND" in reasons:
        status = "REVIEW"

    else:
        status = "PASS"

    return QuickVerification(
        document_class=detected,
        requested_class=requested_class,
        status=status,
        confidence=round(
            sum(
                1
                for check in checks
                if check.passed
            )
            / max(1, len(checks)),
            4,
        ),
        checks=checks,
        reason_codes=reasons,
        identifier_found=identifier,
        processing_ms=round(
            (
                time.perf_counter()
                - started
            )
            * 1000,
            2,
        ),
    )


# ==========================================================================
# PAN DOCUMENT IDENTITY
#
# THE FALSE POSITIVE THIS CLOSES. A handwritten page reading "Permanent
# Account Number XYZPQ5678R" was verified as a PAN: PASS. The class came from
# that one caption -- scored twice, since "ACCOUNTNUMBER" sits inside
# "PERMANENTACCOUNTNUMBER" -- and the identifier matched the PAN format. A
# PAN-shaped string is ONE piece of evidence; it says nothing about whether
# the page is a PAN card.
#
# SO IDENTITY IS ESTABLISHED SEPARATELY, from what a PAN card itself carries,
# each anchor counted once:
#
#     issuer          INCOME TAX DEPARTMENT      (required)
#     government      GOVT. OF INDIA
#     number caption  PERMANENT ACCOUNT NUMBER
#     signature       the SIGNATURE caption
#     field labels    FATHER'S NAME / DATE OF BIRTH
#     date of birth   a date -- never a camera's gallery timestamp
#
# and the page must be CARD-SIZED: a card carries 120-170 characters of text
# (measured on every PAN in the sample corpus); a letter or a return that
# quotes a PAN carries over a thousand.
#
# Calibrated on the real cards: every one carries the issuer and at least
# two other anchors. None of this is authenticity -- a genuine-looking card
# still reports authenticity NOT_ESTABLISHED.
# ==========================================================================

_PAN_ANCHORS: dict[str, tuple[str, ...]] = {
    "issuer": ("INCOMETAXDEPARTMENT",),
    "government": ("GOVTOFINDIA",),
    "number_caption": ("PERMANENTACCOUNTNUMBER",),
    "signature": ("SIGNATURE",),
    "field_labels": ("FATHERSNAME", "DATEOFBIRTH"),
}

#: A card's text, with headroom for noisy OCR and a photo overlay.
PAN_CARD_MAX_CHARS = 450
#: THE BACK OF A PAN CARD photographed with its front (one image or a two-page PDF): the back prints a lost-card
#: notice and the issuing service's address -- ~300 more characters. A genuine front + back read 456 > 450 and was
#: REJECTED as "a longer document" (2026-10-16). With the back's own wording present the card is allowed that much
#: more; a long document that merely quotes PAN captions does not print a PAN card's back.
PAN_CARD_BACK_ALLOWANCE = 500
_PAN_BACK_MARKERS = ("IFTHISCARDISLOST", "LOSTCARDISFOUND", "PLEASEINFORMRETURNTO", "PANSERVICESUNIT",
                     "INCOMETAXPANSERVICES", "PROTEANEGOV", "NSDLEGOVERNANCE", "UTIITSL",
                     "UTIINFRASTRUCTURETECHNOLOGY")


def _pan_back_present(compact: str) -> bool:
    return sum(marker in compact for marker in _PAN_BACK_MARKERS) >= 2

#: Anchors beyond the issuer that establish identity.
PAN_MIN_SUPPORTING_ANCHORS = 2

_CARD_DATE = re.compile(r"\b\d{2}[/.\-]\d{2}[/.\-](?:19|20)\d{2}\b(?!\s*\d{1,2}:\d{2})")

ESTABLISHED = "ESTABLISHED"

#: How close an OCR-damaged caption must be: about two character errors in
#: an eleven-letter caption ("GOVTOFINDLA" for "GOVTOFINDIA" is 0.91).
_NEAR_RATIO = 0.82


def _near(caption: str, compact: str) -> bool:
    """Whether some window of the text is within a couple of OCR errors of it."""
    from difflib import SequenceMatcher

    width = len(caption)
    if width < 8 or len(compact) < width - 1:
        return False
    for start in range(0, max(1, len(compact) - width + 2)):
        window = compact[start:start + width]
        if SequenceMatcher(None, caption, window).ratio() >= _NEAR_RATIO:
            return True
    return False


#: an e-PAN: the Income Tax Department's DIGITAL signature on the document (2026-12-16, real e-PAN PDFs)
_EPAN_SIGNED = re.compile(r"DIGITALLYSIGNED|ELECTRONICALLYISSUED|EPANISAVALID|SIGNATURENOTVERIFIED|EPANINCOME")
_PAN_NUMBER = re.compile(r"[A-Z]{5}\d{4}[A-Z]")
_PAN_STRUCTURE_NUMBER = re.compile(r"[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]")
_PAN_STRUCTURE_DATE = re.compile(r"\b[0-3]\d\s*[/-]\s*[01]\d\s*[/-]\s*(?:19|20)\d{2}\b")


def is_epan(text: str) -> bool:
    """An e-PAN document (PDF / print-out): signed digitally by the Income Tax Department, with a PAN on it."""
    compact = re.sub(r"[^A-Z0-9]", "", (text or "").upper())
    return bool(_EPAN_SIGNED.search(compact)) and "INCOMETAX" in compact and bool(_PAN_NUMBER.search(compact))


def pan_identity(text: str) -> tuple[str, str | None, list[str], int]:
    """
    Whether this text is a PAN CARD, not merely a page with a PAN on it.

    Returns (outcome, reason_code, anchors_found, characters). Outcome is
    ESTABLISHED, NOT_PAN (FAIL: nothing a card carries beyond the number and
    at most its caption) or NOT_ESTABLISHED (REVIEW: some evidence, not
    enough).
    """
    upper = (text or "").upper()
    compact = re.sub(r"[^A-Z0-9]", "", upper)
    fuzzy_text = compact[:FUZZY_WINDOW]
    index = build_index(fuzzy_text)
    characters = len(compact)
    card_sized = characters <= PAN_CARD_MAX_CHARS + (PAN_CARD_BACK_ALLOWANCE if _pan_back_present(compact) else 0)

    # TOLERANT ON A CARD, EXACT ON ANYTHING LONGER. A photocopied card reads
    # "GOVT OF INDLA" and "INOOME TAXDEPARTMENT"; demanding exact captions
    # there reviewed a genuine card. Only a card-sized page is searched
    # tolerantly -- a longer one can never be established as a card anyway,
    # and searching it that way would only cost time.
    def found(caption: str) -> bool:
        if caption_matches(caption, compact, fuzzy_text=fuzzy_text, index=index):
            return True
        return card_sized and _near(caption, compact)

    anchors = [
        name for name, captions in _PAN_ANCHORS.items()
        if any(found(c) for c in captions)
    ]
    if _CARD_DATE.search(upper):
        anchors.append("date_of_birth")
    supporting = [a for a in anchors if a != "issuer"]
    # AN e-PAN (2026-12-16): its header is a picture and its notes make it longer than a card -- the Income Tax
    # Department's digital signature + the PAN + a date of birth establish it
    if is_epan(text) and _CARD_DATE.search(upper):
        return ESTABLISHED, None, sorted(set(anchors) | {"issuer", "epan_digital_signature"}), characters

    if "issuer" in anchors and len(supporting) >= PAN_MIN_SUPPORTING_ANCHORS:
        if card_sized:
            return ESTABLISHED, None, anchors, characters
        # The captions of a card, in the text of a longer document.
        return "NOT_ESTABLISHED", "PAN_DOCUMENT_STRUCTURE_INVALID", anchors, characters

    if "issuer" not in anchors and "government" not in anchors and set(anchors) <= {"number_caption"}:
        # A PAN-shaped number with, at most, the words "Permanent Account
        # Number" beside it: nothing a card carries.
        return "NOT_PAN", "DOCUMENT_NOT_PAN", anchors, characters

    return "NOT_ESTABLISHED", "PAN_DOCUMENT_IDENTITY_NOT_ESTABLISHED", anchors, characters


_VERDICT_RANK = {"PASS": 0, "REVIEW": 1, "FAIL": 2}


#: PAN-shaped -- five letters, four digits, a letter -- whatever the holder
#: type in position four.
_PAN_SHAPED = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")

#: How sure OCR must be of a character before it may FAIL a card on it.
_MALFORMED_MIN_CONFIDENCE = 0.95


def _malformed_pan(text: str, tokens) -> str | None:
    """
    A PAN-shaped number that is structurally NOT a PAN, read with certainty.

    From a PDF's own text layer the characters are exact. From OCR only a
    whole token read at 0.95 or better counts: below that, "D" for "P" is a
    misread as likely as a malformed card, and a misread is REVIEW's to
    catch, not FAIL's.
    """
    from app.agents.verification.rules import PAN_STRUCTURE

    if tokens is None:
        candidates = re.findall(r"\b[A-Z]{5}\d{4}[A-Z]\b", (text or "").upper())
    else:
        candidates = [
            re.sub(r"[^A-Z0-9]", "", str(getattr(t, "text", "") or "").upper())
            for t in tokens
            if float(getattr(t, "confidence", 0.0) or 0.0) >= _MALFORMED_MIN_CONFIDENCE
        ]
    for candidate in candidates:
        if _PAN_SHAPED.match(candidate) and not PAN_STRUCTURE.match(candidate):
            return candidate
    return None



# OCR's letter / digit confusions, undone ONLY where the PAN format leaves no doubt: positions 1-5 and 10 are
# letters, 6-9 digits. Measured 2026-10-16: genuine PANs read "CLVPK48971" (the final I as 1) were REJECTED as
# IDENTIFIER_NOT_FOUND while the extractor, which repairs by position, read them right.
_PAN_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
_PAN_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}


_EPIC_STRICT = re.compile(r"[A-Z]{3}\d{7}")


def _repaired_epic(detected, spaced: str) -> str | None:
    """A 10-character word that becomes a current EPIC (three letters, seven digits) once each position holds its own
    kind of character (OCR's O/0, I/1, S/5, B/8, Z/2 ...); None otherwise. Never changes a letter into another letter
    or a digit into another digit -- the PAN repair's rule (2026-12-04, voter IDENTIFIER_NOT_FOUND)."""
    if detected is not DocumentClass.VOTER_ID:
        return None
    for word in re.findall(r"[A-Z0-9]{10}", (spaced or "").upper()):
        fixed = "".join(_PAN_TO_LETTER.get(c, c) if i < 3 else _PAN_TO_DIGIT.get(c, c) for i, c in enumerate(word))
        if fixed != word and _EPIC_STRICT.fullmatch(fixed):
            return fixed
    return None


def _repaired_pan(detected, spaced: str) -> str | None:
    """A PAN-length word that becomes a valid PAN once each position holds its own kind of character; None
    otherwise. Never changes a letter into another letter or a digit into another digit."""
    if detected is not DocumentClass.PAN:
        return None
    strict = _IDENTIFIERS[DocumentClass.PAN][0]
    for word in re.findall(r"[A-Z0-9]{10}", (spaced or "").upper()):
        fixed = "".join(_PAN_TO_LETTER.get(c, c) if i in (0, 1, 2, 3, 4, 9) else _PAN_TO_DIGIT.get(c, c)
                        for i, c in enumerate(word))
        if fixed != word and strict.fullmatch(fixed):
            return fixed
    return None

_PAN_RIGHT_HEADER = re.compile(r"GOVT|GOVERNMENT|OFINDIA")
_PAN_LEFT_HEADER = re.compile(r"INCOMETAX|PERMANENTACCOUNTNUMBER")
_PAN_DATE = re.compile(r"\d{2}\s*[/.-]\s*\d{2}\s*[/.-]\s*\d{4}")
# A cut runs THROUGH the print: the nearest text sits within this share of a text line's height of the frame edge.
_PAN_EDGE_MARGIN = 0.35
# A WHOLE card in the frame (2026-11-13): a PAN is 85.6 x 54 mm (1.59 : 1); a left half is about 0.8 : 1. A frame at
# least this wide for its height, with the text running across at least this share of it, shows the right side --
# a "GOVT. OF INDIA" the OCR did not read there is a missed header, not a cut card (owner's scanned PAN PDF,
# 1024 x 628, text to x = 964, was REJECTED as a left half).
_PAN_WHOLE_ASPECT = 1.3
_PAN_WHOLE_TEXT_SPAN = 0.8


#: a camera app's stamp burnt into the photo: "17-06-2026 13:46 Someplace" (date + time, usually along an edge)
_CAMERA_STAMP = re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\s*,?\s*\d{1,2}:\d{2}")
_STAMP_DATE = re.compile(r"\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b")
_STAMP_TIME = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp][Mm])?\s*$")


def _card_tokens(toks: list) -> list:
    """The tokens of the CARD: the line a camera stamp is on (date + time) is the camera's, not the card's, and must
    not decide whether the card is cut (2026-12-15: two whole PANs photographed with a stamp along the bottom were
    read as "cut at the bottom")."""
    def same_line(a, b) -> bool:
        return a.y0 <= (b.y0 + b.y1) / 2 <= a.y1 or b.y0 <= (a.y0 + a.y1) / 2 <= b.y1

    def text(t) -> str:
        return str(getattr(t, "text", "") or "")

    # the date and the time as ONE token, or as two tokens on one line (an enhanced / rotated pass splits them)
    stamps = [t for t in toks if _CAMERA_STAMP.search(text(t))
              or (_STAMP_DATE.search(text(t)) and any(_STAMP_TIME.search(text(o)) for o in toks
                                                       if o is not t and same_line(o, t)))]
    if not stamps:
        return toks
    top = min(t.y0 for t in toks)
    bottom = max(t.y1 for t in toks)
    drop = set()
    for s in stamps:
        # the stamp is a BAND along an edge ("17-06-2026 13:46" over "Someplace"): from its line to that edge
        if (s.y0 + s.y1) / 2 >= (top + bottom) / 2:
            drop |= {id(t) for t in toks if (t.y0 + t.y1) / 2 >= s.y0}
        else:
            drop |= {id(t) for t in toks if (t.y0 + t.y1) / 2 <= s.y1}
    kept = [t for t in toks if id(t) not in drop]
    return kept if len(kept) >= 3 else toks


def pan_card_incomplete(tokens, image_size) -> str | None:
    """Why this PAN photo shows only PART of the card, or None when nothing says so (2026-10-16).

    MEASURED on 9 real and 48 synthetic full PANs (every quality) against left / right / top / bottom halves and a
    cut-off bottom quarter. Two signals, each with no false alarm on a full card:
      * "GOVT. OF INDIA" (the top-right header) read on 9 / 9 real and 48 / 48 synthetic full cards. Missing while
        the top-left header IS read -> the right side of the card is not in the image (a left half: every field of
        a PAN sits on its left, so a left half used to pass with all four fields).
      * a required printed value missing (the date of birth or the PAN) AND text running into the top or bottom edge
        -> the card is cut there. Margins alone are NOT used: tight black-and-white scans put text at the edge.
    Neither header read at all is a poor read, not a cut card: the normal REVIEW handles it."""
    toks = _card_tokens([t for t in tokens or [] if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0])
    if len(toks) < 3 or not image_size:
        return None
    raw = " ".join(str(getattr(t, "text", "") or "") for t in toks)
    if is_epan(raw):
        return None                                   # an e-PAN document, not a photo of a card: nothing to be cut
    compact = re.sub(r"[^A-Z]", "", raw.upper())
    left = bool(_PAN_LEFT_HEADER.search(compact)) or "आयकर" in raw
    right = bool(_PAN_RIGHT_HEADER.search(compact)) or "सरकार" in raw
    if left and not right:
        width, tall = float(image_size[0] or 0), float(image_size[1] or 0)
        whole = (tall > 0 and width / tall >= _PAN_WHOLE_ASPECT
                 and max(t.x1 for t in toks) / width >= _PAN_WHOLE_TEXT_SPAN)
        if not whole:
            return "the right side of the card (GOVT. OF INDIA) is not in the image"
    height = sorted(t.y1 - t.y0 for t in toks)[len(toks) // 2] or 1.0
    # THE MIRROR CASE (2026-12-04, owner: "half cut pan diya tha" -> REJECTED for a missing field, every check PASS):
    # the RIGHT part of a card whose left side is cut off. "GOVT. OF INDIA" is read, "INCOME TAX DEPARTMENT" is not,
    # and the text runs into the LEFT edge of the image (the cut) -- a whole card has a margin there, and a full card
    # whose left header was merely misread keeps its left margin, so it is not flagged.
    income_tax = bool(re.search(r"INCOMETAX", compact)) or "आयकर" in raw
    if right and not income_tax and min(t.x0 for t in toks) / height < _PAN_EDGE_MARGIN:
        return "the left side of the card (INCOME TAX DEPARTMENT) is not in the image"
    top = min(t.y0 for t in toks) / height
    bottom = (image_size[1] - max(t.y1 for t in toks)) / height
    # the PAN as OCR prints it OR once each position holds its own kind of character (2026-12-15: a clear card whose
    # "ABCPI1234F" was read "ABCP11234F" counted as "PAN missing" and, with a camera time-stamp at the bottom edge,
    # was REJECTED as a cut card)
    plain = re.sub(r"[^A-Z0-9]", "", raw.upper())
    has_pan = bool(re.search(r"[A-Z]{5}\d{4}[A-Z]", plain)) or _repaired_pan(DocumentClass.PAN, raw) is not None
    # THE TOP CUT OFF (2026-12-22): neither header (INCOME TAX DEPARTMENT, GOVT. OF INDIA) is read and the first line
    # runs into the top edge -- a card with its top in the image keeps a margin above its header
    if not income_tax and not right and top < 1.0:
        return "the top of the card (INCOME TAX DEPARTMENT / GOVT. OF INDIA) is not in the image"
    if (not _PAN_DATE.search(raw) or not has_pan) and min(top, bottom) < _PAN_EDGE_MARGIN:
        return "the card is cut at the " + ("bottom" if bottom <= top else "top") + " and printed values are missing"
    return None


def _pan_values_missing(tokens, image_size=None) -> str | None:
    """A PAN whose BOTH headers are read (it is a PAN card, its top is in the image) but whose date of birth is not,
    AND whose text runs into the bottom edge of the image: the lower part of the card is cut off (2026-12-04, owner:
    a half-cut PAN came back with only REQUIRED_FIELD_MISSING and every check PASS). Says so; never FAILs on its own.

    2026-12-15 (owner: "jo chahiye vo mila to pass"): a whole card whose date of birth is only UNREADABLE -- glare, a
    finger, a phone screen's reflection -- keeps a margin below its text and is not flagged; the date of birth is not
    a required PAN field (PAN number + name are)."""
    toks = _card_tokens([t for t in tokens or [] if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0])
    if len(toks) < 3:
        return None
    raw = " ".join(str(getattr(t, "text", "") or "") for t in toks)
    compact = re.sub(r"[^A-Z]", "", raw.upper())
    headers = (bool(re.search(r"INCOMETAX", compact)) or "आयकर" in raw) and \
        (bool(_PAN_RIGHT_HEADER.search(compact)) or "सरकार" in raw)
    if not headers or _PAN_DATE.search(raw):
        return None
    if image_size:
        height = sorted(t.y1 - t.y0 for t in toks)[len(toks) // 2] or 1.0
        bottom = (float(image_size[1]) - max(t.y1 for t in toks)) / height
        if bottom >= _PAN_EDGE_MARGIN:
            return None                 # a margin below the text: the card is whole, the date only unread
    return "the date of birth is not in the image: the card may be cut or unclear -- upload the whole card"


def _pan_photo_missing(image, text: str, alt_image=None) -> bool | None:
    """True: a PAN that must carry its holder's photograph shows none; None: not judged (no image, switched off, a
    non-individual PAN, a minor's card, or the detector could not run). documents.yaml PAN photo_required."""
    from app.agents.signature import config as _sig_config
    from app.agents.verification.rules import _rules_section

    entry = ((_rules_section().get("documents", {}) or {}).get("PAN") or {})
    if image is None or not entry.get("photo_required"):
        return None
    if _sig_config.card_not_judged(text) and not re.search(r"e-?PAN|e-Permanent", text or "", re.I):
        return None                                   # a company / firm / trust PAN: no photograph by design
    under = entry.get("photo_exempt_under_age")
    if under:
        from datetime import date

        for d, m, y in re.findall(r"\b(\d{2})/(\d{2})/(\d{4})\b", text or ""):
            try:
                born = date(int(y), int(m), int(d))
            except ValueError:
                continue
            today = date.today()
            if today.year - born.year - ((today.month, today.day) < (born.month, born.day)) < int(under):
                return None
    # A MINOR'S CARD (2026-12-21, 3 real PANs went to REVIEW "photo missing"): issued while the holder was a minor, it
    # prints "MINOR" where the photograph goes -- no photograph by design, also after the holder has come of age
    if re.search(r"\bMINOR\b", text or "", re.I):
        return None
    from app.agents.document_agent.face_presence import face_present

    found = face_present(image)
    if not found and alt_image is not None and alt_image is not image:
        # the OCR image that won (levelled / turned upright) -- a tilted upload hides an upright face (2026-12-22)
        again = face_present(alt_image)
        found = again if again is not None else found
    return None if found is None else not found


#: the labels a WHOLE driving licence front carries (any state's layout): the validity and the address parts
_DL_VALID = re.compile(r"VALID|VALIDITY|\bNT\b|\bTR\b|TILL|UPTO|EXPIR")
_DL_ADDRESS = re.compile(r"ADD|ADDRESS|\bPIN\b|\b\d{6}\b")
_DL_LABELS = {
    "valid": _DL_VALID, "issue": re.compile(r"ISSUE|\bDOI\b"), "dob": re.compile(r"BIRTH|\bDOB\b|D\.O\.B"),
    "name": re.compile(r"\bNAME\b"), "address": _DL_ADDRESS,
    "relation": re.compile(r"S/?D/?W|SON|DAUGHTER|WIFE|FATHER|GUARDIAN|S/O|D/O|W/O|C/O"),
    "blood": re.compile(r"BLOOD|ORGAN|DONOR"), "sign": re.compile(r"SIGN|HOLDER"),
    "class": re.compile(r"\bCOV\b|LMV|MCWG|MCW|TRANS|VEHICLE|CLASS"),
}


def dl_card_incomplete(tokens, image_size=None) -> tuple[str | None, bool]:
    """(why the licence is not whole, cut for sure) -- (None, False) for a whole card or a poor read.

    MEASURED 2026-12-16 on 10 real + 6 synthetic licences cut in four halves: every whole card read clearly carries
    BOTH a validity and an address label; a top half loses both, a left / right half runs its text into the cut edge.
      * CUT FOR SURE (-> FAIL): text runs into an edge (within _PAN_EDGE_MARGIN of a line height) AND at most 4 of the
        licence's 9 label groups are read -- a whole card shows 5-8.
      * PART MISSING (-> REVIEW): neither the validity nor the address label is read on a card that is otherwise read
        (at least 3 label groups) -- the lower part is not in the image, or unreadable: a person / a retake decides.
    Fewer than 6 tokens or 2 label groups: a poor read, not judged here (the normal REVIEW handles it)."""
    toks = _card_tokens([t for t in tokens or [] if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0])
    if len(toks) < 6 or not image_size:
        return None, False
    raw = " ".join(str(getattr(t, "text", "") or "") for t in toks).upper()
    groups = [g for g, rx in _DL_LABELS.items() if rx.search(raw)]
    if len(groups) < 2:
        return None, False
    width, height = float(image_size[0] or 0), float(image_size[1] or 0)
    line = sorted(t.y1 - t.y0 for t in toks)[len(toks) // 2] or 1.0
    margins = {"top": min(t.y0 for t in toks) / line, "bottom": (height - max(t.y1 for t in toks)) / line,
               "left": min(t.x0 for t in toks) / line, "right": (width - max(t.x1 for t in toks)) / line}
    side = min(margins, key=margins.get)
    if margins[side] < _PAN_EDGE_MARGIN and len(groups) <= 4:
        return f"the licence is cut at the {side}: its text runs into the edge and most of it is not in the image", True
    if len(groups) >= 3 and "valid" not in groups and "address" not in groups:
        return "the validity and the address are not on the image: the licence may be cut -- upload the whole card", False
    return None, False


def _gate_dl(result: "QuickVerification", tokens=None, image_size=None, image=None) -> "QuickVerification":
    """A DRIVING LICENCE: the whole card (dl_card_incomplete) and the holder's photograph (documents.yaml
    DRIVING_LICENCE photo_required). Only ever downgrades: a cut card FAILs, a part / the photo missing is a REVIEW."""
    from app.agents.verification.rules import _rules_section

    entry = ((_rules_section().get("documents", {}) or {}).get("DRIVING_LICENCE") or {})
    if entry.get("card_complete_check", True) and tokens and image_size:
        why, cut = dl_card_incomplete(tokens, image_size)
        result.checks.append(QuickCheck(name="dl_card_complete", passed=why is None,
                                        detail=why or "whole licence in the image"))
        if why:
            if "DL_CARD_INCOMPLETE" not in result.reason_codes:
                result.reason_codes.append("DL_CARD_INCOMPLETE")
            want = "FAIL" if cut else "REVIEW"
            if _VERDICT_RANK.get(want, 0) > _VERDICT_RANK.get(result.status, 0):
                result.status = want
    if entry.get("photo_required") and image is not None:
        from app.agents.document_agent.face_presence import face_present

        found = face_present(image)
        if found is not None:
            result.checks.append(QuickCheck(name="photo_present", passed=found,
                                            detail="the holder's photograph is on the licence" if found
                                            else "no photograph found on the licence"))
            if not found:
                if "DL_PHOTO_MISSING" not in result.reason_codes:
                    result.reason_codes.append("DL_PHOTO_MISSING")
                if _VERDICT_RANK.get("REVIEW", 0) > _VERDICT_RANK.get(result.status, 0):
                    result.status = "REVIEW"
    return result


def _gate_pan(result: "QuickVerification", text: str,
              tokens=None, image_size=None, image=None, alt_image=None) -> "QuickVerification":
    """Apply the identity gate to a PAN verdict (and a driving licence's, _gate_dl). Only ever downgrades."""
    if result.document_class is DocumentClass.DRIVING_LICENCE:
        return _gate_dl(result, tokens, image_size, image)
    if result.document_class is not DocumentClass.PAN:
        return result

    incomplete = pan_card_incomplete(tokens, image_size) if tokens and image_size else None
    partial = None if incomplete else _pan_values_missing(tokens, image_size)
    result.checks.append(QuickCheck(name="pan_card_complete", passed=incomplete is None and partial is None,
                                    detail=incomplete or partial or "whole card in the image"))
    if incomplete or partial:
        if "PAN_CARD_INCOMPLETE" not in result.reason_codes:
            result.reason_codes.append("PAN_CARD_INCOMPLETE")
    if incomplete:
        result.status = "FAIL"
    elif partial and _VERDICT_RANK.get("REVIEW", 0) > _VERDICT_RANK.get(result.status, 0):
        result.status = "REVIEW"        # a person (or a retake) decides; a genuine but unclear card is never FAILED here

    missing_photo = _pan_photo_missing(image, text, alt_image)
    if missing_photo is not None:
        result.checks.append(QuickCheck(name="photo_present", passed=not missing_photo,
                                        detail="no photograph found on the card" if missing_photo
                                        else "the holder's photograph is on the card"))
        if missing_photo:
            if "PAN_PHOTO_MISSING" not in result.reason_codes:
                result.reason_codes.append("PAN_PHOTO_MISSING")
            if _VERDICT_RANK.get("REVIEW", 0) > _VERDICT_RANK.get(result.status, 0):
                result.status = "REVIEW"      # manual review (owner 2026-12-15), never a reject on this alone

    outcome, code, anchors, characters = pan_identity(text)
    result.checks.append(QuickCheck(
        name="pan_document_identity",
        passed=outcome == ESTABLISHED,
        detail=(f"anchors: {', '.join(anchors) or 'none'}; "
                f"{characters} characters of text"),
    ))
    if outcome != ESTABLISHED:
        if code and code not in result.reason_codes:
            result.reason_codes.append(code)
        floor = "FAIL" if outcome == "NOT_PAN" else "REVIEW"
        if _VERDICT_RANK.get(floor, 0) > _VERDICT_RANK.get(result.status, 0):
            result.status = floor
    elif result.identifier_found is None:
        # A PAN CARD WHOSE NUMBER IS NOT A PAN. With no valid identifier on
        # an established card, a PAN-shaped number read with certainty but
        # breaking the structure (an invalid holder type in position four)
        # is a malformed card -- FAIL, not a request to look again.
        malformed = _malformed_pan(text, tokens)
        if malformed:
            result.checks.append(QuickCheck(
                name="pan_structure_valid", passed=False,
                detail=f"{malformed} is PAN-shaped but not a valid PAN"))
            if "PAN_STRUCTURE_INVALID" not in result.reason_codes:
                result.reason_codes.append("PAN_STRUCTURE_INVALID")
            result.status = "FAIL"
    result.confidence = round(
        sum(1 for c in result.checks if c.passed) / max(1, len(result.checks)), 4)
    return result


def quick_verify_from_tokens(
    tokens,
    image=None,
    requested_class: str | None = None,
    classification: "tuple[DocumentClass, float] | None" = None,
    photo_image=None,
) -> "QuickVerification":
    """The structural verdict, with PAN identity established separately. `photo_image`: the page as uploaded (turned
    upright) for the holder-photograph check -- `image` is the OCR pass that won, whose token coordinates the other
    checks measure, but whose contrast-boosted copy can hide the photograph (2026-12-16)."""
    result = _quick_verify_from_tokens(
        tokens, image=image, requested_class=requested_class,
        classification=classification)
    text = " ".join(str(getattr(t, "text", "") or "") for t in (tokens or []))
    _cut_pan_not_a_mismatch(result, text, requested_class)
    return _gate_pan(result, text, tokens or [], getattr(image, "size", None),
                     photo_image if photo_image is not None else image,
                     alt_image=image if photo_image is not None else None)


# print only a PAN carries: its title ("Permanent Account Number Card", even its tail "...umber Card"), its department,
# and the ABBREVIATED "GOVT. OF INDIA" (an Aadhaar prints "Government of India" in full)
_PAN_ONLY_PRINT = re.compile(r"PERMANENTACCOUNT|INCOMETAX|UMBERCARD|GOVTOFIND")


def _cut_pan_not_a_mismatch(result: "QuickVerification", text: str, requested_class: str | None) -> None:
    """A PAN asked for, no class recognised, but print only a PAN carries is on the page: a PART of a PAN (the card cut
    off), said as PAN_CARD_INCOMPLETE -- never "not the document asked for" (2026-12-22, owner: a cut card's reason was
    wrong). A whole other document (an Aadhaar) carries none of this print and keeps its mismatch."""
    wanted = str(requested_class or "").strip().upper().replace("-", "_")
    if wanted != "PAN" or result.document_class is not DocumentClass.UNKNOWN:
        return
    upper = str(text or "").upper()
    compact = re.sub(r"[^A-Z]", "", upper)
    plain = re.sub(r"[^A-Z0-9]", "", upper)
    pan_print = (bool(re.search(r"[A-Z]{5}\d{4}[A-Z]", plain)) or bool(_PAN_ONLY_PRINT.search(compact))
                 or "आयकर" in text or "स्थायी लेखा" in text
                 or ("SIGNATURE" in compact and ("FATHERSNAME" in compact or "DATEOFBIRTH" in compact)))
    if not pan_print or "AADHAAR" in compact or "AADHAR" in compact or "UNIQUEIDENTIFICATION" in compact:
        return
    result.reason_codes = [r for r in result.reason_codes
                           if r not in ("DOC_CLASS_UNRECOGNISED", "DOC_CLASS_MISMATCH")] + ["PAN_CARD_INCOMPLETE"]
    for check in result.checks:
        if check.name == "matches_requested_class":
            check.passed = True
            check.detail = "part of a PAN card (the rest is cut off)"
    result.checks.append(QuickCheck(name="pan_card_complete", passed=False,
                                    detail="only part of the PAN card is in the image"))
    result.status = "FAIL"


def _verdict_from_text(
    text: str,
    requested_class: str | None,
    started: float,
) -> "QuickVerification":
    """The text-layer verdict, with PAN identity established separately."""
    return _gate_pan(
        _verdict_from_text_ungated(text, requested_class, started), text)


class QuickCheck(BaseModel):
    name: str
    passed: bool
    detail: str | None = None


class QuickVerification(BaseModel):
    """
    A fast structural verdict.

    `status` is PASS, FAIL or REVIEW.

    `authenticity_checked` is always False so callers cannot interpret a
    structural PASS as proof that a document is genuine.
    """

    document_class: DocumentClass
    requested_class: str | None = None
    status: str
    confidence: float = 0.0
    authenticity_checked: bool = False
    checks: list[QuickCheck] = Field(
        default_factory=list
    )
    reason_codes: list[str] = Field(
        default_factory=list
    )
    identifier_found: str | None = None
    processing_ms: float = 0.0
    note: str = (
        "Structural verification only: document class, "
        "legibility and identifier format. This does not "
        "establish authenticity."
    )
    retry_hint: str | None = None


@functools.lru_cache(maxsize=1)
def _config_markers() -> dict:
    """Extra class captions from config (financial_documents.yaml class_markers), added to _MARKERS."""
    try:
        import yaml
        from pathlib import Path as _Path

        path = _Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
        raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("class_markers") or {}
    except Exception:  # noqa: BLE001 - no config: the built-in markers only, as before
        return {}
    out: dict = {}
    for name, items in raw.items():
        try:
            cls = DocumentClass[str(name)]
        except KeyError:
            continue
        out[cls] = tuple((str(m).upper(), float(w)) for m, w in (items or []))
    return out


def _marker_hits(
    markers: tuple[tuple[str, float], ...],
    text: str,
    index: set[str] | None = None,
    fuzzy_text: str | None = None,
) -> float:
    """
    Score document markers against OCR text.

    Exact substring matching is preferred. For long markers a fuzzy fallback
    catches common OCR corruption in long captions.
    """
    total = 0.0

    for marker, weight in markers:
        if caption_matches(
            marker,
            text,
            fuzzy_text=fuzzy_text,
            index=index,
        ):
            total += weight

    return total


def classify(
    text_compact: str,
    raw: str = "",
) -> tuple[DocumentClass, float]:
    """
    Score every supported document class and return the strongest match.
    """
    # One trigram index screens every caption in every class. Rebuilding it
    # per marker would cost more than the matching it saves.
    fuzzy_text = text_compact[:FUZZY_WINDOW]
    index = build_index(fuzzy_text)

    extra = _config_markers()
    scores = {
        cls: _marker_hits(
            markers + extra.get(cls, ()),
            text_compact,
            index,
            fuzzy_text,
        )
        for cls, markers in _MARKERS.items()
    }

    # THE MRZ, STRUCTURALLY. A passport's second MRZ line survives compaction
    # (the '<' fillers go, the fixed shape stays): document number, check
    # digit, nationality, date of birth + check, sex, expiry + check. Its
    # captions ("PASSPORT") are often what OCR garbles on a real scan, while
    # the OCR-B MRZ reads cleanly -- without this a legible MRZ counted for
    # nothing and the passport was rejected as unrecognised.
    if _MRZ_LINE2.search(text_compact):
        scores[DocumentClass.PASSPORT] = scores.get(DocumentClass.PASSPORT, 0.0) + 0.50
    # LINE 1 TOO: measured on the 30 passport samples, 7 were UNRECOGNISED --
    # among them a perfectly read line 1 ("P<INDNAGOOR<GANI<<SYED...") whose line 2
    # lost its nationality to OCR, and one whose state code read as "120V".
    if raw and _MRZ_LINE1.search(raw.replace(" ", "")):
        scores[DocumentClass.PASSPORT] = scores.get(DocumentClass.PASSPORT, 0.0) + 0.40
    # A PAN CARD BY ITS STRUCTURE (2026-12-21, a real PAN photo whose header captions were lost to glare: number, name,
    # father and date of birth all read, class score 0.0 -> REJECTED). A PAN-format number (4th letter a holder type)
    # with the father's-name caption and a date of birth is printed together only on a PAN card: an ITR / Form 16 has
    # the number but no father's caption, a voter ID / licence the captions but no PAN.
    if (_PAN_STRUCTURE_NUMBER.search(text_compact) and "FATHERSNAME" in text_compact
            and ("DATEOFBIRTH" in text_compact or _PAN_STRUCTURE_DATE.search(raw or ""))):
        scores[DocumentClass.PAN] = scores.get(DocumentClass.PAN, 0.0) + 0.35

    best = max(
        scores,
        key=scores.get,
    )

    score = min(
        1.0,
        scores[best],
    )

    if score < MIN_CLASS_SCORE:
        return (
            DocumentClass.UNKNOWN,
            round(score, 4),
        )

    return (
        best,
        round(score, 4),
    )


def _pdf_head_text(
    path: str,
    pages: int = 2,
) -> str:
    """
    Extract text from the first pages of a PDF when a text layer exists.
    """
    try:
        from pypdf import PdfReader

        reader = PdfReader(path)

        return "\n".join(
            (
                page.extract_text()
                or ""
            )
            for page in reader.pages[:pages]
        )

    except Exception as exc:
        logger.debug(
            "Could not read PDF text layer: %s",
            exc,
        )
        return ""


def _quick_verify_from_tokens(
    tokens,
    image=None,
    requested_class: str | None = None,
    classification: tuple[DocumentClass, float] | None = None,
) -> QuickVerification:
    """
    Verify an already-OCR'd document without running OCR again.

    This is the shared-evidence verification path used by the unified
    Document Agent workflow.

    Parameters
    ----------
    tokens:
        OCRToken-compatible objects. Each token must expose `text` and
        `confidence`; signature verification additionally uses x0/x1/y1/
        height when an image is supplied.

    image:
        Optional PIL image corresponding to the supplied OCR tokens. Used
        only for signature-ink measurement.

    requested_class:
        Optional caller-supplied document class.

    classification:
        Optional (class, score) the caller already computed from these same
        tokens. Classification is the most expensive step here, and the
        unified workflow needs the answer before this call in order to route
        identity against financial -- so without this it was paid twice per
        request on identical text.

    IMPORTANT
    -------
    This function NEVER invokes the OCR engine.

    The unified workflow can therefore do:

        OCR once
            -> classification
            -> extraction
            -> verification

    using the same OCR evidence.
    """
    started = time.perf_counter()

    try:
        if tokens is None:
            tokens = []

        # ---------------------------------------------------------------
        # Basic text preparation
        # ---------------------------------------------------------------
        raw_text = " ".join(
            str(
                getattr(
                    token,
                    "text",
                    "",
                )
                or ""
            )
            for token in tokens
        ).upper()

        compact = re.sub(
            r"[^A-Z0-9]",
            "",
            raw_text,
        )

        spaced = re.sub(
            r"[^A-Z0-9\s/-]",
            " ",
            raw_text,
        )

        spaced = re.sub(
            r"\s{2,}",
            " ",
            spaced,
        ).strip()

        checks: list[QuickCheck] = []
        reasons: list[str] = []

        # ---------------------------------------------------------------
        # Blank / legibility
        # ---------------------------------------------------------------
        blank = (
            len(tokens)
            <= BLANK_PAGE_TOKENS
        )

        if blank:
            reasons.append(
                "PAGE_BLANK"
            )

        legible = (
            len(tokens)
            >= MIN_TOKENS
        )

        checks.append(
            QuickCheck(
                name="document_legible",
                passed=legible,
                detail=(
                    f"{len(tokens)} text region(s) "
                    "recognised"
                ),
            )
        )

        if not legible:
            reasons.append(
                "DOC_ILLEGIBLE"
            )

        # ---------------------------------------------------------------
        # Classification
        # ---------------------------------------------------------------
        if classification is not None:
            detected, score = classification
        else:
            detected, score = classify(
                compact, raw=raw_text
            )

        checks.append(
            QuickCheck(
                name="document_class_identified",
                passed=(
                    detected
                    is not DocumentClass.UNKNOWN
                ),
                detail=(
                    f"{detected.value} "
                    f"(score {score})"
                ),
            )
        )

        if detected is DocumentClass.UNKNOWN:
            reasons.append(
                "DOC_CLASS_UNRECOGNISED"
            )

        # ---------------------------------------------------------------
        # Identifier format
        # ---------------------------------------------------------------
        identifier = None

        pattern = _IDENTIFIERS.get(
            detected
        )

        if pattern is not None:
            match = pattern[0].search(
                spaced
            )

            identifier = (
            match.group(0) if match else (_repaired_pan(detected, spaced) or _repaired_epic(detected, spaced))
        )

            checks.append(
                QuickCheck(
                    name="identifier_format_valid",
                    passed=(
                        identifier
                        is not None
                    ),
                    detail=(
                        f"found {identifier}"
                        if identifier
                        else (
                            "no value matching "
                            f"{pattern[1]}"
                        )
                    ),
                )
            )

            if identifier is None:
                reasons.append(
                    "IDENTIFIER_NOT_FOUND"
                )

        # ---------------------------------------------------------------
        # Expiry
        # ---------------------------------------------------------------
        expiry_labels = _EXPIRY_LABELS.get(
            detected
        )

        if (
            expiry_labels
            and any(
                label in compact
                for label in expiry_labels
            )
        ):
            from datetime import date as _date

            latest = _latest_plausible_date(
                spaced,
                expiry_labels,
            )

            if latest is not None:
                valid = (
                    latest >= _date.today()
                )

                checks.append(
                    QuickCheck(
                        name="document_not_expired",
                        passed=valid,
                        detail=(
                            "latest date on document: "
                            f"{latest.isoformat()}"
                        ),
                    )
                )

                if not valid:
                    reasons.append(
                        "DOCUMENT_EXPIRED"
                    )

        _mrz_expiry_check(detected, compact, checks, reasons)

        # ---------------------------------------------------------------
        # OCR quality
        # ---------------------------------------------------------------
        mean_conf = (
            sum(
                float(
                    getattr(
                        token,
                        "confidence",
                        0.0,
                    )
                    or 0.0
                )
                for token in tokens
            )
            / len(tokens)
            if tokens
            else 0.0
        )

        scan_ok = (
            mean_conf
            >= POOR_SCAN_CONFIDENCE
        )

        checks.append(
            QuickCheck(
                name="scan_quality",
                passed=scan_ok,
                detail=(
                    f"mean OCR confidence "
                    f"{mean_conf:.2f}"
                ),
            )
        )

        if not scan_ok:
            reasons.append(
                "POOR_SCAN_QUALITY"
            )

        # ---------------------------------------------------------------
        # Signature presence
        #
        # Uses the existing image + OCR token positions.
        # No OCR is performed here.
        # ---------------------------------------------------------------
        if (
            detected
            in _SIGNATURE_EXPECTED
            and image is not None
        ):
            caption = next(
                (
                    token
                    for token in tokens
                    if any(
                        caption_text in _caption_letters(getattr(token, "text", ""))
                        for caption_text
                        in _SIGNATURE_CAPTIONS
                    )
                ),
                None,
            )

            if caption is not None:
                ink = _ink_below(
                    image,
                    caption,
                )

                signed = (
                    ink
                    >= signature_ink_threshold()
                )

                checks.append(
                    QuickCheck(
                        name="signature_present",
                        passed=signed,
                        detail=(
                            f"{ink:.3f} ink density "
                            "below the signature caption"
                        ),
                    )
                )

                if not signed:
                    reasons.append(
                        "SIGNATURE_STRIP_BLANK"
                    )

            else:
                checks.append(
                    QuickCheck(
                        name="signature_present",
                        passed=False,
                        detail=(
                            "no signature caption "
                            "found on the document"
                        ),
                    )
                )

                reasons.append(
                    "SIGNATURE_CAPTION_MISSING"
                )

        # ---------------------------------------------------------------
        # Requested class
        # ---------------------------------------------------------------
        if requested_class:
            wanted = (
                requested_class
                .upper()
                .replace("-", "_")
            )

            if wanted not in {
                "AUTO",
                "ANY",
            }:
                matched = _slots.satisfies(
                    wanted, detected.value
                )

                checks.append(
                    QuickCheck(
                        name="matches_requested_class",
                        passed=matched,
                        detail=(
                            f"requested {wanted}, "
                            f"found {detected.value}"
                        ),
                    )
                )

                if not matched:
                    reasons.append(
                        "DOC_CLASS_MISMATCH"
                    )

        # ---------------------------------------------------------------
        # Final status
        # ---------------------------------------------------------------
        _apply_signature_policy(image, tokens, checks, reasons, document_class=detected)
        by_name = {
            check.name: check
            for check in checks
        }

        hard_failed = _hard_failed(by_name)

        confidence = round(
            sum(
                1
                for check in checks
                if check.passed
            )
            / max(
                1,
                len(checks),
            ),
            4,
        )

        if hard_failed:
            status = "FAIL"

        elif (
            _could_not_establish(by_name)
            or "IDENTIFIER_NOT_FOUND"
            in reasons
            or "POOR_SCAN_QUALITY"
            in reasons
            or "EXPIRY_NOT_ESTABLISHED"
            in reasons
            or "MRZ_CHECK_DIGIT_FAILED"
            in reasons
            or score < min_confidence()
        ):
            status = "REVIEW"

        else:
            status = "PASS"

        return QuickVerification(
            document_class=detected,
            requested_class=requested_class,
            status=status,
            confidence=confidence,
            checks=checks,
            reason_codes=reasons,
            identifier_found=identifier,
            processing_ms=round(
                (
                    time.perf_counter()
                    - started
                )
                * 1000,
                2,
            ),
        )

    except Exception as exc:
        logger.exception(
            "Shared OCR verification failed"
        )

        return QuickVerification(
            document_class=DocumentClass.UNKNOWN,
            requested_class=requested_class,
            status="FAIL",
            checks=[
                QuickCheck(
                    name="verification_execution",
                    passed=False,
                    detail=(
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                )
            ],
            reason_codes=[
                "VERIFICATION_ERROR"
            ],
            processing_ms=round(
                (
                    time.perf_counter()
                    - started
                )
                * 1000,
                2,
            ),
        )


def quick_verify(
    image_or_path,
    requested_class: str | None = None,
) -> QuickVerification:
    """
    Verify a document without extracting its fields.

    This is the existing compatibility path.

    It owns its OCR pass and therefore remains independent from the unified
    Document Agent workflow. The unified workflow should use
    quick_verify_from_tokens() after it has already performed OCR.
    """
    started = time.perf_counter()
    image = None        # the OCR'd image, when this path read one: its size lets the PAN cut-card check run

    from app.agents.document_agent import (
        preprocess as PP,
    )
    from app.agents.document_agent.ocr import (
        get_engine,
    )

    # ---------------------------------------------------------------
    # PDF text-layer fast path
    # ---------------------------------------------------------------
    came_from_pdf = (
        isinstance(
            image_or_path,
            (str, os.PathLike),
        )
        and str(
            image_or_path
        ).lower().endswith(".pdf")
    )

    if came_from_pdf:
        head = _pdf_head_text(
            str(image_or_path)
        )

        if len(head.strip()) >= 120:
            return _verdict_from_text(
                head,
                requested_class,
                started,
            )

        try:
            from pdf2image import (
                convert_from_path,
            )

            pages = convert_from_path(
                str(image_or_path),
                dpi=150,
                first_page=1,
                last_page=1,
            )

            image_or_path = (
                pages[0].convert("RGB")
                if pages
                else image_or_path
            )

        except Exception as exc:
            logger.warning(
                "Could not rasterise PDF "
                "for verification: %s",
                exc,
            )

    # ---------------------------------------------------------------
    # OCR
    # ---------------------------------------------------------------
    try:
        if isinstance(
            image_or_path,
            (str, os.PathLike),
        ):
            image = PP.standard(
                PP.load(
                    str(image_or_path)
                )
            )
        else:
            image = PP.standard(
                image_or_path
            )

        tokens, _ = get_engine().read_array(
            PP.to_array(image)
        )

    except Exception as exc:
        logger.warning(
            "Quick verification could not "
            "read the document: %s",
            exc,
        )

        return QuickVerification(
            document_class=DocumentClass.UNKNOWN,
            requested_class=requested_class,
            status="FAIL",
            checks=[
                QuickCheck(
                    name="document_readable",
                    passed=False,
                    detail=(
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                )
            ],
            reason_codes=[
                "DOC_UNREADABLE"
            ],
            processing_ms=round(
                (
                    time.perf_counter()
                    - started
                )
                * 1000,
                2,
            ),
        )

    # ---------------------------------------------------------------
    # Initial classification probe
    # ---------------------------------------------------------------
    # ORIENTATION PROBES DO NOT USE THE MRZ LINE-1 SIGNAL: it is legible even on a
    # sideways scan, and accepting the sideways image skipped the rotation that
    # lets the MRZ expiry be read (measured: 6 passports lost their expiry).
    _probe_raw = " ".join(token.text for token in tokens).upper()
    detected_probe, probe_score = classify(re.sub(r"[^A-Z0-9]", "", _probe_raw))

    # ---------------------------------------------------------------
    # Rotation fallback for legacy verification path
    # ---------------------------------------------------------------
    if (
        detected_probe
        is DocumentClass.UNKNOWN
        and rotate_enabled()
        and not came_from_pdf
    ):
        for angle in (
            180,
            90,
            270,
        ):
            try:
                rotated = image.rotate(
                    angle,
                    expand=True,
                )

                rotated_tokens, _ = (
                    get_engine().read_array(
                        PP.to_array(rotated)
                    )
                )

            except Exception as exc:
                logger.debug(
                    "Rotation %d failed: %s",
                    angle,
                    exc,
                )
                continue

            _rot_raw = " ".join(token.text for token in rotated_tokens).upper()
            probe, score_r = classify(re.sub(r"[^A-Z0-9]", "", _rot_raw))

            if (
                probe
                is not DocumentClass.UNKNOWN
            ):
                tokens = rotated_tokens
                image = rotated
                break

    # ---------------------------------------------------------------
    # Basic checks
    # ---------------------------------------------------------------
    checks: list[QuickCheck] = []
    reasons: list[str] = []

    blank = (
        len(tokens)
        <= BLANK_PAGE_TOKENS
    )

    if blank:
        reasons.append(
            "PAGE_BLANK"
        )

    legible = (
        len(tokens)
        >= MIN_TOKENS
    )

    checks.append(
        QuickCheck(
            name="document_legible",
            passed=legible,
            detail=(
                f"{len(tokens)} text region(s) "
                "recognised"
            ),
        )
    )

    if not legible:
        reasons.append(
            "DOC_ILLEGIBLE"
        )

    # ---------------------------------------------------------------
    # Classification
    # ---------------------------------------------------------------
    raw_text = " ".join(
        token.text
        for token in tokens
    ).upper()

    compact = re.sub(
        r"[^A-Z0-9]",
        "",
        raw_text,
    )

    spaced = re.sub(
        r"[^A-Z0-9\s/-]",
        " ",
        raw_text,
    )

    spaced = re.sub(
        r"\s{2,}",
        " ",
        spaced,
    )

    detected, score = classify(
        compact, raw=raw_text
    )

    checks.append(
        QuickCheck(
            name="document_class_identified",
            passed=(
                detected
                is not DocumentClass.UNKNOWN
            ),
            detail=(
                f"{detected.value} "
                f"(score {score})"
            ),
        )
    )

    if detected is DocumentClass.UNKNOWN:
        reasons.append(
            "DOC_CLASS_UNRECOGNISED"
        )
        reasons.append(
            "TRY_FULL_VERIFICATION"
        )

    # ---------------------------------------------------------------
    # Identifier
    # ---------------------------------------------------------------
    identifier = None

    pattern = _IDENTIFIERS.get(
        detected
    )

    if pattern is not None:
        match = pattern[0].search(
            spaced
        )

        identifier = (
            match.group(0) if match else (_repaired_pan(detected, spaced) or _repaired_epic(detected, spaced))
        )

        checks.append(
            QuickCheck(
                name="identifier_format_valid",
                passed=(
                    identifier
                    is not None
                ),
                detail=(
                    f"found {identifier}"
                    if identifier
                    else (
                        f"no value matching "
                        f"{pattern[1]}"
                    )
                ),
            )
        )

        if identifier is None:
            reasons.append(
                "IDENTIFIER_NOT_FOUND"
            )

    # ---------------------------------------------------------------
    # Expiry
    # ---------------------------------------------------------------
    expiry_labels = _EXPIRY_LABELS.get(
        detected
    )

    if (
        expiry_labels
        and any(
            label in compact
            for label in expiry_labels
        )
    ):
        from datetime import date as _date

        latest = _latest_plausible_date(
            spaced,
            expiry_labels,
        )

        if latest is not None:
            valid = (
                latest >= _date.today()
            )

            checks.append(
                QuickCheck(
                    name="document_not_expired",
                    passed=valid,
                    detail=(
                        "latest date on document: "
                        f"{latest.isoformat()}"
                    ),
                )
            )

            if not valid:
                reasons.append(
                    "DOCUMENT_EXPIRED"
                )

    _mrz_expiry_check(detected, compact, checks, reasons)

    # ---------------------------------------------------------------
    # OCR quality
    # ---------------------------------------------------------------
    if tokens:
        mean_conf = (
            sum(
                token.confidence
                for token in tokens
            )
            / len(tokens)
        )

        legible_enough = (
            mean_conf >= 0.55
        )

        checks.append(
            QuickCheck(
                name="scan_quality",
                passed=legible_enough,
                detail=(
                    f"mean OCR confidence "
                    f"{mean_conf:.2f}"
                ),
            )
        )

        if not legible_enough:
            reasons.append(
                "POOR_SCAN_QUALITY"
            )

    # ---------------------------------------------------------------
    # Signature
    # ---------------------------------------------------------------
    if (
        detected
        in _SIGNATURE_EXPECTED
        and image is not None
    ):
        caption = next(
            (
                token
                for token in tokens
                if any(
                    caption_text in _caption_letters(token.text)
                    for caption_text
                    in _SIGNATURE_CAPTIONS
                )
            ),
            None,
        )

        if caption is not None:
            ink = _ink_below(
                image,
                caption,
            )

            signed = (
                ink
                >= signature_ink_threshold()
            )

            checks.append(
                QuickCheck(
                    name="signature_present",
                    passed=signed,
                    detail=(
                        f"{ink:.3f} ink density "
                        "below the signature caption"
                    ),
                )
            )

            if not signed:
                reasons.append(
                    "SIGNATURE_STRIP_BLANK"
                )

        else:
            checks.append(
                QuickCheck(
                    name="signature_present",
                    passed=False,
                    detail=(
                        "no signature caption "
                        "found on the document"
                    ),
                )
            )

            reasons.append(
                "SIGNATURE_CAPTION_MISSING"
            )

    # ---------------------------------------------------------------
    # Requested class
    # ---------------------------------------------------------------
    if requested_class:
        wanted = (
            requested_class
            .upper()
            .replace("-", "_")
        )

        if wanted not in {
            "AUTO",
            "ANY",
        }:
            matched = _slots.satisfies(
                wanted, detected.value
            )

            checks.append(
                QuickCheck(
                    name="matches_requested_class",
                    passed=matched,
                    detail=(
                        f"requested {wanted}, "
                        f"found {detected.value}"
                    ),
                )
            )

            if not matched:
                reasons.append(
                    "DOC_CLASS_MISMATCH"
                )

    # ---------------------------------------------------------------
    # Final verdict
    # ---------------------------------------------------------------
    _apply_signature_policy(image, tokens, checks, reasons, document_class=detected)
    confidence = round(
        sum(
            1
            for check in checks
            if check.passed
        )
        / max(
            1,
            len(checks),
        ),
        4,
    )

    by_name = {
        check.name: check
        for check in checks
    }

    hard_failed = _hard_failed(by_name)

    if hard_failed:
        status = "FAIL"

    elif (
        _could_not_establish(by_name)
        or "IDENTIFIER_NOT_FOUND"
        in reasons
        or "POOR_SCAN_QUALITY"
        in reasons
        or "EXPIRY_NOT_ESTABLISHED"
        in reasons
        or "MRZ_CHECK_DIGIT_FAILED"
        in reasons
        or score < min_confidence()
    ):
        status = "REVIEW"

    else:
        status = "PASS"

    hint = None

    if detected is DocumentClass.UNKNOWN:
        hint = (
            "No rotation or contrast recovery is attempted "
            "on this path. If the document is sideways or a "
            "poor scan, send it to POST /verify/{type} instead."
        )

    # THE SAME PAN IDENTITY GATE as the other two verdict paths. This path
    # owns its OCR and repeats the verdict logic inline, so it has to apply
    # the gate itself -- it is the /api/v1/verify path that returned PASS
    # for a handwritten page.
    return _gate_pan(QuickVerification(
        document_class=detected,
        requested_class=requested_class,
        retry_hint=hint,
        status=status,
        confidence=confidence,
        checks=checks,
        reason_codes=reasons,
        identifier_found=identifier,
        processing_ms=round(
            (
                time.perf_counter()
                - started
            )
            * 1000,
            2,
        ),
    ), " ".join(str(getattr(t, "text", "") or "") for t in (tokens or [])),
        tokens or [], getattr(image, "size", None))   # 2026-12-04 audit: without the size the cut-card check never ran


__all__ = [
    "quick_verify",
    "quick_verify_from_tokens",
    "QuickVerification",
    "QuickCheck",
    "DocumentClass",
    "classify",
]