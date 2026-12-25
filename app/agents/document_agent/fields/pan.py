"""
PAN field extraction.

Strategy, in order of reliability:
  1. PAN number  -- regex over all tokens. Near-deterministic.
  2. Dates       -- regex; the earliest plausible date is the DOB.
  3. Name/father -- label-driven when labels are present, otherwise ordered
                    fallback using reading order.

No fixed coordinates. Works on cards with labels (lPan, rpan, f3) and on
cards with no labels at all (original.jpg).
"""

from __future__ import annotations

import re

from app.agents.document_agent.fields.candidates import (
    Candidate, best, label_distance, original_spans, straddles_a_separator, windows,
)
from app.agents.document_agent.fields.common import (
    DATE_RE, compact, complete_value, find_label, is_gallery_timestamp, is_label_token,
    looks_like_name, strip_inline_label, value_after_label,
)
from app.agents.document_agent.normalize import (
    normalize_date, normalize_name, normalize_pan,
)
from app.agents.document_agent.schemas import OCRToken
from app.agents.document_agent.validate import PAN_HOLDER_CHARS
# A MINOR HOLDS A PAN TOO (2026-11-27 audit): the date of birth is chosen by plausibility only, not by an adult
# age floor -- a child's real DOB was otherwise never selected and the field stayed missing.
from app.agents.document_agent.validate import plausible_dob_any_age as plausible_dob

FALLBACK_MIN_CONFIDENCE = 0.80

# Captions naming the account number, used only to anchor candidate scoring.
_PAN_LABELS = ["PERMANENTACCOUNTNUMBER", "ACCOUNTNUMBER", "PANNO", "PAN"]

_NAME_LABELS = ["NAME"]
# OCR routinely loses a character from this caption on photocopies:
# "1FahersName", "FATHER'SNAME", "PIIAKANAAM" have all been observed. Each
# variant must be excluded from the holder-name search, because every one of
# them still contains the substring "NAME" and would otherwise be picked as
# the name label -- which shifted every field down by one on a real document.
_FATHER_LABELS = [
    "FATH", "FAHER", "FTHER", "FATER", "AHERSNAME", "ATHERSNAME",
    "PITA", "PIIA", "PTA",
]
_DOB_LABELS = ["DATEOFBIRTH", "DOB", "DATEOFBRTH", "BIRTH"]


# A PAN reads AAAAA9999A, and the fourth character is a holder-type code from
# a fixed set. Anything outside that set is not a PAN however well it matches
# the shape.
_PAN_EXACT = re.compile(rf"^[A-Z]{{3}}[{PAN_HOLDER_CHARS}][A-Z]\d{{4}}[A-Z]$")

# Tokens that are plainly something else. A camera timestamp overlay
# ("18-08-2026 08:17") survived digit-to-letter repair and was emitted as a
# VALID PAN on a real customer document -- a wrong number in a credit file is
# far worse than a missing one, so these are refused before repair runs.
_NOT_A_PAN = re.compile(r"[-/:.]")


def _extract_pan_number(tokens: list[OCRToken]) -> tuple[str | None, OCRToken | None]:
    """
    Find the PAN.

    Every ten-character window of every token is offered as a candidate, and
    the strongest scoring one wins. Positional repair (0/O, 1/I, 5/S
    confusions) marks a candidate inexact so a clean read elsewhere on the
    card always outranks it, and is never applied to a token carrying date or
    time punctuation.
    """
    label = find_label(tokens, _PAN_LABELS)
    found: list[Candidate] = []

    for token in tokens:
        raw = compact(token.text)
        punctuated = bool(_NOT_A_PAN.search(token.text))
        distance = label_distance(token, label)

        spans = original_spans(token.text)
        for start, window in enumerate(windows(raw, 10)):
            if straddles_a_separator(token.text, spans, start, 10):
                continue        # joins two printed values across ":" / "/" (candidates.straddles_a_separator)
            if _PAN_EXACT.match(window):
                found.append(
                    Candidate(
                        value=window,
                        token=token,
                        exact=True,
                        label_distance=distance,
                    )
                )
                continue

            # A camera timestamp ("18-08-2026 08:17") survived digit-to-letter
            # repair and was emitted as a VALID PAN on a real document. A
            # wrong number in a credit file is far worse than a missing one,
            # so punctuated tokens are never repaired.
            if punctuated:
                continue

            normalized = normalize_pan(window)

            if normalized and _PAN_EXACT.match(normalized):
                found.append(
                    Candidate(
                        value=normalized,
                        token=token,
                        exact=False,
                        label_distance=distance,
                        source="repair",
                    )
                )

    winner = best(found)
    return (winner.value, winner.token) if winner else (None, None)


def _date_tokens(tokens: list[OCRToken]) -> list[tuple[str, OCRToken]]:
    found = []
    for token in tokens:
        for raw in DATE_RE.findall(token.text):
            # A PAN prints a FOUR-digit year. "02/11/19" is a date cut off by the frame or a smudge, not 2019:
            # a two-digit year here was published as a child's birth date on a real card (2026-11-27).
            if not re.search(r"\d{4}", raw):
                continue
            iso = normalize_date(raw)
            if iso:
                found.append((iso, token))
    return found


def _extract_dob(tokens: list[OCRToken]) -> tuple[str | None, OCRToken | None]:
    """
    Find the date of birth.

    A reading that cannot be a birth date is never selected. A real licence
    read its year as 1582; picking it because it was the earliest date on the
    card produced a confidently wrong value where the field should simply
    have stayed empty.
    """
    label = find_label(tokens, _DOB_LABELS)
    if label is not None:
        # The label token itself may already contain the date.
        for iso, tok in _date_tokens([label]):
            if plausible_dob(iso):
                return iso, tok
        value = value_after_label(
            tokens, label,
            lambda t: bool(DATE_RE.search(t.text)) and not is_gallery_timestamp(t.text),
        )
        if value is not None:
            for iso, tok in _date_tokens([value]):
                if plausible_dob(iso):
                    return iso, tok

    # The label-guided search correctly excludes gallery timestamps. This
    # unlabelled fallback scans every date on the page, and previously did
    # so WITHOUT that guard -- so when a genuine DOB value went unread by
    # OCR (as happened on a real PAN where the value fell between the label
    # and a screenshot timestamp), the fallback picked up "20-08-2026 14:11"
    # and returned it as a valid date of birth. The guard must apply here
    # too, or excluding the timestamp in the labelled path achieves nothing.
    dates = [
        (iso, tok) for iso, tok in _date_tokens(tokens)
        if not is_gallery_timestamp(tok.text) and plausible_dob(iso)
    ]
    if not dates:
        return None, None
    # Without a label, DOB is the earliest plausible date on the card.
    return min(dates, key=lambda p: p[0])


def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _garbled_caption(text: str) -> bool:
    """A caption OCR garbled ("Nan", "Narne", "Fathers Nane" -- 2026-12-22, a card turned 135 degrees: "Nan" became the
    holder's name): MIXED case (a PAN prints its names in capitals, its captions in title case) and within 2 edits of
    NAME / FATHERSNAME. A capitals-only value ("RAM", "NAMAN") is never touched."""
    letters = "".join(ch for ch in str(text or "") if ch.isalpha() and ch.isascii())
    if not letters or letters.isupper() or not any(ch.isupper() for ch in letters):
        return False
    word = letters.upper()
    return any(_edits(word, caption) <= 2 for caption in ("NAME", "FATHERSNAME")) and len(word) >= 3


def _fuzzy_father_caption(tokens: list[OCRToken]) -> str | None:
    """The compact text of a father's caption the fixed fragments miss (2026-12-21: "FT#/FatrsName"): ends in NAME and
    the letters before NAME hold a 5-8 letter window within 2 edits of FATHERS. None when there is none."""
    import re as _re

    for t in sorted(tokens, key=lambda t: (t.cy, t.x0)):
        key = compact(t.text)
        letters = _re.sub(r"[^A-Z]", "", key)
        if not letters.endswith("NAME"):
            continue
        head = letters[:-4]
        # the window starts with F and holds a T: a mother's caption ("MOTHERSNAME", printed on newer cards) and
        # other "...ERS NAME" words are never taken for the father's
        if "MOTHER" in head:
            continue
        if any(w[0] == "F" and "T" in w and _edits(w, "FATHERS") <= 2
               for n in range(5, 9) for i in range(0, max(1, len(head) - n + 1))
               for w in [head[i:i + n]] if len(w) == n):
            return key
    return None


def _labelled_name(
    tokens: list[OCRToken],
    labels: list[str],
    label_words: list[str],
    exclude: list[str] | None = None,
) -> tuple[str | None, OCRToken | None]:
    label = find_label(tokens, labels, exclude=exclude)
    if label is None:
        return None, None

    # Label and value merged into one token, e.g. "NaMe :RAVI KUMAR SHARMA".
    # Trusted only when OCR was reasonably confident about the label token
    # itself. A low-confidence read of "Father's Name" ("FathereNem", 0.67)
    # had "father" matched as an exact substring, leaving "eNem" -- a
    # fragment of the misread "'s Name" suffix, not a value -- which then
    # passed the length and is_label_token checks and was returned as the
    # father's name on a real PAN card. Below this confidence the label text
    # itself cannot be trusted enough to trust what is left after stripping
    # it, so the search falls through to the spatial value below instead.
    inline = strip_inline_label(label.text, label_words)
    normalized = normalize_name(inline)
    if (
        normalized and len(normalized) >= 4
        and not is_label_token(inline)
        and label.confidence >= 0.80
    ):
        # the rest of the name, when the detector cut it into further boxes (complete_value)
        whole = complete_value(tokens, label, looks_like_name)
        if whole is not label:
            return normalize_name(strip_inline_label(whole.text, label_words)) or normalized, whole
        return normalized, label

    value = value_after_label(tokens, label, looks_like_name)
    if value is None:
        return None, None
    value = complete_value(tokens, value, looks_like_name)
    return normalize_name(value.text), value


def _name_region(
    candidates: list[OCRToken],
    pan_tok: OCRToken | None,
    dob_tok: OCRToken | None,
) -> list[OCRToken] | None:
    """
    The name-shaped tokens printed above the DOB, on its side of the number.

    None when either anchor is missing or the region holds nothing -- the
    caller then keeps its previous behaviour rather than guessing.
    """
    if pan_tok is None or dob_tok is None:
        return None
    if dob_tok.cy < pan_tok.cy:
        # Older layout: the names are above the DOB, the number below it.
        region = [t for t in candidates if t.cy < dob_tok.cy]
    else:
        # Newer layout: the names are between the number and the DOB.
        region = [t for t in candidates if pan_tok.cy < t.cy < dob_tok.cy]
    return region or None


_HEADER_KEYS = ("INCOMETAX", "TAXDEPARTMENT", "GOVTOFINDIA", "GOVTOF")


def _between_header_and_overlay(candidates: list[OCRToken], tokens: list[OCRToken]) -> list[OCRToken]:
    """Name candidates below the card's header band and above a phone gallery's date-time stamp (if any)."""
    header = sorted((t for t in tokens if any(k in compact(t.text) for k in _HEADER_KEYS)), key=lambda t: t.cy)
    if header:
        # the TOP band only: an e-PAN's printed notes repeat "Income Tax ..." far below the card
        first = header[0]
        bottom = max(t.y1 for t in header if t.cy - first.cy <= 3 * first.height)
        below = [t for t in candidates if t.cy > bottom]
        if below:
            candidates = below
    stamps = [t for t in tokens if is_gallery_timestamp(t.text)]
    if stamps and tokens:
        top, end = min(t.y0 for t in tokens), max(t.y1 for t in tokens)
        low = [s for s in stamps if s.cy >= top + 0.75 * (end - top)]       # a caption burned into the bottom
        if low:
            cut = min(s.y0 for s in low) - 0.5 * min(s.height for s in low)
            candidates = [t for t in candidates if t.cy < cut]
    return candidates


_EPAN_MARK = re.compile(r"DIGITALLYSIGNED|ELECTRONICALLYISSUED|EPANISAVALID|SIGNATURENOTVERIFIED|EPANINCOME")


def _epan_fields(tokens: list[OCRToken]) -> dict[str, tuple] | None:
    """An e-PAN's values in their printed order (PAN, then name / father's name / date of birth / gender, one under
    the other, left-aligned). None when this is not an e-PAN or the block is not found as such."""
    text = re.sub(r"[^A-Z0-9]", "", " ".join(t.text for t in tokens).upper())
    if not (_EPAN_MARK.search(text) and "INCOMETAX" in text):
        return None
    if find_label(tokens, _NAME_LABELS, exclude=_FATHER_LABELS) is not None:
        return None          # an e-PAN whose captions ARE text (the newer letter): the labelled card reader reads it
    pan, pan_tok = _extract_pan_number(tokens)
    if pan_tok is None:
        return None
    below = sorted((t for t in tokens if t.y0 > pan_tok.y0 + 0.5 * (pan_tok.y1 - pan_tok.y0)), key=lambda t: (t.y0, t.x0))
    if not below:
        return None
    column, x = [], below[0].x0
    for t in below:                                   # the left-aligned value column, top down, until it ends
        if abs(t.x0 - x) > max(40.0, 3 * (t.y1 - t.y0)):
            break
        column.append(t)
    names = [t for t in column if looks_like_name(t) and not _CARD_DATE_RE.search(t.text)]
    dates = [t for t in column if _CARD_DATE_RE.search(t.text)]
    if not names or not dates:
        return None
    dob_tok = dates[0]
    dob, _ = _extract_dob([dob_tok])
    out = {"pan_number": (pan, pan_tok), "date_of_birth": (dob, dob_tok if dob else None),
           "name": (normalize_name(names[0].text), names[0]),
           "father_name": (normalize_name(names[1].text), names[1]) if len(names) > 1 and names[1].y0 < dob_tok.y0
           else (None, None)}
    return out


_CARD_DATE_RE = re.compile(r"\b\d{2}[/.\-]\d{2}[/.\-](?:19|20)\d{2}\b")


_BACK_MARKERS = ("IFTHISCARDISLOST", "LOSTCARDISFOUND", "PLEASEINFORM", "PANSERVICESUNIT", "PROTEAN", "NSDL",
                 "UTIITSL", "INCOMETAXPANSERVICES")


def _front_side(tokens: list[OCRToken]) -> list[OCRToken]:
    """THE FRONT ONLY when the card's BACK is printed beside it (2026-12-16, an ET's PAN PDF: front and back side by
    side -- the back's address "Senapati Bapat Marg, Lower Parel" sat on the "Father's Name" caption's line and was read
    as the father). The back is the text, right of the front's GOVT. OF INDIA header, that carries the back's own
    wording; tokens starting right of the front's right edge are dropped. Anything unclear: all tokens, as before."""
    def key(t):
        return re.sub(r"[^A-Z]", "", t.text.upper())

    heads = [t for t in tokens if ("GOVTOF" in key(t) or "OFINDIA" in key(t) or "OFINDLA" in key(t))
             and not any(m in key(t) for m in _BACK_MARKERS)]          # "Protean eGov Technologies" is the back's
    if not heads:
        return tokens
    right = max(t.x1 for t in heads)
    back = [t for t in tokens if t.x0 > right and any(m in key(t) for m in _BACK_MARKERS)]
    if not back:
        return tokens
    edge = min(t.x0 for t in back) - 4
    front = [t for t in tokens if t.x0 < edge]
    return front if len(front) >= 4 else tokens


def extract_pan_fields(tokens: list[OCRToken]) -> dict[str, tuple]:
    """Returns {field: (value, evidence_token)}."""
    epan = _epan_fields(tokens)
    if epan is not None:
        return epan
    tokens = _front_side(tokens)
    out: dict[str, tuple] = {}

    pan, pan_tok = _extract_pan_number(tokens)
    out["pan_number"] = (pan, pan_tok)

    dob, dob_tok = _extract_dob(tokens)
    out["date_of_birth"] = (dob, dob_tok)

    # "FATHERSNAME" contains "NAME": exclude father patterns from the
    # holder-name search so the two labels cannot collide.
    # a father's caption the fixed fragments miss ("FT#/FatrsName", 2026-12-21) joins the father's captions -- and is
    # kept out of the holder-name search
    fuzzy = _fuzzy_father_caption(tokens) if find_label(tokens, _FATHER_LABELS) is None else None
    father_labels = _FATHER_LABELS + ([fuzzy] if fuzzy else [])
    name, name_tok = _labelled_name(
        tokens, _NAME_LABELS, ["name"], exclude=father_labels
    )
    father, father_tok = _labelled_name(
        tokens, father_labels, ["father's name", "fathers name", "father", "fathrsname"]
    )

    # Each label owns a distinct value token.
    if name_tok is not None and father_tok is not None and name_tok is father_tok:
        father, father_tok = None, None

    # A "NAME" label match can accidentally be the "FATHER'S NAME" token.
    if name_tok is not None and father_tok is not None and name_tok is father_tok:
        name, name_tok = None, None

    # Fallback for unlabelled layouts (e.g. original.jpg): reading order.
    if name is None or father is None:
        # Without labels we rely on reading order, so demand high OCR
        # confidence. Devanagari residue transliterates into latin garbage
        # ("fAHTT", "Bier") that is name-shaped but always low confidence.
        candidates = [
            t for t in tokens
            if looks_like_name(t)
            and t.confidence >= FALLBACK_MIN_CONFIDENCE
            and compact(t.text) not in {"NAME", "FATHERSNAME"}
            and not _garbled_caption(t.text)
        ]
        # NOT THE HEADER, NOT THE CAMERA'S CAPTION (2026-11-27, real PAN photos): the printed fields sit below the
        # department / government header band -- its Devanagari half read as "HRH" and became the holder's name on
        # an older card -- and above a phone gallery's date-time stamp, whose location line ("<area>, <city>")
        # became a father's name.
        candidates = _between_header_and_overlay(candidates, tokens)

        # WHERE THE NAMES ARE depends on which PAN layout this is, and the
        # card says which: the date of birth is always printed directly
        # under the two names, on the same side of the account number.
        #
        #   newer cards   number / name / father / DOB
        #   older cards   name / father / DOB / caption / number / signature
        #
        # So the names are the tokens above the DOB and on its side of the
        # number. Anchoring on printed fields is more robust than
        # blocklisting caption text, which OCR garbles differently on every
        # photocopy ("Petmanent Accoumt Number Gard").
        #
        # This used to assume the newer layout everywhere ("names are BELOW
        # the number"). On an older card that leaves only what is printed
        # under the number -- the handwritten signature and a phone camera's
        # location overlay -- and a real card with "TINKU DAS" and
        # "JUGENDRO DAS" read correctly by OCR (0.97, 0.96) was published as
        # name "INHU AS" (the signature) and father "RONGPUR SILCHAR" (the
        # overlay), which then failed KYC as a name mismatch.
        region = _name_region(candidates, pan_tok, dob_tok)
        if region is not None:
            candidates = region
        elif pan_tok is not None:
            # No DOB to say which layout this is: the newer layout, as before.
            below = [t for t in candidates if t.cy > pan_tok.cy]
            if len(below) >= 2:
                candidates = below

        candidates.sort(key=lambda t: (t.cy, t.x0))
        used = {id(name_tok), id(father_tok)}
        free = [t for t in candidates if id(t) not in used]
        if name is None and free:
            name, name_tok = normalize_name(free[0].text), free[0]
            free = free[1:]
        # A LABELLED CARD WITH NO FATHER'S CAPTION PRINTS NO FATHER (2026-11-27, real PAN): some newer cards carry
        # only the holder's name, and reading order then published the card's "Card Not Valid unless Physically
        # Signed" note as the father. Reading order fills the father only on an unlabelled (older) layout.
        labelled = find_label(tokens, _NAME_LABELS, exclude=_FATHER_LABELS) is not None
        father_caption = find_label(tokens, father_labels) is not None
        if father is None and free and (father_caption or not labelled):
            father, father_tok = normalize_name(free[0].text), free[0]

    out["name"] = (name, name_tok)
    out["father_name"] = (father, father_tok)
    return out


__all__ = ["extract_pan_fields"]
