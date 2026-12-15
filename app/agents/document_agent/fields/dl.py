"""
Driving Licence field extraction.

State layouts vary, so everything is label-anchored or pattern-anchored:
  - DL number    : state-code pattern, or the token after a "DL No" label
  - Dates        : role assigned by the nearest label (DOI / Valid Till / DOB)
  - Name / S-D-W : label-driven, tolerant of merged label+value tokens
  - Address      : the "Add" label plus continuation lines until PIN
  - Vehicle class: known COV codes appearing after the authorisation header

Fields genuinely absent from a licence are reported MISSING, never invented.
"""

from __future__ import annotations

import re
from datetime import date

from app.agents.document_agent.fields.common import (
    DATE_RE, FOREIGN_NAME_LABELS, compact, complete_value, find_label, is_gallery_timestamp,
    is_label_token, looks_like_name, region_around, strip_inline_label,
    value_after_label,
)
from app.agents.document_agent.normalize import (
    normalize_address, normalize_date, normalize_dl_number,
    normalize_legacy_dl_number, normalize_name, normalize_pin,
)
from app.agents.document_agent.schemas import OCRToken
from app.agents.document_agent.validate import (
    DL_RE, INDIAN_STATE_CODES, VEHICLE_CLASSES, dob_precedes_issue, plausible_dob,
)

from app.core.text_match import approx_contains

# ---------------------------------------------------------------------------------------------------------------
# CONFIG (app/config/dl_formats.yaml, 2026-11-27 "every state" pass): the 36 states / UTs with their old codes and
# PIN zones, the number formats each era issued, and every caption wording. Read once per file change; the
# constants below are only the fallback when the file is missing, so behaviour never silently changes shape.
# ---------------------------------------------------------------------------------------------------------------
_CFG: dict = {"mtime": None, "data": {}}


def _config() -> dict:
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parents[3] / "config" / "dl_formats.yaml"
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _CFG["mtime"] != mtime:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 - a broken file falls back to the built-in lists, never crashes a request
            data = {}
        _CFG.update(mtime=mtime, data=data)
    return _CFG["data"]


def _captions(kind: str, default: list[str]) -> list[str]:
    """Caption list `kind` from the config, merged after the built-in defaults (order kept, no duplicates)."""
    extra = ((_config().get("captions") or {}).get(kind)) or []
    out: list[str] = []
    for c in [*default, *(compact(str(x)) for x in extra)]:
        if c and c not in out:
            out.append(c)
    return out


def _hindi_captions(kind: str) -> list[str]:
    return [str(x) for x in (((_config().get("captions") or {}).get("hindi") or {}).get(kind) or []) if x]


def _states() -> list[dict]:
    return [s for s in (_config().get("states") or []) if isinstance(s, dict) and s.get("code")]


def state_codes() -> set[str]:
    """Every state / UT code a licence number may start with: current and old codes, plus the validator's set."""
    codes = set(INDIAN_STATE_CODES)
    for s in _states():
        codes.add(str(s["code"]).upper())
        codes.update(str(c).upper() for c in (s.get("old_codes") or []))
    return codes


def _pin_zone_for(code: str | None) -> str | None:
    code = (code or "").upper()
    for s in _states():
        if code == str(s["code"]).upper() or code in {str(c).upper() for c in (s.get("old_codes") or [])}:
            return str(s.get("pin_zone") or "") or None
    return None


def _issuer_state(tokens: list[OCRToken]) -> str | None:
    """The state named on the issuer line ("Issued by Government of Bihar"), as its code, or None."""
    blob = compact(" ".join(t.text for t in tokens))
    if "ISSUED" not in blob and "GOVERNMENTOF" not in blob:
        return None
    hits = {str(s["code"]).upper() for s in _states() for n in (s.get("names") or []) if compact(str(n)) in blob}
    return hits.pop() if len(hits) == 1 else None


def dl_number_valid(value: str | None) -> bool:
    """
    A licence number in one of the configured formats, with a real state code, an RTO that is not 00, and a
    plausible year where the format carries one. Used to choose between candidates and to accept a repair.
    """
    if not value:
        return False
    cfg = _config()
    formats = cfg.get("number_formats") or []
    min_year = int(cfg.get("min_year") or 1950)
    for fmt in formats:
        try:
            m = re.match(str(fmt.get("regex") or ""), value)
        except re.error:
            continue
        if not m:
            continue
        parts = m.groupdict()
        if parts.get("state") and parts["state"] not in state_codes():
            continue
        if parts.get("rto") is not None and parts["rto"] == "00":
            continue
        if parts.get("year") and not (min_year <= int(parts["year"]) <= date.today().year):
            # the number has the exact shape of a dated format and an impossible year: not a looser format's
            # serial either (formats are tried most specific first)
            return False
        return True
    # no config: the historical rule
    return not formats and bool(DL_RE.match(value)) and value[:2] in INDIAN_STATE_CODES


_DL_PATTERN = re.compile(r"([A-Z]{2}[0-9]{2}[0-9A-Z]{9,13})")
# The same shape with look-alike letters allowed in the RTO digits (validated after repair; see _extract_dl_number)
_DL_LOOSE_PATTERN = re.compile(r"([A-Z0-9]{2}[0-9ODQIZSBGLT]{2}[0-9A-Z]{9,13})")

# Older state series: serial / office code / year of issue.
_LEGACY_DL_PATTERN = re.compile(r"\b\d{1,6}\s*/\s*[A-Z]{1,4}\s*/\s*\d{4}\b")
_DL_LABELS = _captions("dl_number", ["DLNO", "DLNO:", "LICENCENO", "LICENSENO"])
_NAME_LABELS = _captions("name", ["NAME"])
# "S/W/D" and "S/D/W" are the same caption with the letters in a different
# order, and issuers disagree about which to use. DigiLocker prints S/W/D
# while printed cards print S/D/W; holding only one order dropped the
# relation on every DigiLocker licence, because compacting "S/W/D" gives SWD
# and the list held only SDW.
_GUARDIAN_LABELS = _captions("guardian", [
    "SDWOF", "SDW", "SWDOF", "SWD", "DSWOF", "WDSOF",
    "SONOF", "DAUGHTEROF", "WIFEOF", "FATHER",
])
# "DOR" is not a caption anyone prints: it is how OCR reads "DOB:" when the
# colon fuses into the B, which happened on 3 of 5 dense back-of-card
# layouts. Listed as a character-confusion alias, the same way the
# "HUSBANO'SNAME" D-for-O misread is handled elsewhere.
#
# Safe to add precisely because it collides with nothing: the dangerous
# confusion here would be DOB against DOI, which are one character apart and
# would swap date of birth with date of issue. That is why these labels are
# never matched fuzzily -- only exact aliases are listed.
_DOB_LABELS = _captions("dob", ["DOB", "DATEOFBIRTH", "DOR"])
# "Issue Date" (no "of", unabbreviated) is how a real Telangana DL prints
# this caption. The narrower list matched neither "DOI" nor "DATEOFISSUE"
# against it, so the field went unfound despite the value sitting right
# there in the OCR output.
_DOI_LABELS = _captions("doi", ["DOI", "DATEOFISSUE", "ISSUEDATE"])
# "CDOI" (the card's own date of issue, reprinted when a card is replaced)
# CONTAINS "DOI", so it matched as the issue-date caption and supplied its own
# date. On a real Karnataka licence that returned the card-issue date instead
# of the licence issue date printed a few lines above it.
_DOI_EXCLUDE = _captions("doi_exclude", ["CDOI"])
# Real cards split this into "Validity (NT)" / "Validity (TR)" -- non-
# transport and transport/commercial classes each with their own expiry --
# rather than a single "Valid Till" caption. Matching bare "VALIDITY" picks
# up whichever comes first, which will not always be the intended one when
# a card prints both; a value here should be read as "a" validity date on
# the card, not confirmed as the specific class expected.
_VALID_LABELS = _captions("valid_generic", ["VALIDTILL", "VALIDUPTO", "VALIDTO", "EXPIRY", "VALIDITY"])
_ADDRESS_LABELS = _captions("address", ["ADD", "ADDRESS"])


def _extract_dl_number(tokens: list[OCRToken]) -> tuple[str | None, OCRToken | None]:
    label = find_label(tokens, _DL_LABELS)
    if label is not None:
        match = _DL_PATTERN.search(compact(label.text))
        if match:
            normalized = normalize_dl_number(match.group(1))
            if normalized and normalized[:2] in state_codes():
                return normalized, label
        value = value_after_label(
            tokens, label, lambda t: bool(_DL_PATTERN.search(compact(t.text)))
        )
        if value is not None:
            match = _DL_PATTERN.search(compact(value.text))
            if match:
                return normalize_dl_number(match.group(1)), value

    for token in tokens:
        match = _DL_PATTERN.search(compact(token.text))
        if match:
            normalized = normalize_dl_number(match.group(1))
            if normalized and normalized[:2] in state_codes():
                return normalized, token

    # THE RTO DIGITS READ AS LETTERS ("MHI5 2022..."), which the strict pattern above cannot see (2026-11-27
    # audit). Second chance only, and only for a candidate that already carries at least eight real digits
    # and that the position-aware repair turns into a valid state + RTO + serial number.
    for token in tokens:
        for match in _DL_LOOSE_PATTERN.finditer(compact(token.text)):
            candidate = match.group(1)
            if sum(ch.isdigit() for ch in candidate) < 8:
                continue
            normalized = normalize_dl_number(candidate)
            if normalized and normalized[:2] in state_codes() and DL_RE.match(normalized):
                return normalized, token

    # A NUMBER THE DETECTOR CUT IN TWO on one line ("UP17" | "20210011805", "MH-12" | "2009/0012345"): the two
    # boxes are joined only when they touch on the same line and the result is a valid configured format.
    ordered = sorted(tokens, key=lambda t: (t.cy, t.x0))
    for first in ordered:
        head = compact(first.text)
        if not re.fullmatch(r"[A-Z]{2}\d{2}", head[-4:] or "") or len(head) > 8:
            continue
        for second in ordered:
            if second is first or abs(second.cy - first.cy) > first.height * 0.6:
                continue
            if not (0 <= second.x0 - first.x1 <= first.height * 2.5):
                continue
            normalized = normalize_dl_number(head[-4:] + compact(second.text))
            if normalized and dl_number_valid(normalized):
                return normalized, first

    # Several states still issue the older serial/office/year form, which the
    # modern pattern cannot match at all: a real Telangana card prints
    # "39712/NLG/1997". Tried last so a modern number always wins on a card
    # carrying both.
    for token in tokens:
        for candidate in _LEGACY_DL_PATTERN.findall(token.text.upper()):
            legacy = normalize_legacy_dl_number(candidate)
            if legacy:
                return legacy, token
    return None, None


def _dated(tokens: list[OCRToken]) -> list[tuple[str, OCRToken]]:
    out = []
    for token in tokens:
        for raw in DATE_RE.findall(token.text):
            iso = normalize_date(raw)
            if iso:
                out.append((iso, token))
    return out


def _date_after_label_in_token(
    token: OCRToken, labels: list[str]
) -> str | None:
    """
    The first date printed AFTER one of `labels` inside a single token.

    Walks the token's text compacting as it goes, so the caption is located
    on the same normalised form `find_label` matched on -- punctuation and
    spacing differ between issuers and OCR passes, and matching the raw text
    would find the caption on some cards and not others.

    Returns None when the caption is present but no date follows it, so the
    caller can fall back rather than treating absence as a failure.
    """
    text = token.text or ""

    best_end = None
    for index in range(len(text)):
        key = compact(text[: index + 1])
        if any(key.endswith(pattern) for pattern in labels):
            best_end = index + 1
            break

    if best_end is None:
        return None

    match = DATE_RE.search(text[best_end:])
    if not match:
        return None

    return normalize_date(match.group(0))


def _label_part(text: str) -> str:
    """The caption part of a token: everything before its first colon or digit, compacted."""
    return compact(re.split(r"[:\uff1a\d]", text or "", maxsplit=1)[0])


def _find_caption(
    tokens: list[OCRToken], labels: list[str], exclude: list[str] | None = None,
) -> OCRToken | None:
    """
    The caption token for `labels`, in three tiers (2026-11-27, real licences of five states):
      1. find_label, unchanged (exact, split across two boxes, long-caption substitution);
      2. a caption whose first letters the frame, a finger or glare cut off -- "e of Birth:", "dress:",
         "uDaughter/Wife of:" (UP card photographed through a screen protector). Only captions of
         `truncated_from`+ letters, only the trailing `truncated_min`+ letters, only before a colon printed on the
         card, and never a caption in `exclude`;
      3. one inserted / dropped / changed letter in a long caption, at the token start ("Date of Blirth").
    Hindi captions from the config are matched on the raw text.
    """
    hit = find_label(tokens, labels, exclude=exclude)
    if hit is not None:
        return hit
    cfg = _config()
    t_from, t_min = int(cfg.get("truncated_from") or 7), int(cfg.get("truncated_min") or 5)
    exclude = exclude or []
    ordered = sorted(tokens, key=lambda t: (t.cy, t.x0))
    long_labels = [lab for lab in labels if len(lab) >= t_from]
    for token in ordered:
        text = token.text or ""
        if ":" not in text and "\uff1a" not in text:
            continue
        part = compact(re.split(r"[:\uff1a]", text, maxsplit=1)[0])
        if any(e in part for e in exclude):
            continue
        for lab in long_labels:
            for cand in (part, part[1:]):
                if t_min <= len(cand) < len(lab) and lab.endswith(cand):
                    return token
    for token in ordered:
        part = _label_part(token.text)
        if not part or any(e in part for e in exclude):
            continue
        for lab in labels:
            if len(lab) >= 9 and len(lab) - 1 <= len(part) <= len(lab) + 1 and approx_contains(lab, part, 1):
                return token
    return None


def _is_vertical(token: OCRToken) -> bool:
    """Text printed up the card's edge ("Date of First Issue", "CDOI:...") on an otherwise upright card."""
    return len(compact(token.text)) >= 4 and (token.y1 - token.y0) > 1.5 * (token.x1 - token.x0)


def _labelled_date(
    tokens: list[OCRToken], labels: list[str],
    exclude: OCRToken | None = None,
    exclude_labels: list[str] | None = None,
) -> tuple[str | None, OCRToken | None]:
    """
    Find a date near one of `labels`.

    `exclude` lets a caller retry after a collision: on a crowded header
    row, two adjacent date captions ("Issue Date", "Validity (TR)") can both
    have their nearest-by-y search land on the same value when it sits
    slightly closer in y than the token's own genuinely correct value further
    along the row. Retrying with that token excluded recovers the real,
    distinct value instead of leaving the field empty.
    """
    label = _find_caption(tokens, labels, exclude=exclude_labels)
    if label is None:
        return None, None

    # A whole row can arrive as ONE token carrying two captions and two
    # dates: "DOI:25/09/2023 VALID TILL:25/09/2043". Taking the token's first
    # date gives the issue date for both fields, so the expiry is either
    # wrong or -- once collision avoidance rejects the duplicate -- missing.
    # Reading the date that follows the MATCHED caption inside the token
    # resolves each field to its own value.
    scoped = _date_after_label_in_token(label, labels)
    if scoped and (exclude is None or label is not exclude):
        return scoped, label

    inline = _dated([label])
    if inline and (exclude is None or inline[0][1] is not exclude):
        return inline[0]
    value = value_after_label(
        tokens, label,
        lambda t: (
            bool(DATE_RE.search(t.text))
            and not is_gallery_timestamp(t.text)
            and (exclude is None or t is not exclude)
        ),
    )
    if value is not None:
        found = _dated([value])
        if found:
            return found[0]
    return None, None


def _labelled_name(
    tokens: list[OCRToken],
    labels: list[str],
    words: list[str],
    exclude: list[str] | None = None,
) -> tuple[str | None, OCRToken | None]:
    label = _find_caption(tokens, labels, exclude=exclude)
    if label is None:
        return None, None
    inline = strip_inline_label(label.text, words)
    inline = re.sub(r"^[:\s·.\-]+", "", inline)
    normalized = normalize_name(inline)
    if normalized and len(normalized) >= 4 and not is_label_token(inline):
        return normalized, label

    value = value_after_label(tokens, label, looks_like_name)
    if value is None:
        return None, None
    value = complete_value(tokens, value, looks_like_name)
    return normalize_name(value.text), value


# Content that is a known OTHER field, never address text. On a crowded
# card every value -- DOB, valid-till, name, DL number, vehicle class,
# blood group, date of issue -- sits in the SAME x-aligned column below the
# address label, interleaved with the genuine address lines rather than
# separated from them. A real card had its address swallow all of these:
# "ARCEK VALIDTILL: 06/01/1989 21/04/2035(NT) NARAYANAPPA KA0520150009483
# ... COV:MCWG ... DOI:22/04/2015". Filtering known-other-field lines out
# (rather than stopping at the first one, which would cut off genuine
# address lines that come AFTER them in this interleaved layout) keeps the
# real address text while dropping what plainly is not address content.
_NOT_ADDRESS_MARKERS = ("COV", "VALID", "B.G", "BG:", "DOI", "SIGN", "ISSUING")


def _looks_like_non_address(text: str) -> bool:
    if DATE_RE.search(text):
        return True
    key = compact(text)
    if key.startswith("PIN"):
        return True
    if any(marker.replace(".", "").replace(":", "") in key for marker in _NOT_ADDRESS_MARKERS):
        return True
    # A DL-number-shaped token: 2 letters, several digits, no address
    # punctuation (a genuine address line nearly always carries a comma).
    if re.fullmatch(r"[A-Z]{2}\d{10,17}", key) and "," not in text:
        return True
    # A malformed/partially-separated date ("22/042015", OCR having dropped
    # one of the separators) does not match DATE_RE but is still a run of
    # 6+ digits with no letters -- address text does not look like that.
    digits_only = re.sub(r"[^0-9]", "", text)
    if len(digits_only) >= 6 and not re.search(r"[A-Za-z]", text):
        return True
    return False


#: The card's own furniture (header, issuer, boxes) -- printed captions, never address text.
_CARD_CAPTIONS = ("DRIVINGLICENCE", "DRIVINGLICENSE", "INDIANUNION", "GOVERNMENTOF", "ISSUEDBY", "BLOODGROUP",
                  "ORGANDONOR", "FIRSTISSUE", "SONDAUGHTER", "WIFEOF")


def _is_caption(text: str) -> bool:
    """
    A line that carries one of THIS card's captions -- another field's label or the card's furniture -- is not
    address text (2026-11-05, a real Maharashtra licence: the address swallowed "Name:...", "Son/Daughter/Wife of:...",
    "Issue Date", "Indian Union Driving Licence", "Issued by Government of ...", "Blood Group", "Organ Donor", "Date
    of first issue"). The captions are the label lists this module already reads its fields by; short ones (NAME,
    DOB, DOI) count only at the start of the line, where a caption is printed.
    """
    key = compact(text)
    if not key:
        return False
    long_caps = [c for c in (*_NAME_LABELS, *_GUARDIAN_LABELS, *_DOB_LABELS, *_DOI_LABELS, *_VALID_LABELS,
                             *_DL_LABELS, *_CARD_CAPTIONS) if len(c) >= 6]
    if any(c in key for c in long_caps):
        return True
    return any(key.startswith(c) for c in ("NAME", "DOB", "DOI"))


def _extract_address(
    tokens: list[OCRToken], exclude: set[int] | None = None,
) -> tuple[str | None, OCRToken | None]:
    label = find_label(tokens, _ADDRESS_LABELS)
    if label is None:
        return None, None

    exclude = exclude or set()
    parts = [strip_inline_label(label.text, ["add", "address"]).lstrip(": ")]
    following = sorted(
        [
            t for t in tokens
            if t.cy > label.cy
            and abs(t.x0 - label.x0) < label.height * 4
            and id(t) not in exclude
        ],
        key=lambda t: t.cy,
    )
    for token in following:
        if (token.cy - label.cy) > label.height * 12:
            break
        if _looks_like_non_address(token.text) or _is_caption(token.text):
            continue
        parts.append(token.text)

    combined = " ".join(p for p in parts if p)
    return normalize_address(combined), label


#: An Indian PIN: six digits, never starting with 0, not part of a longer number.
_PIN_RE = re.compile(r"(?<!\d)[1-9]\d{5}(?!\d)")


def _extract_pin(tokens: list[OCRToken], address: str | None = None) -> tuple[str | None, OCRToken | None]:
    """
    The PIN: after a "PIN" / "PIN CODE" caption -- in the same token or the
    next one -- or, when no caption was read, the ONE six-digit PIN the address
    ends with ("... BENGALURU 560074"). Real licences mostly print it the second
    way: 4 of 6 ground-truth licences lost their PIN to the caption-only rule.
    Two different six-digit numbers in the address are ambiguous: none is taken.
    """
    for index, token in enumerate(tokens):
        key = compact(token.text)
        at = key.find("PIN")
        if at < 0:
            continue
        rest = re.sub(r"^PIN(CODE|NO)?", "", key[at:])
        pin = normalize_pin(rest[:6]) if _PIN_RE.match(rest) else None
        if pin:
            return pin, token
        if not rest and index + 1 < len(tokens):
            nxt = re.sub(r"\D", "", tokens[index + 1].text)
            if _PIN_RE.fullmatch(nxt or ""):
                return nxt, tokens[index + 1]
    if address:
        found = set(_PIN_RE.findall(address))
        if len(found) == 1:
            pin = found.pop()
            evidence = next((t for t in tokens if pin in re.sub(r"\D", "", t.text)), None)
            return pin, evidence
    return None, None


#: India Post PIN zones: the FIRST digit of a PIN is fixed by the state (public,
#: India Post). A licence's state code (its first two letters) therefore bounds
#: the PIN printed on it.
_PIN_ZONE = {
    **dict.fromkeys(("DL", "HR", "PB", "HP", "JK", "CH", "LA"), "1"),
    **dict.fromkeys(("UP", "UK", "UA"), "2"),
    **dict.fromkeys(("RJ", "GJ", "DD", "DN"), "3"),
    **dict.fromkeys(("MH", "MP", "CG", "GA"), "4"),
    **dict.fromkeys(("AP", "TS", "TG", "KA"), "5"),
    **dict.fromkeys(("TN", "KL", "PY", "LD"), "6"),
    **dict.fromkeys(("WB", "OR", "OD", "AS", "AR", "MN", "ML", "MZ", "NL", "TR", "SK", "AN"), "7"),
    **dict.fromkeys(("BR", "JH"), "8"),
}


def _pin_fits_state(pin: str | None, dl_number: str | None) -> bool:
    """Whether a PIN's zone digit agrees with the licence's state. Unknown -> True."""
    zone = _PIN_ZONE.get((dl_number or "")[:2].upper())
    return not (pin and zone) or pin[0] == zone


def _extract_vehicle_classes(tokens: list[OCRToken]) -> tuple[list[str] | None, OCRToken | None]:
    found: list[str] = []
    evidence: OCRToken | None = None
    codes = sorted(((compact(c), c.upper()) for c in VEHICLE_CLASSES if compact(c)), key=lambda c: -len(c[0]))
    for token in tokens:
        key = compact(token.text)
        for code, cov in codes:
            if key == code and cov not in found:
                found.append(cov)
                evidence = evidence or token
        # "COV:MCWG" / "COV:MCWG,LMV" -- the classes after the COV caption, in
        # one token. Read greedily against the KNOWN codes only (longest first),
        # so nothing outside the configured list is ever emitted.
        if key.startswith("COV") and len(key) > 3:
            rest = key[3:]
            while rest:
                hit = next(((code, cov) for code, cov in codes if rest.startswith(code)), None)
                if hit is None:
                    break
                if hit[1] not in found:
                    found.append(hit[1])
                    evidence = evidence or token
                rest = rest[len(hit[0]):]
    return (found or None), evidence


#: A date whose day/month or month/year separator OCR dropped: "2204/2015", "22/042015".
_GLUED_DATE = re.compile(r"(?<!\d)(\d{2})(\d{2})([/.\-])(\d{4})(?!\d)|(?<!\d)(\d{2})([/.\-])(\d{2})(\d{4})(?!\d)")


#: A date caption followed by eight glued digits (DDMMYYYY).
_CAPTIONED_8 = re.compile(r"((?:DOI|D\.?O\.?B|DOB|VALID\s*TILL|ISSUE\s*DATE)\s*[:：.\-]?\s*)(\d{8})(?!\d)", re.IGNORECASE)


def _repair_dates(tokens: list[OCRToken]) -> list[OCRToken]:
    """
    Restore the ONE separator OCR dropped from a date, only where the result is
    a real calendar date: "DOI：2204/2015" -> "DOI：22/04/2015". Without it the
    real issue date was unreadable and the card's reprint date ("CDOI") answered
    instead (dl1, 2026-10-05). A value that is not a valid day and month is left
    exactly as read.
    """
    def fix(m: re.Match) -> str:
        if m.group(1):
            d, mo, sep, y = m.group(1), m.group(2), m.group(3), m.group(4)
        else:
            d, sep, mo, y = m.group(5), m.group(6), m.group(7), m.group(8)
        try:
            date(int(y), int(mo), int(d))
        except ValueError:
            return m.group(0)
        return f"{d}{sep}{mo}{sep}{y}"

    def fix_captioned(m: re.Match) -> str:
        d, mo, y = m.group(2)[:2], m.group(2)[2:4], m.group(2)[4:]
        try:
            date(int(y), int(mo), int(d))
        except ValueError:
            return m.group(0)
        return f"{m.group(1)}{d}/{mo}/{y}"

    out = []
    for token in tokens:
        text = _GLUED_DATE.sub(fix, token.text)
        # BOTH separators lost, right after a date caption: "DOI：22042015"
        text = _CAPTIONED_8.sub(fix_captioned, text)
        out.append(token if text == token.text else token.model_copy(update={"text": text}))
    return out


#: The guardian caption as a rotated card prints it -- "S/O", read "So" / "Sio" --
#: matched as a WHOLE token only ("SO" is inside "SOUTH", "SOLAPUR" ...).
#: The slash is also read as "4", "1" or "L" ("S4o" on a real Karnataka card, dl1:
#: the caption was missed, the holder's name column was taken for the guardian's,
#: and the licence failed verification on a missing name).
_GUARDIAN_SHORT = {"SO", "SIO", "S0", "DO", "DIO", "WO", "WIO", "SDW", "SWD",
                   "S4O", "S1O", "SLO", "S40", "D4O", "D1O", "DLO", "W4O", "W1O", "WLO"}
# config captions.guardian_short adds read variants seen on real cards (whole-token only, like the set above)
_GUARDIAN_SHORT |= set(_captions("guardian_short", []))


def _guardian_label(tokens: list[OCRToken]) -> OCRToken | None:
    label = find_label(tokens, _GUARDIAN_LABELS, exclude=FOREIGN_NAME_LABELS)
    if label is not None:
        return label
    return next((t for t in sorted(tokens, key=lambda t: (t.cy, t.x0)) if compact(t.text) in _GUARDIAN_SHORT), None)


#: Caption words that are never a person's name ("Sign. Of Holder", "COV:MCWG").
_CAPTION_WORDS = ("SIGN", "HOLDER", "COV", "VALID", "DOI", "ADDRESS", "BLOOD", "FORM", "RULE", "AUTHORI",
                  "LICENCE", "LICENSE", "INDIA", "TRANSPORT")


def _person_name_token(token: OCRToken) -> bool:
    """A token that can be a person's name: name-shaped and carrying no caption word."""
    key = compact(token.text)
    return looks_like_name(token) and not any(word in key for word in _CAPTION_WORDS)


def _value_in_column(tokens: list[OCRToken], label: OCRToken, predicate) -> OCRToken | None:
    """On a rotated card, the value printed UNDER a caption in the caption's own column."""
    width = max(label.height, 8.0) * 3
    # BELOW THE CAPTION, NOT BESIDE IT: a value starts where the caption ends.
    # dl1's caption row also carried a stray "arcek" (y0 166, the captions'
    # own band); judged by centre it counted as "below" and, 36 px off the
    # column, beat the real guardian sitting 1 px off it further down.
    below = [t for t in tokens if t is not label and t.cy > label.cy + label.height * 0.5
             and t.y0 >= label.y1 - 2
             and abs(t.x0 - label.x0) <= width and predicate(t)]
    return min(below, key=lambda t: (t.cy - label.cy) + 3 * abs(t.x0 - label.x0), default=None)


def _column_owner(value: OCRToken | None, name_label: OCRToken | None,
                  guardian_label: OCRToken | None) -> str | None:
    """
    On a ROTATED card the captions form one row and each value sits under its
    own caption: the value belongs to the caption sharing its column. Returns
    "guardian" when the value read for the name sits in the guardian's column
    (dl1: the holder's name line was not read, and the father's name under
    "S/O" was taken as the holder's), else None.
    """
    if not (value and name_label and guardian_label):
        return None
    same_row = abs(name_label.cy - guardian_label.cy) <= max(name_label.height, guardian_label.height, 8.0) * 1.5
    if not same_row or abs(name_label.x0 - guardian_label.x0) < 20:
        return None
    if abs(value.x0 - guardian_label.x0) < abs(value.x0 - name_label.x0):
        return "guardian"
    return None


def _extract_dl_fields_base(tokens: list[OCRToken]) -> dict[str, tuple]:
    """Returns {field: (value, evidence_token)}."""
    out: dict[str, tuple] = {}
    tokens = _repair_dates(tokens)

    dl_number, dl_token = _extract_dl_number(tokens)
    out["dl_number"] = (dl_number, dl_token)

    # NOTE: anchoring the search to a region around the licence number was
    # tried and measured WORSE (47.5% -> 45.0%) on the multi-state set: the
    # number appears on both the front and the back of a card, so the region
    # frequently locked onto the wrong one. Reverted deliberately.
    scope = _upright_scope(tokens)

    out["name"] = _labelled_name(
        scope, _NAME_LABELS, ["name"],
        exclude=_GUARDIAN_LABELS + FOREIGN_NAME_LABELS,
    )
    out["guardian_name"] = _labelled_name(
        scope, _GUARDIAN_LABELS,
        [
            # Abbreviated forms.
            "s/d/w of", "s/d/w", "s/o", "d/o", "w/o", "son of", "father",
            # A real Telangana DL spells this out in full rather than
            # abbreviating it: "Son/Daughter/Wife of:BUCHAIAH" in one OCR
            # token. "son of" alone is not a substring of the compacted
            # text because "daughter" interrupts it, so the inline value
            # was never found and a spatial fallback grabbed an address
            # fragment ("SARVEL") instead of the real guardian ("BUCHAIAH").
            "son/daughter/wife of", "sondaughterwifeof",
        ],
        exclude=FOREIGN_NAME_LABELS,
    )
    guardian_label = _guardian_label(scope)
    name_label = find_label(scope, _NAME_LABELS, exclude=_GUARDIAN_LABELS + FOREIGN_NAME_LABELS)
    rotated = _column_owner(guardian_label, name_label, guardian_label) == "guardian"
    if out["guardian_name"][0] is None and guardian_label is not None:
        # a rotated card: the value under the caption, in its column; otherwise
        # the ordinary label search -- never a caption ("Sign. Of Holder")
        value = (_value_in_column(scope, guardian_label, _person_name_token) if rotated
                 else value_after_label(scope, guardian_label, _person_name_token))
        if value is not None and not rotated:
            value = complete_value(scope, value, _person_name_token)
        if value is not None and normalize_name(value.text):
            out["guardian_name"] = (normalize_name(value.text), value)
    name_cleared = False
    if _column_owner(out["name"][1], name_label, guardian_label) == "guardian":
        # the value is the guardian's; the holder's own name was not read --
        # MISSING, not the father's name and not a fallback guess
        if out["guardian_name"][0] is None:
            out["guardian_name"] = out["name"]
        out["name"] = (None, None)
        name_cleared = True
    out["date_of_birth"] = _labelled_date(scope, _DOB_LABELS)

    # A reading that cannot be a birth date is evidence the search landed on
    # the wrong nearby value, exactly like the future-issue-date case below.
    # One real licence read its year as 1582. Retry without that token, and
    # leave the field missing rather than confidently wrong.
    dob_value, dob_tok = out["date_of_birth"]
    if dob_value and not plausible_dob(dob_value):
        retry = _labelled_date(scope, _DOB_LABELS, exclude=dob_tok)
        out["date_of_birth"] = retry if plausible_dob(retry[0]) else (None, None)

    out["date_of_issue"] = _labelled_date(
        scope, _DOI_LABELS, exclude_labels=_DOI_EXCLUDE
    )
    # A date read off the CARD REPRINT caption ("CDOI") is not the licence's
    # issue date, however near it sits: missing beats wrong (dl1, 2026-10-05).
    if out["date_of_issue"][1] is not None and any(
            e in compact(out["date_of_issue"][1].text) for e in _DOI_EXCLUDE):
        out["date_of_issue"] = (None, None)

    # A licence cannot be issued in the future -- unlike the earlier
    # collision-retry (which guessed between two EQUALLY plausible dates and
    # produced a swap), this is an independent, unambiguous signal that the
    # search landed on the wrong nearby value. On a crowded header row the
    # "Issue Date" label sat directly above two glued dates; the search
    # picked the wrong one, returning 2028 as an issue date while today is
    # 2026. Retrying excludes that token and accepts a plausible result;
    # otherwise the field is left missing rather than confidently wrong.
    doi_value, doi_tok = out["date_of_issue"]
    if doi_value:
        try:
            implausible = date.fromisoformat(doi_value) > date.today()
        except ValueError:
            implausible = False
        if implausible:
            retry = _labelled_date(
                scope, _DOI_LABELS, exclude=doi_tok,
                exclude_labels=_DOI_EXCLUDE,
            )
            retry_value = retry[0]
            if retry_value and date.fromisoformat(retry_value) <= date.today():
                out["date_of_issue"] = retry
            else:
                out["date_of_issue"] = (None, None)
    out["valid_till"] = _labelled_date(scope, _VALID_LABELS)

    # A holder cannot be born after the licence was issued. When the two
    # contradict each other one of them came from the wrong token, and the
    # birth date is the one without an independent plausibility check of its
    # own, so it is dropped. Missing beats wrong.
    if not dob_precedes_issue(out["date_of_birth"][0], out["date_of_issue"][0]):
        out["date_of_birth"] = (None, None)

    out["address"] = _extract_address(scope)
    out["pin_code"] = _extract_pin(scope, out["address"][0])
    # an OCR digit slip ("841434" read "341434" on a Bihar licence) puts the PIN
    # in another state's zone: dropped, never reported -- missing beats wrong
    if not _pin_fits_state(out["pin_code"][0], out["dl_number"][0]):
        out["pin_code"] = (None, None)
    out["vehicle_classes"] = _extract_vehicle_classes(scope)

    # Fallback for layouts with no "Name" caption at all. A real Bihar DL
    # prints the holder's name directly beneath the DL number/date row with
    # no label preceding it, so the labelled search above finds nothing --
    # the same situation PAN already handles for its own unlabelled layouts.
    # Anchored on the DL number using the identical invariant: the name sits
    # below the identifier and above the guardian/address block.
    if out["name"][0] is None and not name_cleared:
        dl_tok = out["dl_number"][1]
        used = {id(t) for t in (out["guardian_name"][1], out["address"][1]) if t}
        candidates = [
            t for t in scope
            if looks_like_name(t)
            and t.confidence >= 0.80
            and id(t) not in used
            and not DATE_RE.search(t.text)
            and not _is_caption(t.text)
            and not any(w in compact(t.text) for w in _CAPTION_WORDS + _FURNITURE_WORDS)
        ]
        # THE NAME LINE SITS DIRECTLY ABOVE THE BIRTH-DATE CAPTION and below the date row (Sarathi cards whose
        # "Name:" caption was cut off or not read, 2026-11-27 real UP / MH licences): bounded by both when known.
        dob_cap = _find_caption(scope, _DOB_LABELS)
        if dob_cap is not None:
            dated_above = [t.y1 for t in scope if DATE_RE.search(t.text) and t.cy < dob_cap.cy - dob_cap.height * 0.6]
            floor = max(dated_above, default=float("-inf"))
            bounded = [t for t in candidates if floor - 2 <= t.y0 and t.cy < dob_cap.cy - dob_cap.height * 0.5
                       and (dob_cap.cy - t.cy) <= dob_cap.height * 4]
            if bounded:
                candidates = [max(bounded, key=lambda t: t.cy)]
        if dl_tok is not None:
            below = [t for t in candidates if t.cy > dl_tok.cy]
            if below:
                candidates = below
        # Only trust the address as an upper bound when it is geometrically
        # sane (below the DL number, as address always is). On one real card
        # address extraction itself latched onto a garbled "Validity" token
        # sitting ABOVE the name -- using that as a boundary excluded the
        # real name entirely rather than bounding the search usefully.
        # A low-confidence address extraction is not trustworthy enough to use
        # as a search boundary either: on the same card, "address" itself
        # was a 0.64-confidence misread of a validity date, sitting just
        # below the DL number -- close enough to pass a bare y-position
        # check, but still well above the real name.
        addr_tok = out["address"][1]
        if (
            addr_tok is not None
            and addr_tok.confidence >= 0.80
            and (dl_tok is None or addr_tok.cy > dl_tok.cy)
        ):
            candidates = [t for t in candidates if t.cy < addr_tok.cy]
        candidates.sort(key=lambda t: t.cy)
        if candidates:
            out["name"] = (normalize_name(candidates[0].text), candidates[0])

    # The name label can collide with the guardian label on some layouts.
    if (
        out["name"][1] is not None
        and out["guardian_name"][1] is not None
        and out["name"][1] is out["guardian_name"][1]
    ):
        out["guardian_name"] = (None, None)

    # Date of birth, date of issue and valid-till must each be distinct
    # dates. On a crowded label row (every caption on one line, values in a
    # single stacked column beneath) three separate label searches can land
    # on the SAME value when a genuine one was never read by OCR -- a real
    # card returned its date of birth as the valid-till date, which then
    # read as expired. Presenting one date under two official fields is a
    # stronger wrong signal than leaving the collided field unresolved, so
    # whichever field's label sits closer to the shared token wins and the
    # other is cleared.
    # Date of birth, date of issue and valid-till must each be distinct
    # dates. On a crowded label row two adjacent captions can both search
    # onto the same value -- retrying the second field excluding that token
    # was tried and made things WORSE on a real card: date_of_issue kept an
    # already-wrong pick (nearest by y, not by column) and valid_till's
    # retry then landed on the genuinely-correct OTHER date, producing two
    # confidently wrong, swapped values instead of one missing field. A
    # wrong date is worse than an absent one, so collisions are cleared
    # rather than resolved by guessing which field is more likely right.
    date_fields = ("date_of_birth", "date_of_issue", "valid_till")
    for i, field_a in enumerate(date_fields):
        for field_b in date_fields[i + 1:]:
            tok_a, tok_b = out[field_a][1], out[field_b][1]
            if tok_a is None or tok_a is not tok_b:
                continue

            # Sharing a token is only a collision when it produced the SAME
            # date. A compact back-of-card row arrives as one token carrying
            # two captions and two values -- "DOI:25/09/2023 VALID
            # TILL:25/09/2043" -- and each field reads the date following its
            # own caption. Those are two distinct, correctly-sourced values,
            # not two searches landing on one; clearing them loses the expiry
            # on every card printed that way.
            if out[field_a][0] and out[field_b][0] and out[field_a][0] != out[field_b][0]:
                continue

            if field_a == "date_of_birth":
                # Date of birth is independently sourced (its own label
                # search, separately age-checked) and never guessed at, so
                # if another field's search lands on that exact token it is
                # unambiguously wrong for that field -- unlike the DOI/
                # valid-till case below, this is not a guess between two
                # equally plausible candidates. A real card had valid_till's
                # search grab the DOB value ("06/01/1989") because it was
                # merely closer in y than the genuine valid-till date
                # further down the same column; retrying excludes that
                # specific, already-confirmed token.
                labels_b = {"date_of_issue": _DOI_LABELS, "valid_till": _VALID_LABELS}[field_b]
                retry_value, retry_tok = _labelled_date(scope, labels_b, exclude=tok_a)
                # The retry avoided the DOB collision, but on a card where
                # the field's genuine value was simply never read by OCR at
                # all (a real Bangalore DL's true valid-till date), it can
                # land on date_of_issue's token instead -- silently
                # duplicating one field's date into another. Checking
                # against every OTHER already-resolved date field, not just
                # the one that triggered this retry, catches that.
                # Two different OCR tokens can independently read the same
                # real-world date (separate detections that normalise to an
                # identical string), so object identity alone is not enough
                # here -- the VALUE is checked too. A real card's DOI was
                # read twice this way, and the retry silently duplicated it
                # into valid_till despite the tokens being distinct objects.
                other_field = next(f for f in date_fields if f not in (field_a, field_b))
                other_value, other_tok = out[other_field]
                duplicates_other = retry_tok is not None and (
                    retry_tok is other_tok or retry_value == other_value
                )
                if duplicates_other:
                    retry_value, retry_tok = None, None
                out[field_b] = (retry_value, retry_tok) if retry_value else (None, None)
            else:
                # date_of_issue vs valid_till: both are independently
                # plausible near-present-day dates with no reliable way to
                # tell which is which from a collision alone. Retrying here
                # previously swapped them (both wrong, confidently) on a
                # real card, so this case is still cleared rather than
                # guessed.
                out[field_b] = (None, None)

    return out


#: Card furniture words that are never a person's name (the unlabelled-name fallback).
_FURNITURE_WORDS = ("VALIDITY", "ISSUE", "DATE", "ORGAN", "DONOR", "GROUP", "SIGNATURE", "UNION", "GOVERNMENT",
                    "ISSUED", "DRIVING", "OFINDIA")


def _upright_scope(tokens: list[OCRToken]) -> list[OCRToken]:
    """On an upright card, the tokens without the vertical edge text; a sideways read keeps everything."""
    vertical = [t for t in tokens if _is_vertical(t)]
    if not vertical or len(vertical) * 2 >= len(tokens):
        return tokens
    return [t for t in tokens if not _is_vertical(t)]


_VALIDITY_CLASS_RE = re.compile(r"([A-Z]{3,10})\s*[\(\[]\s*(NT|TR|T)\b", re.IGNORECASE)


def _span(token: OCRToken, start: int, end: int) -> tuple[float, float]:
    """The x-range of characters [start, end) of a token, assuming even character widths."""
    n = max(1, len(token.text or ""))
    w = token.x1 - token.x0
    return token.x0 + w * start / n, token.x0 + w * end / n


def _caption_segments(token: OCRToken) -> list[tuple[str, float, float]]:
    """
    The date captions inside one token, each with its own x-range: a header row read as ONE box ("Issue Date
    Validity (NT)") carries two captions over two different columns. Kinds: doi, nt, tr.
    """
    import difflib

    text = token.text or ""
    up = text.upper()
    segs: list[tuple[str, float, float]] = []
    for m in _VALIDITY_CLASS_RE.finditer(up):
        word = m.group(1)
        if word.startswith("VALID") or difflib.SequenceMatcher(None, word, "VALIDITY").ratio() >= 0.5:
            segs.append(("nt" if m.group(2) == "NT" else "tr", *_span(token, m.start(), m.end())))
    chars = [(i, c) for i, c in enumerate(up) if c.isalnum()]
    key = "".join(c for _, c in chars)
    if not any(e in key for e in _DOI_EXCLUDE):
        for lab in sorted(_DOI_LABELS, key=len, reverse=True):
            at = key.find(lab)
            if at >= 0 and len(lab) >= 5:
                segs.append(("doi", *_span(token, chars[at][0], chars[at + len(lab) - 1][0] + 1)))
                break
    return segs


def _header_row_dates(tokens: list[OCRToken]) -> dict[str, tuple[str, OCRToken]]:
    """
    The Sarathi header row: "Issue Date | Validity (NT) | Validity (TR)" with each date printed UNDER its own
    caption (2026-11-27, real TS / BR / MH / UP licences). Every caption segment takes the date whose column is
    nearest its own, on the line just below; a caption with no date under it (an empty TR column) gets nothing.
    A row OCR read as one box ("02/05/202304/04/2027") is split into its dates, each with its own x-range.
    """
    segs = [(kind, x0, x1, t) for t in tokens for kind, x0, x1 in _caption_segments(t)]
    if not any(kind in ("nt", "tr") for kind, *_ in segs):
        return {}
    row = [s for s in segs if s[0] in ("nt", "tr")]
    # an unreadable caption ending in DATE on the validity row ("owveDate") is the issue-date caption
    if not any(kind == "doi" for kind, *_ in segs):
        for t in tokens:
            part = _label_part(t.text)
            if (part.endswith("DATE") and "BIRTH" not in part and not any(t is s[3] for s in row)
                    and any(abs(t.cy - s[3].cy) <= max(t.height, s[3].height) * 1.2 for s in row)):
                segs.append(("doi", t.x0, t.x1, t))
    dates = []
    for t in tokens:
        if is_gallery_timestamp(t.text):
            continue
        for m in DATE_RE.finditer(t.text or ""):
            iso = normalize_date(m.group(0))
            if iso:
                dates.append((iso, *_span(t, m.start(), m.end()), t))
    pairs = []
    for si, (kind, sx0, sx1, st) in enumerate(segs):
        scx = (sx0 + sx1) / 2
        for di, (iso, dx0, dx1, dt) in enumerate(dates):
            if dt is st or not (dt.cy > st.cy + st.height * 0.3 and dt.cy - st.cy <= st.height * 3.0):
                continue
            dist = abs((dx0 + dx1) / 2 - scx)
            if dist <= max(sx1 - sx0, dx1 - dx0) * 0.75:
                pairs.append((dist, si, di))
    out: dict[str, tuple[str, OCRToken]] = {}
    used_s, used_d = set(), set()
    for _dist, si, di in sorted(pairs):
        if si in used_s or di in used_d:
            continue
        used_s.add(si)
        used_d.add(di)
        kind = segs[si][0]
        if kind not in out:
            out[kind] = (dates[di][0], dates[di][3])
    return out


def _value_column_address(tokens: list[OCRToken], label: OCRToken, used: set[int]) -> list[OCRToken] | None:
    """
    A table layout ("Permanent Address : At. post ..." -- DigiLocker; "ADDRESS : 4327 ..." -- Karnataka Form-7):
    the value starts to the RIGHT of the caption and continues down the same column until a row whose caption
    column carries a new caption, a gap, or the PIN. None when nothing sits beside the caption (stacked layout).
    """
    h = label.height
    beside = [t for t in tokens if t is not label and id(t) not in used and t.x0 > label.x1 - h * 0.3
              and label.cy - h * 1.6 <= t.cy <= label.cy + h * 0.6
              and not _is_caption(t.text) and not _looks_like_non_address(t.text)]
    if not beside:
        return None
    colon = [t for t in beside if (t.text or "").lstrip()[:1] in (":", "：")]
    if colon:
        first = min(colon, key=lambda t: t.y0)
    else:
        first = min(beside, key=lambda t: abs(t.cy - label.cy))
    parts, last, col = [first], first, first.x0
    for t in sorted((t for t in tokens if t.cy > first.cy + first.height * 0.5 and id(t) not in used
                     and t is not label), key=lambda t: t.cy):
        if _PIN_RE.search(re.sub(r"\s", "", parts[-1].text)):
            break
        if t.y0 - last.y1 > max(last.height, h) * 1.6:
            break
        if abs(t.x0 - col) > h * 2.0:
            # a caption in the caption column, on a new row, ends the value
            # (the caption's own second line -- "Permanent / Address" -- is not a new caption)
            if t.x1 < col - h * 0.5 and abs(t.cy - last.cy) > last.height * 0.6 and t.y0 > label.y1:
                break
            continue
        if (_is_caption(t.text) or _looks_like_non_address(t.text)) and not _PIN_RE.fullmatch(compact(t.text)):
            break
        parts.append(t)
        last = t
    return parts


def _stacked_address(tokens: list[OCRToken], label: OCRToken, used: set[int]) -> list[OCRToken]:
    """Sarathi layout: the address lines UNDER the caption, left-aligned with it, ending at the PIN line."""
    h = label.height
    lines = sorted((t for t in tokens if t is not label and id(t) not in used
                    and t.cy >= label.cy - h * 0.5 and label.x0 - h * 2 <= t.x0 <= label.x0 + h * 3),
                   key=lambda t: t.cy)
    parts: list[OCRToken] = []
    last = label
    for t in lines:
        if t.y0 - last.y1 > max(last.height, h) * 2.5:
            break
        if (_is_caption(t.text) or _looks_like_non_address(t.text)) and not _PIN_RE.fullmatch(compact(t.text)):
            continue
        parts.append(t)
        last = t
        if _PIN_RE.search(re.sub(r"\s", "", t.text)):
            break
    return parts


def _extract_address_layout(tokens: list[OCRToken], used: set[int]) -> tuple[str | None, OCRToken | None]:
    label = _find_caption(tokens, _ADDRESS_LABELS)
    if label is None:
        return None, None
    inline = strip_inline_label(label.text, ["permanent address", "present address", "address", "add"])
    if len(compact(inline.lstrip(":： "))) >= 4:
        return None, None                       # value glued to the caption: the classic extractor handles it
    parts = _value_column_address(tokens, label, used)
    if parts is None:
        parts = _stacked_address(tokens, label, used)
    parts = sorted(parts, key=lambda t: (t.cy, t.x0))
    text = " ".join((p.text or "").lstrip(":： ") for p in parts).strip()
    if not text:
        return None, None
    return normalize_address(text), label


#: A PIN at the end of the address whose digits OCR read as look-alike letters ("YADADRI-SO&2S3").
_PIN_LOOKALIKE = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "S": "5", "B": "8", "&": "8", "Z": "2", "G": "6"}
_PIN_TAIL = re.compile(r"(?:^|[\s,\-.])([0-9ODQILSB&ZG]{6})\W*$")


def _repair_pin_tail(address: str | None, zone: str | None) -> tuple[str | None, str | None]:
    """
    POSITION-AWARE PIN repair: only the six characters ending the address, only when at least two are real
    digits, only look-alike letters become digits, and only when the result is a PIN in the issuing state's zone.
    Returns (pin, repaired address) or (None, address).
    """
    if not address or not zone:
        return None, address
    m = _PIN_TAIL.search(address.upper())
    if not m:
        return None, address
    raw = m.group(1)
    if sum(c.isdigit() for c in raw) < 2:
        return None, address
    pin = "".join(_PIN_LOOKALIKE.get(c, c) for c in raw)
    if not (_PIN_RE.fullmatch(pin) and pin[0] == zone):
        return None, address
    return pin, address[: m.start(1)] + pin + address[m.end(1):]


def _table_continuation(tokens: list[OCRToken], value: OCRToken | None) -> OCRToken | None:
    """
    A TABLE-LAYOUT value wrapped onto the next line (DigiLocker: "NAME : SASHIKANT SANJAY" / "KANDEKAR", line
    spacing 1.6x the text, wider than complete_value's touching-lines rule). Taken only when the value sits to
    the right of something on its own row (a caption column exists), the next line starts in the value's column,
    nothing at all is printed left of it on that row (an empty caption cell), and it is name-shaped. One line.
    """
    if value is None:
        return None
    h = value.height
    if not any(t is not value and abs(t.cy - value.cy) < h * 0.6 and t.x1 <= value.x0 + h * 0.5 for t in tokens):
        return None
    below = [t for t in tokens if t is not value and 0 <= t.y0 - value.y1 <= h * 1.2
             and abs(t.x0 - value.x0) <= h * 1.5 and 0.75 <= t.height / h <= 1.33]
    if len(below) != 1:
        return None
    cand = below[0]
    row = [t for t in tokens if t is not cand and abs(t.cy - cand.cy) < h * 0.6]
    if row or not _person_name_token(cand) or _is_caption(cand.text):
        return None
    return OCRToken(text=f"{value.text} {cand.text}", confidence=min(value.confidence, cand.confidence),
                    x0=min(value.x0, cand.x0), y0=value.y0, x1=max(value.x1, cand.x1), y1=cand.y1)


def _listed_vehicle_classes(tokens: list[OCRToken]) -> tuple[list[str] | None, OCRToken | None]:
    """A class list printed as one value ("LMV,MCWG" beside "Authorization to Drive"): every part a known class."""
    known = {compact(c): c.upper() for c in VEHICLE_CLASSES if compact(c)}
    for t in tokens:
        parts = [compact(x) for x in re.split(r"[,/;]", (t.text or "").lstrip(":\uff1a ")) if compact(x)]
        if len(parts) >= 2 and all(x in known for x in parts):
            return [known[x] for x in parts], t
    return None, None


def _ymd(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


def extract_dl_fields(tokens: list[OCRToken]) -> dict[str, tuple]:
    """
    Returns {field: (value, evidence_token)}.

    The classic label search (_extract_dl_fields_base) and then the state-aware layer (2026-11-27):
      - the Sarathi header row (Issue Date / Validity NT / Validity TR) read column by column; valid_till is the
        configured preference (NT, then an unmarked expiry, then TR);
      - the address read by layout (table value column, or stacked lines under the caption), the PIN repaired
        only at its own position and only inside the issuing state's PIN zone;
      - date sanity across the card: birth < issue <= today, issue < expiry, the holder at least
        `min_age_at_issue` at issue. A value that breaks it is dropped: missing beats wrong.
    """
    out = _extract_dl_fields_base(tokens)
    tokens = _repair_dates(tokens)
    scope = _upright_scope(tokens)
    cfg = _config()

    header = _header_row_dates(scope)
    if header:
        if "doi" in header:
            out["date_of_issue"] = header["doi"]
        for kind in [str(p).lower() for p in (cfg.get("valid_till_preference") or ["nt", "generic", "tr"])]:
            if kind in header:
                out["valid_till"] = header[kind]
                break
            if kind == "generic" and out["valid_till"][0] and not any(k in header for k in ("nt", "tr")):
                break

    for field in ("name", "guardian_name"):
        value, tok = out[field]
        if value and tok is not None:
            joined = _table_continuation(scope, tok)
            if joined is not None and normalize_name(joined.text):
                out[field] = (normalize_name(joined.text), joined)
    if out["vehicle_classes"][0] is None:
        listed = _listed_vehicle_classes(scope)
        if listed[0]:
            out["vehicle_classes"] = listed

    used = {id(v[1]) for k, v in out.items() if k in ("name", "guardian_name", "dl_number") and v[1] is not None}
    addr = _extract_address_layout(scope, used)
    if addr[0]:
        out["address"] = addr

    zone = _pin_zone_for((out["dl_number"][0] or "")[:2]) or _pin_zone_for(_issuer_state(tokens))
    if out["pin_code"][0] is None and out["address"][0]:
        pin, repaired = _repair_pin_tail(out["address"][0], zone)
        if pin:
            out["pin_code"] = (pin, out["address"][1])
            out["address"] = (repaired, out["address"][1])
        else:
            found = _extract_pin(scope, out["address"][0])
            if found[0] and (zone is None or found[0][0] == zone):
                out["pin_code"] = found

    dob, doi, vt = (_ymd(out[k][0]) for k in ("date_of_birth", "date_of_issue", "valid_till"))
    min_age = int(cfg.get("min_age_at_issue") or 16)
    if dob and doi and (doi.year - dob.year - ((doi.month, doi.day) < (dob.month, dob.day))) < min_age:
        out["date_of_birth"] = (None, None)
    # an expiry BEFORE the issue date is legal (a duplicate or TR renewal printed after the NT class lapsed), so only
    # an impossible span is dropped
    if doi and vt and vt.year - doi.year > int(cfg.get("max_validity_years") or 41):
        out["valid_till"] = (None, None)
    return out


__all__ = ["extract_dl_fields"]
