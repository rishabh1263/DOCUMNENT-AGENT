
"""
Document Agent pipeline.

    classify -> extract -> normalize -> validate -> confidence -> result

Normalization happens inside the field extractors (they return canonical
values); this module owns orchestration, validation, confidence and timing.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from app.agents.document_agent import validate as V
from app.agents.document_agent.normalize import name_key, repair_date_text
from app.agents.document_agent.classify import classify
from app.agents.document_agent.fields.dl import extract_dl_fields
from app.agents.document_agent.fields.passport import extract_passport_fields
from app.agents.document_agent.fields.voter import extract_voter_fields
from app.agents.document_agent.fields.pan import extract_pan_fields
from app.agents.document_agent import (
    name_spacing,
    preprocess,
    preprocess_plan,
    quality,
)
from app.agents.document_agent.ocr import get_engine
from app.agents.document_agent.schemas import (
    DocumentExtractionResult,
    DocumentStatus,
    DocumentType,
    ExtractedField,
    FieldStatus,
    OCRToken,
    ProcessingTimes,
    ValidationStatus,
)

logger = logging.getLogger(__name__)

# field -> (validator, required)
PAN_SPEC = {
    "pan_number": (V.validate_pan, True),
    "name": (V.validate_name, True),
    "father_name": (V.validate_name, False),
    # a minor's PAN is valid data: plausibility only, no adult age floor (validate_dob_any_age)
    # REQUIRED (owner's PAN element table 2026-12-15: DOB mandatory; missing -> manual review, not a reject)
    "date_of_birth": (V.validate_dob_any_age, True),
}

DL_SPEC = {
    "dl_number": (V.validate_dl_number, True),
    "name": (V.validate_name, True),
    "guardian_name": (V.validate_name, False),
    "date_of_birth": (V.validate_dob, True),
    "date_of_issue": (V.validate_past_date, False),
    "valid_till": (V.validate_expiry, False),
    "address": (
        lambda v: (
            (ValidationStatus.VALID, None)
            if v
            else (ValidationStatus.NOT_VALIDATED, None)
        ),
        False,
    ),
    "pin_code": (V.validate_pin, False),
    "vehicle_classes": (V.validate_vehicle_classes, False),
}

# Confidence below this is reported but flagged UNCERTAIN for human review.
UNCERTAIN_BELOW = 0.55


# relation_name (2026-11-04): a Voter ID's father / husband name lost its space ("RAMESHVERMA") on 24 of 36 synthetic
# held-out cards -- the same OCR line merge as the holder's name, recovered by the same letters-identical guard
NAME_FIELDS = {"name", "father_name", "guardian_name", "relation_name", "mother_name", "spouse_name"}

# A single word at least this long suggests the recogniser merged two names.
# The letters-identical guard in name_spacing still decides what is accepted,
# so a false trigger costs time but can never corrupt a value.
SUSPICIOUS_WORD_LEN = 8


def _passport_name_spacing(image, tokens: list, raw: dict) -> int:
    """THE PASSPORT'S MERGED NAMES (2026-12-03, owner: "spacing proper hori h na"). The passport name comes from the
    MRZ, whose evidence token is the MRZ line itself -- a Tesseract crop of it has no spaces to give, so "MOHAMMED
    ABDUL" stayed "MOHAMMEDABDUL" and "R K" stayed "RK". The PRINTED surname / given-name line holds the same letters:
    its crop is re-read (name_spacing.recover, letters-identical guard), and the full name is rebuilt from the two.
    Returns the number of Tesseract reads."""
    reads = 0
    changed = False
    for key in ("given_names", "surname"):
        value, _token = raw.get(key, (None, None))
        if not value or (" " in str(value) and max(len(w) for w in str(value).split()) < SUSPICIOUS_WORD_LEN
                         and len(_letters_only(str(value))) > 3):
            continue                                  # already spaced, or nothing long enough to be merged
        letters = _letters_only(str(value))
        printed = next((t for t in tokens if "<" not in (t.text or "") and _letters_only(t.text) == letters), None)
        if printed is None or len(letters) < 2:
            continue
        reads += 1
        try:
            spaced = name_spacing.recover(image, printed, value=str(value)) if len(letters) >= 6 else None
        except Exception:  # noqa: BLE001 - spacing is an enhancement; the value stands
            spaced = None
        if not spaced and len(letters) <= 3:
            # INITIALS ("RK"): too short for the Tesseract guard (6 letters) -- printed as separate letters, they are
            spaced = " ".join(letters) if _printed_initials(image, printed, len(letters)) else None
        if spaced and spaced != value:
            raw[key] = (spaced, raw[key][1])
            changed = True
    if changed:
        parts = [raw.get(k, (None, None))[0] for k in ("given_names", "surname")]
        token = (raw.get("name") or (None, None))[1]
        raw["name"] = (" ".join(p for p in parts if p), token)
    return reads


def _letters_only(text: str) -> str:
    return re.sub(r"[^A-Z]", "", str(text or "").upper())


def _printed_initials(image, token, count: int) -> bool:
    """Whether a short name token was printed as SEPARATE letters ("R K", not "RK"): in its crop, exactly count-1
    blank column runs between the inked parts, each at least a quarter of the line height wide -- the spaces the
    recogniser dropped (letters set solid are a few pixels apart). Unsure -> False: the name stays as read."""
    try:
        import numpy as np

        box = (int(token.x0), int(token.y0), int(token.x1), int(token.y1))
        grey = np.asarray(image.crop(box).convert("L"), dtype=np.float32)
        if grey.size == 0 or grey.shape[0] < 6 or count < 2:
            return False
        ink = (grey < (grey.mean() - 0.5 * grey.std())).sum(axis=0) > 0
        cols = np.flatnonzero(ink)
        if cols.size == 0:
            return False
        inner = ink[cols[0]:cols[-1] + 1]
        gaps, run = [], 0
        for on in inner:
            if on:
                if run:
                    gaps.append(run)
                run = 0
            else:
                run += 1
        wide = [g for g in gaps if g >= 0.25 * grey.shape[0]]
        return len(wide) == count - 1
    except Exception:  # noqa: BLE001 - unsure: keep the name as read
        return False


def _reconcile_spacing(field_name: str, value: str, tess: dict, raw: dict) -> str | None:
    """
    The spacing of one merged name, from Tesseract's read AND the card's other names (2026-11-27, real PAN).

    Tesseract also splits one printed word at a tight letter pair ("RAMCHANDRA" -> "RAMCHA NDRA"), and its
    letters-identical guard cannot see that. So where the card's other names (as read, or as Tesseract re-spaced
    them) already explain part of this one, those words fix the split; inside the part they do not explain, a
    Tesseract break is kept only when it isolates a word the card prints elsewhere ("DEEPAK|GAJANAN" beside a
    father "GAJANAN ..."), and is otherwise dropped. Without any such card words, Tesseract's read stands as before.
    Letters are never changed; None when neither source can re-space the name.
    """
    t = _drop_implausible_breaks(tess.get(field_name))
    others = {n: ((tess.get(n) or (raw.get(n) or (None,))[0]), None) for n in NAME_FIELDS if n != field_name}
    vocab = {w for v, _ in others.values() for w in str(v or "").upper().split() if len(w) >= 2}
    sibling = _split_by_card_words(str(value), field_name, others) if vocab else None
    if not sibling and not t:
        # neither Tesseract nor a printed sibling word: the shared family name of two merged names
        return _split_by_shared_affix(str(value), field_name, others)
    if not sibling:
        return t
    if not t:
        return sibling if not _still_merged(sibling, field_name, others) else None
    # Tesseract's break positions, in letters
    cuts, pos = set(), 0
    for word in t.split()[:-1]:
        pos += len(word)
        cuts.add(pos)
    out, pos = [], 0
    for word in sibling.split():
        start, end = pos, pos + len(word)
        pos = end
        if word in vocab or len(word) < SUSPICIOUS_WORD_LEN:
            out.append(word)
            continue
        inner = sorted(c - start for c in cuts if start < c < end)
        pieces = [word[a:b] for a, b in zip([0] + inner, inner + [len(word)])]
        out.extend(pieces)
    return " ".join(out)


#: the full-resolution retry: only when the first pass read the upload at 1/FULLRES_MIN_FACTOR or less of its size;
#: the upload is then read with its long side at FULLRES_SIDE (the recogniser's own cap is 2000)
FULLRES_MIN_FACTOR = 1.5
FULLRES_SIDE = 2048

_VOWELS = set("AEIOU")
#: a shared family name must be at least this long to be split off
_AFFIX_MIN = 4


def _plausible_start(word: str) -> bool:
    return len(word) >= 3 and (word[0] in _VOWELS or word[1] in _VOWELS or word[:2] in _onsets())


def _split_by_shared_affix(value: str, field_name: str, others: dict) -> str | None:
    """
    Two names on one card, BOTH read merged ("HITESHSHARMA", father "RATIRAMSHARMA"): the letters they share at the
    end (or start) are the family name, printed as its own word on both. Split there -- longest shared run first,
    shortened until the split leaves a plausible word start on both sides ("HKUMAR" -> "KUMAR"). Letters are never
    changed; None when nothing is shared or no split is plausible.
    """
    word = str(value).upper()
    if " " in word or len(word) < SUSPICIOUS_WORD_LEN or not _onsets():
        return None
    for other_value, _ in others.values():
        other = str(other_value or "").upper()
        if " " in other or len(other) < SUSPICIOUS_WORD_LEN:      # the other name must be merged too
            continue
        # ONLY AT THE POINT THE TWO NAMES DIVERGE, never shortened: "SURESHKUMAR" / "SUBHASHKUMAR" share "SHKUMAR"
        # and no rule here can tell that the family name is "KUMAR" -- such a pair is left merged (letters intact)
        # rather than split wrongly. A divergence between two vowels is not trusted either ("...A|SHARMA" twice).
        n = 0
        while n < min(len(word), len(other)) and word[-1 - n] == other[-1 - n]:
            n += 1
        if (n >= _AFFIX_MIN and len(word) - n >= 3 and len(other) - n >= 3
                and not (word[-1 - n] in _VOWELS and other[-1 - n] in _VOWELS)
                and _plausible_start(word[-n:]) and _plausible_start(word[:-n])):
            return f"{word[:-n]} {word[-n:]}"
        n = 0
        while n < min(len(word), len(other)) and word[n] == other[n]:
            n += 1
        if (n >= _AFFIX_MIN and len(word) - n >= 3 and len(other) - n >= 3
                and not (word[n] in _VOWELS and other[n] in _VOWELS)
                and _plausible_start(word[n:]) and _plausible_start(other[n:])):
            return f"{word[:n]} {word[n:]}"
    return None


def _onsets() -> frozenset:
    """Allowed two-consonant word starts (app/config/name_spacing.yaml), read once."""
    global _ONSETS
    if _ONSETS is None:
        try:
            import yaml
            from pathlib import Path

            path = Path(__file__).resolve().parents[2] / "config" / "name_spacing.yaml"
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            _ONSETS = frozenset(str(x).upper() for x in data.get("allowed_consonant_onsets") or [])
        except Exception:  # noqa: BLE001 - no config: no break is judged implausible
            _ONSETS = frozenset()
    return _ONSETS


_ONSETS: frozenset | None = None


def _drop_implausible_breaks(spaced: str | None) -> str | None:
    """Join back a Tesseract break whose second word starts with a consonant pair no name starts with."""
    if not spaced:
        return spaced
    onsets = _onsets()
    if not onsets:
        return spaced
    out: list[str] = []
    for word in spaced.split():
        if (out and len(word) >= 2 and word[0] not in _VOWELS and word[1] not in _VOWELS
                and word[:2] not in onsets):
            out[-1] += word
            continue
        out.append(word)
    return " ".join(out)


def _still_merged(spaced: str, field_name: str, raw: dict) -> bool:
    """Whether a sibling split left a long word that is not itself a word another name field printed."""
    vocab = {w for name in NAME_FIELDS if name != field_name
             for w in str((raw.get(name) or (None,))[0] or "").upper().split()}
    words = spaced.split()
    # a long word BETWEEN two of the card's own words is that person's own name, not a merge (2026-12-22, real PAN:
    # "MAHESHBHAI RAMANBHAI SHAH" beside the holder "SHAH AMIT MAHESHBHAI" was thrown back as still merged)
    return any(len(w) >= SUSPICIOUS_WORD_LEN and w not in vocab
               and not (0 < i < len(words) - 1 and words[i - 1] in vocab and words[i + 1] in vocab)
               for i, w in enumerate(words))


def _split_by_card_words(value: str, field_name: str, raw: dict) -> str | None:
    """
    A merged name re-spaced with the words the card's OTHER name fields already carry, or None.

    Every long merged word must split, exactly and entirely, into those words (at least two of them, each 2+
    letters); the letters are never changed, only grouped. A word that cannot be split that way leaves the whole
    name to the Tesseract recovery, as before.
    """
    vocab = {w for name in NAME_FIELDS if name != field_name
             for w in str((raw.get(name) or (None,))[0] or "").upper().split() if len(w) >= 2 and w.isalpha()}
    if not vocab:
        return None

    def split(word: str) -> list[str] | None:
        best: dict[int, list[str]] = {0: []}
        for i in range(1, len(word) + 1):
            for w in vocab:
                j = i - len(w)
                if j >= 0 and j in best and word[j:i] == w:
                    cand = best[j] + [w]
                    if i not in best or len(cand) < len(best[i]):
                        best[i] = cand
        if len(word) in best:
            return best[len(word)]
        # ONE UNKNOWN WORD IN THE MIDDLE (2026-12-22, real PAN: father "MAHESHBHAIRAMANBHAISHAH" beside the holder
        # "SHAH AMIT MAHESHBHAI" -- the father's own first name between two of the card's words): the card's words at
        # both ends, one part of 3+ letters between them; the longest known ends win; tried
        # BEFORE one unknown end, which would leave the middle word glued to the known end
        best_middle = None
        for a in range(2, len(word) - 4):
            head = split_known(word[:a])
            if not head:
                continue
            for b in range(len(word) - 2, a + 2, -1):
                tail = split_known(word[b:])
                if tail and b - a >= 3:
                    known = a + (len(word) - b)
                    if best_middle is None or known > best_middle[0]:
                        best_middle = (known, head + [word[a:b]] + tail)
        if best_middle is not None:
            return best_middle[1]
        # ONE first name the card does not repeat ("RAMESH" + the shared surname "SHARMA"): a single unknown part of
        # 3+ letters at the start or the end, the rest entirely the card's own words
        for cut in range(3, len(word) - 1):
            head, tail = word[:cut], word[cut:]
            rest = split_known(tail)
            if rest:
                return [head] + rest
            rest = split_known(word[:len(word) - cut])
            if rest and len(word[len(word) - cut:]) >= 3:
                return rest + [word[len(word) - cut:]]
        return None

    def split_known(word: str) -> list[str] | None:
        best: dict[int, list[str]] = {0: []}
        for i in range(1, len(word) + 1):
            for w in vocab:
                j = i - len(w)
                if j >= 0 and j in best and word[j:i] == w:
                    cand = best[j] + [w]
                    if i not in best or len(cand) < len(best[i]):
                        best[i] = cand
        return best.get(len(word))

    out, changed = [], False
    for word in value.upper().split():
        # a long word the card prints whole in another name ("RAJENDRA" beside a father "RAJENDRA MAHALE") is a
        # word, not a merge (2026-11-27, real MH licence: it made the whole split fail)
        if len(word) < SUSPICIOUS_WORD_LEN or word in vocab:
            out.append(word)
            continue
        parts = split(word)
        if not parts or len(parts) < 2:
            return None
        out.extend(parts)
        changed = True
    return " ".join(out) if changed else None


def _build_field(
    value,
    token,
    validator,
    field_name: str = "",
) -> ExtractedField:
    if value is None:
        return ExtractedField(status=FieldStatus.MISSING)

    status, error = validator(value)
    ocr_conf = float(token.confidence) if token is not None else 0.0

    # Confidence combines how well OCR read the text with whether the value
    # survived deterministic validation. An INVALID value is never confident.
    if status is ValidationStatus.INVALID:
        confidence = min(ocr_conf, 0.30)
        field_status = FieldStatus.UNCERTAIN
    else:
        confidence = ocr_conf
        field_status = (
            FieldStatus.UNCERTAIN
            if ocr_conf < UNCERTAIN_BELOW
            else FieldStatus.EXTRACTED
        )

    return ExtractedField(
        value=value,
        confidence=round(confidence, 4),
        status=field_status,
        validation=status,
        validation_error=error,
        evidence=(token.text if token is not None else None),
        ocr_confidence=round(ocr_conf, 4),
        match_key=(
            name_key(str(value))
            if field_name in NAME_FIELDS
            else None
        ),
    )


def _quad_tilt(tokens: list) -> float | None:
    """The card's tilt in degrees from the OCR quads (PIL convention: image.rotate(tilt) levels it): the median angle
    of the long lines when at least 3 agree (70% within 6 degrees); None when unsure or under 10 degrees."""
    long_lines = [t for t in tokens or [] if getattr(t, "quad_angle", None) is not None
                  and getattr(t, "quad_len", 0) >= 2.5 * max(1.0, getattr(t, "quad_thick", 0))]
    if len(long_lines) < 3:
        return None
    angles = sorted(t.quad_angle for t in long_lines)
    tilt = angles[len(angles) // 2]
    if abs(tilt) < 10 or sum(abs(a - tilt) <= 6 for a in angles) < 0.7 * len(angles):
        return None
    return tilt


def _level_tokens(tokens: list) -> list:
    """Copies of the tokens with a tilted card's lines turned level about the origin -- for the field extractor's line
    order only (_quad_tilt decides); otherwise the tokens come back as they are."""
    import math

    if (os.getenv("DOCUMENT_LEVEL_TOKENS", "true") or "true").strip().lower() in {"0", "false", "no", "off"}:
        return tokens
    tilt = _quad_tilt(tokens)
    if tilt is None:
        return tokens
    c, s = math.cos(math.radians(-tilt)), math.sin(math.radians(-tilt))
    level = []
    for t in tokens:
        cx, cy = t.cx, t.cy
        nx, ny = cx * c - cy * s, cx * s + cy * c
        width = getattr(t, "quad_len", None) or (t.x1 - t.x0)
        height = getattr(t, "quad_thick", None) or (t.y1 - t.y0)
        if getattr(t, "quad_angle", None) is None:
            width, height = t.x1 - t.x0, t.y1 - t.y0
        level.append(t.model_copy(update={"x0": nx - width / 2, "x1": nx + width / 2,
                                          "y0": ny - height / 2, "y1": ny + height / 2}))
    return level


def extract_from_tokens(
    tokens: list[OCRToken],
    *,
    ocr_ms: float = 0.0,
    ocr_engine: str = "",
    image=None,
    force_type: DocumentType | None = None,
) -> DocumentExtractionResult:
    """
    Run the pipeline over already-OCR'd tokens.

    `image` is optional and used only to recover word spacing inside name
    fields. Without it the pipeline behaves exactly as before, so callers
    that supply tokens alone are unaffected.

    Name spacing optimization:
      - First determine whether any name field is suspicious.
      - If at least one suspicious name exists, run Tesseract ONCE over the
        whole image using name_spacing.word_map().
      - Reuse those word boxes for every suspicious name field.
      - recover_from_words() applies the existing letters-identical safety
        guard before accepting any recovered value.

    This avoids running Tesseract separately for name, father_name and/or
    guardian_name.
    """
    started = time.perf_counter()

    # -----------------------------------------------------------------------
    # Classification
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    doc_type, classification_confidence = classify(tokens)
    # The reverse of an ID card carries no masthead, so it classifies as
    # UNKNOWN on its own. When the front has already identified the
    # document, that answer is carried over rather than rediscovered.
    if force_type is not None and doc_type is DocumentType.UNKNOWN:
        doc_type = force_type
        classification_confidence = max(classification_confidence, 0.5)
    classification_ms = (time.perf_counter() - t0) * 1000

    if doc_type is DocumentType.UNKNOWN:
        total = (time.perf_counter() - started) * 1000 + ocr_ms
        from app.agents.document_agent.classify import other_documents as _others

        _seen = _others(tokens, DocumentType.UNKNOWN)            # an Aadhaar page: another document in the file

        return DocumentExtractionResult(
            warnings=(["multiple_documents=" + ",".join(_seen)] if _seen else []),
            document_type=DocumentType.UNKNOWN,
            status=DocumentStatus.UNSUPPORTED,
            classification_confidence=round(
                classification_confidence,
                4,
            ),
            ocr_engine=ocr_engine,
            errors=[
                "Document type could not be identified from OCR content."
            ],
            processing=ProcessingTimes(
                ocr_ms=round(ocr_ms, 2),
                classification_ms=round(classification_ms, 2),
                total_ms=round(total, 2),
            ),
        )

    # -----------------------------------------------------------------------
    # Field extraction
    # -----------------------------------------------------------------------
    spec = (
        PAN_SPEC
        if doc_type is DocumentType.PAN
        else VOTER_SPEC if doc_type is DocumentType.VOTER_ID
        else PASSPORT_SPEC if doc_type is DocumentType.PASSPORT
        else DL_SPEC
    )

    extractor = {
        DocumentType.PAN: extract_pan_fields,
        DocumentType.VOTER_ID: extract_voter_fields,
        DocumentType.PASSPORT: extract_passport_fields,
    }.get(doc_type, extract_dl_fields)

    t0 = time.perf_counter()
    # Look-alike letters inside DATE-SHAPED runs only ("O7/O6/2OO4"), kept only when the result is a real
    # date (normalize.repair_date_text); every other token reaches the extractor untouched.
    field_tokens = []
    for token in tokens:
        repaired = repair_date_text(token.text)
        field_tokens.append(token if repaired == token.text else token.model_copy(update={"text": repaired}))
    # A CAMERA STAMP ("17-06-2026 17:22" over the place name) is the camera's, not the card's: with the name hidden
    # the place name under the stamp was read as the holder's name and PASSED (negative test 2026-12-15)
    from app.agents.verification.basic import _card_tokens

    field_tokens = _card_tokens(field_tokens)
    raw = extractor(_level_tokens(field_tokens))
    if doc_type is DocumentType.PASSPORT and (raw.get("page") or (None,))[0] == "ADDRESS":
        spec = PASSPORT_ADDRESS_SPEC                 # the passport's address page: its own fields
    extraction_ms = (time.perf_counter() - t0) * 1000

    # -----------------------------------------------------------------------
    # Name spacing recovery
    #
    # IMPORTANT OPTIMIZATION:
    #
    # OLD:
    #   name          -> Tesseract crop
    #   father_name   -> Tesseract crop
    #   guardian_name -> Tesseract crop
    #
    # NEW:
    #   suspicious names
    #        ↓
    #   ONE Tesseract whole-image word pass
    #        ↓
    #   reuse word boxes for every suspicious name
    #
    # The existing letters-identical guard remains the final safety check.
    # -----------------------------------------------------------------------
    spacing_ms = 0.0
    spacing_calls = 0

    if image is not None and name_spacing.enabled():

        suspicious_fields: list[tuple[str, str, OCRToken]] = []
        sibling_fallback: dict[str, tuple] = {}

        # Cheap pass first. Do not invoke Tesseract at all unless at least
        # one name actually looks suspicious.
        # THE RELATION NAMES FIRST (2026-11-27, real MH licence): NAME_FIELDS is a set, so the holder's name could be
        # split against a father name still merged ("RAJENDRAMAHALE"), fail, and fall to Tesseract -- while the father
        # name, split a moment later by the holder's words, was the vocabulary it needed.
        for field_name in sorted(NAME_FIELDS, key=lambda n: (n == "name", n)):
            value, token = raw.get(
                field_name,
                (None, None),
            )

            if value is None or token is None:
                continue

            words = str(value).split()

            if not words:
                continue

            if max(len(word) for word in words) < SUSPICIOUS_WORD_LEN:
                continue

            # THE CARD'S OTHER NAMES FIRST (2026-11-05): a guardian "RAJENDRAMAHALE" beside a holder "MAHALE MANSI
            # RAJENDRA" is the same letters as two words the card already spaced. Split by those words -- letters
            # identical, as the Tesseract guard requires -- and the ~2 s crop read is not needed.
            sibling = _split_by_card_words(str(value), field_name, raw)
            if sibling is not None and not _still_merged(sibling, field_name, raw):
                raw[field_name] = (sibling, token)
                continue
            # A SPLIT THAT LEFT A MERGED WORD (2026-11-27, real PAN): the sibling words were themselves merged
            # ("GAJANANRAMCHANDRA MAHALE"), so "DEEPAKGAJANANMAHALE" became "DEEPAKGAJANAN MAHALE". The Tesseract
            # read decides; the partial split is kept only if Tesseract cannot improve on it.
            if sibling is not None:
                sibling_fallback[field_name] = (sibling, token)

            suspicious_fields.append(
                (
                    field_name,
                    str(value),
                    token,
                )
            )

        # Only pay for Tesseract when there is something worth recovering.
        if suspicious_fields:
            t_spacing = time.perf_counter()

            try:
                # Targeted crops, NOT a whole-image Tesseract pass.
                #
                # Measured on the sample set, one whole-image word map costs
                # 842-1520ms while cropping just the suspicious name regions
                # costs 368-419ms for the same result. The crop path also
                # handles tokens that merged a label with its value
                # ("S/D/W of: RAMESH VERMA"), which the word map does not.
                # CONCURRENTLY: each name is an independent Tesseract read of its
                # own crop (a separate process), so two names cost one read's
                # time instead of two -- the same reads, the same guard, the
                # same results. Measured on a licence: 2 reads, ~345 ms in series.
                spacing_calls += len(suspicious_fields)
                if len(suspicious_fields) > 1:
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=len(suspicious_fields)) as pool:
                        recovered = list(pool.map(
                            lambda item: name_spacing.recover(image, item[2], value=item[1]),
                            suspicious_fields))
                else:
                    recovered = [name_spacing.recover(image, token, value=value)
                                 for _, value, token in suspicious_fields]
                tess = {field_name: spaced for (field_name, _v, _t), spaced in zip(suspicious_fields, recovered)}
                for field_name, value, token in suspicious_fields:
                    final = _reconcile_spacing(field_name, value, tess, raw)
                    if final:
                        raw[field_name] = (final, token)
                    elif field_name in sibling_fallback:
                        raw[field_name] = sibling_fallback[field_name]
                # AGAIN WITH THE NAMES TESSERACT SPACED (2026-12-21, real PAN read at 1024 px: holder "RAHULKUMARVERMA",
                # father "KUMARVERMA" -- the holder was split against the still-merged father, then Tesseract spaced
                # the father; the holder is now split by the father's spaced words)
                for field_name in sorted(NAME_FIELDS, key=lambda n: (n == "name", n)):
                    value, token = raw.get(field_name, (None, None))
                    if value and token is not None and _still_merged(str(value), field_name, raw):
                        again = _split_by_card_words(str(value), field_name, raw)
                        if again and not _still_merged(again, field_name, raw):
                            raw[field_name] = (again, token)

            except Exception as exc:
                # Name spacing is an enhancement. Never fail the document
                # extraction because the optional recovery pass failed.
                logger.debug(
                    "Optimized name spacing failed: %s",
                    exc,
                )

            spacing_ms = (
                time.perf_counter() - t_spacing
            ) * 1000

    if image is not None and doc_type is DocumentType.PASSPORT and name_spacing.enabled():
        t_pp = time.perf_counter()
        spacing_calls += _passport_name_spacing(image, tokens, raw)
        spacing_ms += (time.perf_counter() - t_pp) * 1000

    # -----------------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()

    fields: dict[str, ExtractedField] = {}

    for name, (validator, _required) in spec.items():
        value, token = raw.get(
            name,
            (None, None),
        )

        fields[name] = _build_field(
            value,
            token,
            validator,
            field_name=name,
        )

    # A NAME THAT IS ONLY CAPTION WORDS ("AME" of "Name", "DATE" of "Date of Birth") is what was left beside a hidden
    # or erased value: not read (negative test 2026-12-15 -- documents.yaml caption_words)
    from app.agents.verification.rules import caption_like

    for name in NAME_FIELDS & set(fields):
        if fields[name].value is not None and caption_like(doc_type.value, fields[name].value):
            fields[name] = ExtractedField(status=FieldStatus.MISSING)

    validation_ms = (
        time.perf_counter() - t0
    ) * 1000

    # -----------------------------------------------------------------------
    # Cross-field validation
    # -----------------------------------------------------------------------
    warnings = V.cross_validate_dates(
        fields.get(
            "date_of_birth",
            ExtractedField(),
        ).value,
        fields.get(
            "date_of_issue",
            ExtractedField(),
        ).value,
        fields.get(
            "valid_till",
            ExtractedField(),
        ).value,
    )
    # ONE DOCUMENT PER PHOTO (hard negative test 2026-12-01): a PAN and a licence of two different people in one photo
    # was read as ONE PAN with the licence holder's name and date of birth. Another document's own identifier on
    # the page says so; the workflow then asks for a photo of one document.
    from app.agents.document_agent.classify import other_documents, shown_on_a_screen

    others = other_documents(tokens, doc_type)
    if others:
        warnings = list(warnings or []) + ["multiple_documents=" + ",".join(others)]
    # A CAPTION WITH NOTHING UNDER IT (owner 2026-12-14): "Father's Name" printed, its value erased -> the workflow
    # never passes it (documents.yaml required_when_captioned)
    from app.agents.verification.rules import captioned_but_blank

    blank = captioned_but_blank(doc_type.value, tokens, fields)
    if blank:
        warnings = list(warnings or []) + ["caption_without_value=" + ",".join(blank)]
    if shown_on_a_screen(tokens, doc_type):
        warnings = list(warnings or []) + ["screen_recapture=status_bar"]
    # AN EPIC NUMBER THE LOOK-ALIKE REPAIR PRODUCED (2026-12-09): a tampered "AB12345678" and a genuine "ABI2345678"
    # read with its I as 1 give the same text -- the number is kept, but the workflow never PASSes it unseen
    if doc_type is DocumentType.VOTER_ID:
        from app.agents.document_agent.fields.voter import epic_read_exactly

        epic = fields.get("epic_number", ExtractedField()).value
        if epic and not epic_read_exactly(tokens, epic):
            warnings = list(warnings or []) + ["identifier_repaired=epic_number"]
    # THE SAME FOR PAN AND THE LICENCE NUMBER (2026-12-09 audit: both go through a look-alike repair -- O/0, I/1, S/5,
    # B/8 -- and a repaired number PASSED unseen; industry practice: an OCR-corrected identifier is confirmed with the
    # issuer or by a person). The number is kept; a PASS becomes REVIEW (workflow IDENTIFIER_REPAIRED).
    from app.agents.document_agent.fields.common import compact as _compact

    for _field in {DocumentType.PAN: ("pan_number",), DocumentType.DRIVING_LICENCE: ("dl_number",)}.get(doc_type, ()):
        _value = fields.get(_field, ExtractedField()).value
        _want = _compact(str(_value or ""))
        # read as printed: in one token, or split over neighbouring tokens ("MH12" "20190012345") joined in order
        if _want and not any(_want in _compact(t.text) for t in tokens)                 and _want not in _compact("".join(t.text for t in tokens)):
            warnings = list(warnings or []) + [f"identifier_repaired={_field}"]

    # -----------------------------------------------------------------------
    # Required-field status
    # -----------------------------------------------------------------------
    required = [
        n
        for n, (_v, req) in spec.items()
        if req
    ]

    missing_required = [
        n
        for n in required
        if fields[n].status is FieldStatus.MISSING
    ]

    invalid_required = [
        n
        for n in required
        if fields[n].validation is ValidationStatus.INVALID
    ]

    if missing_required or invalid_required:
        status = DocumentStatus.PARTIAL
    else:
        status = DocumentStatus.SUCCESS

    if len(missing_required) == len(required):
        status = DocumentStatus.FAILED

    errors = []

    if missing_required:
        errors.append(
            f"Required fields missing: {missing_required}"
        )

    if invalid_required:
        errors.append(
            f"Required fields failed validation: {invalid_required}"
        )

    # -----------------------------------------------------------------------
    # Total timing
    # -----------------------------------------------------------------------
    total = (
        (time.perf_counter() - started) * 1000
        + ocr_ms
    )

    return DocumentExtractionResult(
        document_type=doc_type,
        status=status,
        classification_confidence=round(
            classification_confidence,
            4,
        ),
        fields=fields,
        ocr_engine=ocr_engine,
        errors=errors,
        warnings=warnings,
        processing=ProcessingTimes(
            ocr_ms=round(ocr_ms, 2),
            classification_ms=round(classification_ms, 2),
            extraction_ms=round(extraction_ms, 2),
            validation_ms=round(validation_ms, 2),
            name_spacing_ms=round(spacing_ms, 2),
            name_spacing_calls=spacing_calls,
            total_ms=round(total, 2),
        ),
    )


PASSPORT_SPEC: dict[str, tuple] = {
    # The MRZ carries a check digit on every field, so these are verified by
    # the document itself rather than by a format rule imposed here.
    "passport_number": (V.validate_passthrough, True),
    "name": (V.validate_name, True),
    # children hold passports: plausibility only (validate_dob_any_age)
    "date_of_birth": (V.validate_dob_any_age, True),
    "surname": (V.validate_name, False),
    "given_names": (V.validate_name, False),
    "nationality": (V.validate_passthrough, False),
    "issuing_country": (V.validate_passthrough, False),
    "sex": (V.validate_passthrough, False),
    "date_of_expiry": (V.validate_passthrough, False),
    "personal_number": (V.validate_passthrough, False),

    # Required. A passport whose composite check digit fails has a misread
    # MRZ, and every value taken from it is suspect -- that must surface as a
    # failed field rather than pass quietly.
    "mrz_verified": (V.validate_bool_true, True),
    "mrz_valid": (V.validate_bool_true, False),
    "mrz_warnings": (V.validate_passthrough, False),
}


#: THE PASSPORT'S ADDRESS PAGE (fields/passport_address.py, 2026-12-02): no MRZ, no date of birth or expiry -- the
#: number (it is printed on this page too, the link to the data page) and the address are what it is for.
PASSPORT_ADDRESS_SPEC: dict[str, tuple] = {
    "passport_number": (V.validate_passthrough, True),
    "address": (V.validate_passthrough, True),
    "pin_code": (V.validate_pin, False),
    "father_name": (V.validate_name, False),
    "mother_name": (V.validate_name, False),
    "spouse_name": (V.validate_name, False),
    "file_number": (V.validate_passthrough, False),
    "old_passport_number": (V.validate_passthrough, False),
    "page": (V.validate_passthrough, False),
}


VOTER_SPEC: dict[str, tuple] = {
    # Required: the number and the elector's name are what a KYC check needs.
    "epic_number": (V.validate_epic, True),
    "name": (V.validate_name, True),
    # Optional: a card prints a relation, and either a date of birth OR an
    # age -- never both. Marking either required would make every card
    # PARTIAL.
    "relation_name": (V.validate_name, False),
    "relation_type": (V.validate_passthrough, False),
    "gender": (V.validate_gender, False),
    "date_of_birth": (V.validate_dob, False),
    "age": (V.validate_age, False),
    "address": (V.validate_passthrough, False),
}


def merge_results(
    results: list[DocumentExtractionResult],
) -> DocumentExtractionResult:
    """
    Combine per-page results for one document.

    An ID card split across pages carries different fields on each side. The
    first page that produced a value for a field wins, and a later page can
    only fill a gap -- it never overwrites something already read, so a
    low-confidence reverse-side echo cannot displace a clean front-side value.
    """
    usable = [r for r in results if r.document_type is not DocumentType.UNKNOWN]
    if not usable:
        return results[0] if results else DocumentExtractionResult(
            document_type=DocumentType.UNKNOWN, status=DocumentStatus.FAILED
        )

    # The page that identified the document leads. Choosing whichever page had
    # the most fields let the reverse side -- dense with address and note text
    # but carrying no masthead -- take over, and its low-confidence guess at a
    # name displaced the correct one printed on the front.
    # A PASSPORT'S DATA PAGE LEADS its address page (review 2026-12-02, P0): the address page's "page" field and its
    # spec must never take over the merged passport (the merge then needed only a number and an address -- a failed
    # MRZ became SUCCESS), and its printed number never displaces the data page's (it can be the OLD passport's).
    def _is_address_page(r: DocumentExtractionResult) -> bool:
        p = (r.fields or {}).get("page")
        return r.document_type is DocumentType.PASSPORT and p is not None and p.value == "ADDRESS"

    data_pages = [r for r in usable if not _is_address_page(r)]
    base = max(data_pages or usable, key=lambda r: r.classification_confidence)
    disagree: list[str] = []

    for other in usable:
        if other is base or other.document_type is not base.document_type:
            continue
        from_address_page = _is_address_page(other) and not _is_address_page(base)
        for name, field in other.fields.items():
            if field.status is not FieldStatus.EXTRACTED:
                continue
            if from_address_page and name == "page":
                continue                             # the merged passport is the data page's, with its spec
            existing = base.fields.get(name)
            if from_address_page and existing is not None and existing.status is FieldStatus.EXTRACTED:
                # the address page only ADDS fields; a value both pages carry (the number) that differs -> review
                if str(existing.value or "").upper() != str(field.value or "").upper():
                    disagree.append(name)
                continue
            if existing is None or existing.status is not FieldStatus.EXTRACTED:
                base.fields[name] = field
                continue

            incoming_rank = _evidence_rank(field)
            existing_rank = _evidence_rank(existing)

            if incoming_rank > existing_rank:
                # A value that passes its format check outranks one that does
                # not, however confidently the recogniser read the bad one --
                # OCR confidence measures legibility, not correctness.
                base.fields[name] = field
            elif (
                incoming_rank == existing_rank
                and field.confidence > existing.confidence + 0.15
            ):
                # Same standing: only a clearly better read replaces an
                # existing value, so a marginal difference never disturbs a
                # good one.
                base.fields[name] = field

    # Each page result already carries the CUMULATIVE OCR time of its own
    # escalation passes, so summing them again double-counts: one card
    # reported 92624ms of OCR inside a 14888ms request. Take the largest
    # per-page figure, which is the real cost of the slowest page.
    base.processing.ocr_ms = round(
        max((r.processing.ocr_ms for r in results), default=0.0), 2
    )
    base.processing.ocr_passes = sum(r.processing.ocr_passes for r in results)
    base.warnings.append(f"Merged {len(results)} page(s) of one document.")
    # ANOTHER DOCUMENT ON ANY PAGE (2026-12-14): page 2 of a "PAN then Aadhaar" PDF reported the Aadhaar number; the
    # merge kept only the lead page's warnings and the file was VERIFIED. Every page's finding is carried.
    others = sorted({t for r in results for w in (r.warnings or []) if str(w).startswith("multiple_documents=")
                     for t in str(w).split("=", 1)[1].split(",") if t})
    # a later page that is a DIFFERENT card (a PAN PDF whose page 2 is a licence) is another document too: the merge
    # below skips such a page, so without this the file was VERIFIED from page 1 alone
    others = sorted(set(others) | {r.document_type.value for r in usable if r.document_type is not base.document_type})
    if others:
        base.warnings = [w for w in base.warnings if not str(w).startswith("multiple_documents=")]
        base.warnings.append("multiple_documents=" + ",".join(others))
    # a caption blank on one page is fine when another page of the card carries the value
    blank = sorted({f for r in results for w in (r.warnings or []) if str(w).startswith("caption_without_value=")
                    for f in str(w).split("=", 1)[1].split(",") if f})
    base.warnings = [w for w in base.warnings if not str(w).startswith("caption_without_value=")]
    still = [f for f in blank if getattr((base.fields or {}).get(f), "value", None) in (None, "", [])]
    if still:
        base.warnings.append("caption_without_value=" + ",".join(still))
    if disagree:
        base.warnings.append("pages_disagree=" + ",".join(sorted(set(disagree))))

    spec = _spec_for(base)
    # missing OR failed validation, as for one page (review 2026-12-02: a passport whose MRZ check digits failed --
    # mrz_verified read, INVALID -- was SUCCESS after the merge)
    missing = [
        n for n, (_v, required) in spec.items()
        if required and (
            base.fields.get(n) is None
            or base.fields[n].status is not FieldStatus.EXTRACTED
            or base.fields[n].validation is ValidationStatus.INVALID
        )
    ]
    base.status = DocumentStatus.SUCCESS if not missing else DocumentStatus.PARTIAL
    return base


_VALIDATION_RANK = {
    ValidationStatus.VALID: 2,
    ValidationStatus.NOT_VALIDATED: 1,
    ValidationStatus.INVALID: 0,
}


def _evidence_rank(field: ExtractedField) -> int:
    """
    How much a page's reading of a field should be trusted against another's.

    Whether the value survived its format check comes first: a front-side PAN
    that validates must not be displaced by a reverse-side echo that merely
    read louder.
    """
    return _VALIDATION_RANK.get(field.validation, 1)


def _spec_for(document_type: Any) -> dict[str, tuple]:
    """the field spec of a document type -- or, given a RESULT, of that result (a passport's address page has its own)"""
    if isinstance(document_type, DocumentExtractionResult):
        result = document_type
        page = (result.fields or {}).get("page")
        if result.document_type is DocumentType.PASSPORT and page is not None and page.value == "ADDRESS":
            return PASSPORT_ADDRESS_SPEC
        document_type = result.document_type
    if document_type is DocumentType.PAN:
        return PAN_SPEC
    if document_type is DocumentType.VOTER_ID:
        return VOTER_SPEC
    if document_type is DocumentType.PASSPORT:
        return PASSPORT_SPEC
    return DL_SPEC


def _quality(
    result: DocumentExtractionResult,
) -> tuple[int, int]:
    """(required fields resolved, total fields resolved) -- higher is better."""
    if result.document_type is DocumentType.UNKNOWN:
        return (-1, -1)

    # Voter ID and Passport were both measured against DL_SPEC, so a complete
    # EPIC card looked like a licence missing dl_number and valid_till. That
    # made escalation fire on documents that had nothing left to recover.
    spec = _spec_for(result)

    required = sum(
        1
        for n, (_v, req) in spec.items()
        if req
        and result.fields.get(n)
        and result.fields[n].status is FieldStatus.EXTRACTED
    )

    total = sum(
        1
        for f in result.fields.values()
        if f.status is FieldStatus.EXTRACTED
    )

    return (required, total)


def _is_complete(
    result: DocumentExtractionResult,
) -> bool:
    """
    Whether a second OCR pass is worth its cost.

    Previously this demanded status == SUCCESS, so a document missing only an
    OPTIONAL field triggered the enhanced pass -- a full extra OCR run on a
    1.6x larger image, several seconds, for a field that may simply not be
    printed on that card. Escalation now happens only when a REQUIRED field
    is absent or invalid.
    """
    if result.document_type is DocumentType.UNKNOWN:
        return False

    spec = _spec_for(result)

    for field_name, (_validator, required) in spec.items():
        if not required:
            continue

        field = result.fields.get(field_name)

        if field is None or field.status is FieldStatus.MISSING:
            return False

        if field.validation is ValidationStatus.INVALID:
            return False

    return True


def extract_document_image(
    image,
    engine_name: str | None = None,
    force_type: DocumentType | None = None,
) -> DocumentExtractionResult:
    """
    Run the pipeline on an in-memory PIL image.

    Preferred for uploads. Writing the upload to disk makes on-access
    antivirus scan the new file, and that scan competes with OCR for CPU on
    the same cores. Measured on the reporting host, the SAME image took
    1035ms of OCR in-memory versus 9416ms routed through a temporary file.
    """
    try:
        engine = get_engine(engine_name)

    except Exception as exc:
        logger.exception("OCR engine unavailable")

        return DocumentExtractionResult(
            document_type=DocumentType.UNKNOWN,
            status=DocumentStatus.FAILED,
            errors=[f"OCR engine unavailable: {type(exc).__name__}"],
        )

    return _run_passes(
        engine,
        image,
        force_type=force_type,
    )


def extract_document(
    image_path: str,
    engine_name: str | None = None,
    force_type: DocumentType | None = None,
) -> DocumentExtractionResult:
    """
    Full path: OCR the image, then run the pipeline.

    A standard pass handles good scans. If it does not produce a complete
    document, the image is retried with contrast enhancement and then with
    rotations. Escalation only costs time on documents that actually need it,
    and the best attempt wins -- never the last one.
    """
    try:
        engine = get_engine(engine_name)

    except Exception as exc:
        logger.exception("OCR engine unavailable")

        return DocumentExtractionResult(
            document_type=DocumentType.UNKNOWN,
            status=DocumentStatus.FAILED,
            errors=[f"OCR engine unavailable: {type(exc).__name__}"],
        )

    try:
        image = preprocess.load(image_path)

    except Exception as exc:
        logger.exception(
            "Could not open %s",
            image_path,
        )

        return DocumentExtractionResult(
            document_type=DocumentType.UNKNOWN,
            status=DocumentStatus.FAILED,
            ocr_engine=engine.name,
            errors=[
                f"Could not open image: {type(exc).__name__}"
            ],
        )

    return _run_passes(
        engine,
        image,
        force_type=force_type,
    )


@dataclass
class Recognition:
    """
    One completed recognition, including the evidence it was based on.

    `_run_passes` used to discard the tokens and the image variant that
    actually won, returning only the extraction. Verification then had to be
    handed the ORIGINAL image and the standard-pass tokens, so a document that
    only succeeded after rotation was verified against evidence nobody had
    read. Keeping the winning pair lets extraction and verification share one
    OCR pass without that mismatch.
    """

    tokens: list[OCRToken]
    image: Any
    result: DocumentExtractionResult
    ocr_ms: float
    engine_name: str = ""
    passes: int = 0
    labels: list[str] = field(default_factory=list)
    #: What the image quality analysis measured on the ORIGINAL image.
    #:
    #: Carried on the recognition because verification needs it and
    #: re-measuring downstream would analyse whichever variant happened to
    #: win -- a deskewed, contrast-boosted copy is not the thing the
    #: customer uploaded, and reporting its quality would describe our own
    #: preprocessing back to them.
    quality: Any = None
    #: The second-engine vote (voting.py): ran, filled fields, disagreements.
    voting: Any = None
    #: The page as uploaded, turned upright (2026-12-16): what a PHOTO check looks at. `image` is the pass that won --
    #: a contrast-boosted / binarised copy can hide the holder's photograph (a real licence was "photo missing").
    source: Any = None


def _fill_missing_from_passes(best: "Recognition", attempts: list["Recognition"]) -> None:
    """
    A field the winning pass did NOT read, taken from another pass over the SAME
    image that read it and validated it -- never replacing a value the winner has.

    dl4: the full frame read the holder's name, the card crop read the guardian
    and the validity; whichever won, the other's fields were thrown away.
    """
    result = best.result
    spec = _spec_for(result)
    filled: list[str] = []
    from_filler: list[str] = []
    for name in spec:
        own = result.fields.get(name)
        if own is not None and own.status is FieldStatus.EXTRACTED:
            continue
        for other in attempts:
            if other is best or other.result.document_type is not result.document_type:
                continue
            field = other.result.fields.get(name)
            if (field is not None and field.status is FieldStatus.EXTRACTED
                    and field.validation is ValidationStatus.VALID):
                result.fields[name] = field
                filled.append(name)
                if "ocr_pass=local_contrast" in (other.result.warnings or []):
                    from_filler.append(name)
                break
    if not filled:
        return
    result.warnings.append("fields_from_other_pass=" + ",".join(filled))
    if from_filler:
        # the enhanced (local-contrast) read misread a date once (1990 -> 1980): what it alone supplied is reviewed
        result.warnings.append("fields_from_enhanced_pass=" + ",".join(from_filler))
    missing = [n for n, (_v, required) in spec.items()
               if required and (result.fields.get(n) is None
                                or result.fields[n].status is not FieldStatus.EXTRACTED)]
    if result.status is DocumentStatus.PARTIAL and not missing:
        result.status = DocumentStatus.SUCCESS


def mrz_band_enabled() -> bool:
    return (os.getenv("DOCUMENT_OCR_MRZ_BAND") or "true").strip().lower() not in {"false", "0", "no", "off"}


def _mrz_like(text: str) -> bool:
    """An MRZ line as OCR reads it: long, and dense with the '<' filler."""
    t = (text or "").replace(" ", "")
    return len(t) >= 28 and t.count("<") >= 3


#: the MRZ band is enlarged to about this width before it is read again (a 44-character OCR-B line wants ~30 px/char)
MRZ_BAND_WIDTH = 1400


def _mrz_band(recognition: "Recognition"):
    """(band image, its box in the pass's image, scale) around the MRZ lines the pass found, or None."""
    lines = [t for t in recognition.tokens if _mrz_like(t.text)]
    image = recognition.image
    if not lines or image is None:
        return None
    x0, y0 = min(t.x0 for t in lines), min(t.y0 for t in lines)
    x1, y1 = max(t.x1 for t in lines), max(t.y1 for t in lines)
    # A LINE'S THICKNESS, not its height (2026-12-03 timing): on a passport photographed SIDEWAYS the MRZ lines stand
    # upright, so their "height" is the whole line (~600 px) -- used as the margin it cut the entire page, which was
    # then enlarged 3x by its narrow width and re-read for ~1.5-2 s. The margins follow the thickness across and along
    # the lines, and the band is enlarged by its LONG side. A horizontal MRZ is cut and scaled exactly as before.
    upright_lines = (y1 - y0) > (x1 - x0)
    thick = max(min(t.x1 - t.x0, t.y1 - t.y0) for t in lines)
    across, along = thick * 1.5, thick
    mx, my = (across, along) if upright_lines else (along, across)
    box = (max(0, int(x0 - mx)), max(0, int(y0 - my)),
           min(image.width, int(x1 + mx)), min(image.height, int(y1 + my)))
    if max(box[2] - box[0], box[3] - box[1]) < 32 or min(box[2] - box[0], box[3] - box[1]) < 16:
        return None
    crop = image.crop(box)
    scale = max(1.0, MRZ_BAND_WIDTH / max(crop.width, crop.height))
    if scale > 1.0:
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)))
    return crop, box, scale


def card_crop_enabled() -> bool:
    return (os.getenv("DOCUMENT_OCR_CARD_CROP") or "true").strip().lower() not in {"false", "0", "no", "off"}


def _crop_for_optional() -> bool:
    """Whether the card-crop pass also runs for a card whose REQUIRED fields are complete but an optional one is
    missing. Default from the A/B on the synthetic dev set (2026-11-04); env DOCUMENT_OCR_CROP_FOR_OPTIONAL."""
    return (os.getenv("DOCUMENT_OCR_CROP_FOR_OPTIONAL") or "false").strip().lower() in {"true", "1", "yes", "on"}


#: The crop pass runs only when the text spans less than this share of the frame.
CARD_CROP_MAX_AREA = 0.6


def _card_crop(recognition: "Recognition", source=None, box=None):
    """The read text's bounding box plus a margin, cut from the pass's own image; None if it fills the frame.

    `source` (2026-11-27, real PAN photos): the full-resolution upload the pass's image was downscaled from. The
    same box is then cut from IT -- a card filling a quarter of a tall 1280 x 2841 phone photo was otherwise re-read
    at the 461 px width the whole photo had been shrunk to, and its small print stayed unreadable."""
    crop = box if box is not None else _card_crop_box(recognition)   # `box`: another chooser's box (_small_card_box)
    if crop is None:
        return None
    image = recognition.image
    if source is not None and source is not image and source.width > image.width:
        if abs(source.width / image.width - source.height / image.height) < 0.02 * source.width / image.width:
            s = source.width / image.width
            return source.crop(tuple(int(v * s) for v in crop))
    return image.crop(crop)


_SMALL_CARD_CFG: dict = {}


def _small_card_config() -> dict:
    """app/config/ocr_small_card.yaml, read once per change; {} (feature off) when absent or disabled."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "config" / "ocr_small_card.yaml"
    try:
        mtime = path.stat().st_mtime
        if _SMALL_CARD_CFG.get("mtime") != mtime:
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            _SMALL_CARD_CFG.clear()
            _SMALL_CARD_CFG.update(mtime=mtime, data=data if data.get("enabled") is True else {})
        return _SMALL_CARD_CFG["data"]
    except Exception:  # noqa: BLE001 - a missing / broken file means "off", never a failed request
        return {}


def _small_card_box(recognition: "Recognition"):
    """
    A SMALL CARD IN A BIG PHOTO (2026-11-27, real licences): the box around the tokens the pass's fields were read
    from (their evidence), plus the configured margin, in the pass's image coordinates -- or None when that block
    covers `max_area_share` or more of the frame. Keyboard
    keys, a second card or a gallery caption elsewhere in the photo are not evidence, so they do not widen it.
    """
    cfg = _small_card_config()
    image = recognition.image
    if not cfg or image is None or recognition.result.document_type is DocumentType.UNKNOWN:
        return None
    evidence = {str(f.evidence) for f in recognition.result.fields.values() if f.evidence}
    used = [t for t in recognition.tokens if t.text in evidence and (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
    if len(used) < 3:
        return None
    x0, y0 = min(t.x0 for t in used), min(t.y0 for t in used)
    x1, y1 = max(t.x1 for t in used), max(t.y1 for t in used)
    w, h = x1 - x0, y1 - y0
    if w * h >= float(cfg.get("max_area_share", 0)) * image.width * image.height:
        return None
    m = float(cfg.get("margin", 0) or 0)
    mx, my = w * m + 6, h * m + 6
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(image.width, int(x1 + mx)), min(image.height, int(y1 + my)))


def _confidently_complete(result) -> bool:
    """Every REQUIRED field present, valid (not merely unchecked) and read at `skip_when_confident` or above
    (app/config/ocr_small_card.yaml; 0 / absent = never skip). The small-card re-read can then only re-confirm what is
    already there, so its full OCR pass is skipped (2026-12-03 timing: it doubled the OCR time of a clean small card)."""
    floor = float(_small_card_config().get("skip_when_confident", 0) or 0)
    if not floor or not _is_complete(result):
        return False
    required = [name for name, (_v, req) in _spec_for(result).items() if req]
    if not required:
        return False
    for name in required:
        field = result.fields.get(name)
        if field is None or field.validation is not ValidationStatus.VALID:
            return False
        confidence = field.ocr_confidence if field.ocr_confidence is not None else field.confidence
        if float(confidence or 0) < floor:
            return False
    return True


def _small_card_crop(recognition: "Recognition", source=None):
    """_small_card_box cut from the full-resolution upload (as _card_crop does), scaled to the OCR size; None when
    the upload holds no more real pixels of that block than the pass already read (`min_gain`)."""
    box = _small_card_box(recognition)
    image = recognition.image
    if box is None or source is None or image is None:
        return None
    scale = source.width / image.width
    # the same picture at a larger size only: a turned or cropped pass maps onto no box of the upload
    if abs(scale - source.height / image.height) >= 0.02 * scale:
        return None
    if scale < float(_small_card_config().get("min_gain", 0) or 0):
        return None
    return preprocess.fit(_card_crop(recognition, source, box=box), preprocess.max_side())


def _card_crop_box(recognition: "Recognition"):
    """The box _card_crop cuts, in the pass's image coordinates, or None."""
    tokens = [t for t in recognition.tokens if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
    image = recognition.image
    if len(tokens) < 3 or image is None:
        return None
    # a phone gallery's date-time / location caption at the bottom of the frame is not part of the card
    from app.agents.document_agent.fields.common import is_gallery_timestamp

    stamps = [t for t in tokens if is_gallery_timestamp(t.text) and t.cy >= 0.75 * image.height]
    if stamps:
        cut = min(s.y0 for s in stamps) - 0.5 * min(s.height for s in stamps)
        kept = [t for t in tokens if t.cy < cut]
        if len(kept) >= 3:
            tokens = kept
    x0, y0 = min(t.x0 for t in tokens), min(t.y0 for t in tokens)
    x1, y1 = max(t.x1 for t in tokens), max(t.y1 for t in tokens)
    if (x1 - x0) * (y1 - y0) >= CARD_CROP_MAX_AREA * image.width * image.height:
        return None
    mx, my = (x1 - x0) * 0.08 + 6, (y1 - y0) * 0.08 + 6
    box = (max(0, int(x0 - mx)), max(0, int(y0 - my)),
           min(image.width, int(x1 + mx)), min(image.height, int(y1 + my)))
    if box[2] - box[0] < 32 or box[3] - box[1] < 32:
        return None
    return box


_ROTATION_POOL = None
_ROTATION_LOCK = threading.Lock()


def _parallel_rotations() -> bool:
    # OFF by default: MEASURED 2026-10-14 on 12 real passports, three engines reading at once took 20-32 s per
    # passport against 8-10 s in series on this host (same chosen pass every time). Kept for other hardware.
    return (os.getenv("DOCUMENT_OCR_PARALLEL_ROTATIONS", "false") or "false").strip().lower() == "true"


def _read_rotations(variants: list, engine=None) -> list:
    """(tokens, ocr_ms) -- or the exception -- per variant, in order. Concurrent on a 3-thread pool whose threads
    each own an OCR engine (thread name prefix "ocr" -> ocr.get_engine gives a per-thread engine; no session shared).
    None for each when parallel reads are off: the caller then reads them one by one as before."""
    from app.agents.document_agent import ocr as _ocr

    # only for the real RapidOCR engine: any other engine (Tesseract, a test double) is read in order as before
    if not _parallel_rotations() or len(variants) < 2 or type(engine) is not _ocr.RapidOCREngine:
        return [None] * len(variants)
    global _ROTATION_POOL
    from concurrent.futures import ThreadPoolExecutor

    with _ROTATION_LOCK:
        if _ROTATION_POOL is None:
            _ROTATION_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix=f"{_ocr._OCR_THREAD_PREFIX}-rotate")

    def read(variant):
        try:
            return _ocr.get_engine().read_array(preprocess.to_array(variant))
        except Exception as exc:  # noqa: BLE001 - reported by attempt() as that pass's failure
            return exc

    return list(_ROTATION_POOL.map(read, [v for _, v in variants]))


# The first look at a card. With DOCUMENT_OCR_ANGLE_CLS=retry (the default) it skips RapidOCR's per-line angle
# classifier; every later pass keeps it -- the card crop included: it runs only for a card the first pass left
# short, and on one real licence (dl4) it is the classifier on that crop that reads the holder's name.
_FIRST_PASSES = frozenset({"standard", "date_reread"})   # date_reread: the standard read, sharper (2026-12-15)


def _read(engine, array, *, first: bool):
    """engine.read_array, telling RapidOCR to skip the angle classifier on a first pass in "retry" mode. Engines
    without the option (Tesseract ignores it; a test double may not take it) are called as before."""
    from app.agents.document_agent import ocr as _ocr

    if first and _ocr.angle_cls_mode() == "retry" and isinstance(engine, _ocr.RapidOCREngine):
        return engine.read_array(array, upright=True)
    return engine.read_array(array)


def _ocr_cls_retry(engine) -> bool:
    """Whether the first pass on this engine skipped the angle classifier (so a re-read with it can differ)."""
    from app.agents.document_agent import ocr as _ocr

    return _ocr.angle_cls_mode() == "retry" and isinstance(engine, _ocr.RapidOCREngine)


def retry_mode() -> str:
    """DOCUMENT_OCR_RETRY_MODE: "targeted" (default) or "legacy" (the earlier multi-pass escalation chain)."""
    mode = (os.getenv("DOCUMENT_OCR_RETRY_MODE") or "targeted").strip().lower()
    return mode if mode in ("targeted", "legacy") else "targeted"


def max_retries() -> int:
    """DOCUMENT_OCR_MAX_RETRIES: recovery passes after the first one in targeted mode (default 1, 0 = none)."""
    try:
        return max(0, int((os.getenv("DOCUMENT_OCR_MAX_RETRIES") or "1").strip()))
    except ValueError:
        return 1


def _spacing_suppressed():
    """Name-spacing recovery off for the block (the winner is re-spaced once, at the end)."""
    from app.agents.document_agent import name_spacing as _spacing

    return _spacing.suppressed()


def _respace_targets(result) -> dict:
    """The non-name text fields whose value holds a merged run (name_spacing.needs_respacing)."""
    from app.agents.document_agent import name_spacing as _spacing

    fields = getattr(result, "fields", None) or {}
    return {name: f for name, f in fields.items()
            if name not in NAME_FIELDS and isinstance(getattr(f, "value", None), str)
            and _spacing.needs_respacing(f.value)}


def _plan_text_respacing(result, tokens, image, source=None) -> list[tuple[str, str]]:
    """(merged token text, the same characters with word gaps) for every merged token inside a text field's value --
    the Tesseract reads only; nothing is changed. Split from applying (2026-12-14) so the reads run WHILE the names
    are re-extracted: the address re-spacing waited for the name pass to finish (~0.3-0.9 s per licence)."""
    from app.agents.document_agent import name_spacing as _spacing

    targets = _respace_targets(result)
    if not targets or image is None:
        return []
    import difflib

    compact = [_spacing._alnum(str(f.value)) for f in targets.values()]

    def in_a_field(token) -> bool:
        """The token shares a merged run with some field's value (letters / digits) -- else re-reading it is waste."""
        tok = _spacing._alnum(token.text)
        return any(tok in v or difflib.SequenceMatcher(None, tok, v, autojunk=False)
                   .find_longest_match(0, len(tok), 0, len(v)).size >= _spacing.MERGED_RUN for v in compact)

    picked = [t for t in tokens if _spacing.needs_respacing(t.text) and in_a_field(t)]
    if not picked:
        return []
    from concurrent.futures import ThreadPoolExecutor

    # the pass's own image first; a token it cannot re-space is re-read from the FULL-RESOLUTION upload when the pass
    # read a plain downscale of it (a phone photo shrunk to ~1000 px leaves card print a few px high) -- as for names
    scale = None
    if source is not None and source is not image and source.width > image.width * 1.2:
        s = source.width / image.width
        if abs(s - source.height / image.height) < 0.02 * s:
            scale = s

    def respace(token):
        out = _spacing.respace_token(image, token)
        if out is None and scale:
            big = token.model_copy(update={"x0": token.x0 * scale, "y0": token.y0 * scale,
                                           "x1": token.x1 * scale, "y1": token.y1 * scale})
            out = _spacing.respace_token(source, big)
        return out

    with ThreadPoolExecutor(max_workers=min(4, len(picked))) as pool:
        spaced = list(pool.map(respace, picked))
    return [(str(t.text), better) for t, better in zip(picked, spaced) if better]


def _apply_text_respacing(result, plan: list[tuple[str, str]]) -> None:
    from app.agents.document_agent import name_spacing as _spacing

    targets = _respace_targets(result)
    for token_text, better in plan:
        for field in targets.values():
            new = _spacing.apply_gaps(str(field.value), token_text, better)
            if new:
                field.value = new


def _respace_text_fields(best: "Recognition", source=None) -> None:
    """EVERY OTHER TEXT FIELD, RE-SPACED (2026-12-04, owner: "generic fix chahiye" -- an address read as
    "2NDFLOORSOMSHIVAMBUILDING..."). Names keep their own recovery above; identifiers and the MRZ are never touched
    (name_spacing.needs_respacing: a 12+ letter run, no '<'). Each merged token inside a field's value is re-read once
    (concurrently) and swapped for the same characters with word gaps (name_spacing.respace_token's guard)."""
    _apply_text_respacing(best.result, _plan_text_respacing(best.result, best.tokens, best.image, source))


def _respace_winner(best: "Recognition", *, engine_name: str, force_type: DocumentType | None,
                    source=None) -> None:
    """The winning pass re-extracted WITH the Tesseract name-spacing recovery -- once per document."""
    from app.agents.document_agent import name_spacing as _spacing

    if best.image is None or not _spacing.enabled():
        return
    # the text-field reads (address ...) run WHILE the names are re-extracted: neither needs the other's result
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as side:
        planned = side.submit(_plan_text_respacing, best.result, best.tokens, best.image, source)
        spaced = extract_from_tokens(best.tokens, ocr_ms=best.ocr_ms, ocr_engine=engine_name, image=best.image,
                                     force_type=force_type)
        try:
            plan = planned.result()
        except Exception:  # noqa: BLE001 - spacing is an enhancement; the values stand
            plan = []
    spaced.warnings = list(best.result.warnings)
    best.result = spaced
    _apply_text_respacing(spaced, plan)

    # STILL MERGED -> THE SAME NAME CROPS AT FULL RESOLUTION (2026-11-27, real PAN photos). When the winning pass
    # read a plain downscale of the upload, a name Tesseract could not re-space at that size is re-read from the
    # upload itself (a tall phone photo shrunk to 461 px wide left name lines ~10 px high). Only the names the
    # first attempt left merged are replaced, and only by the same letters with more word breaks: the full-size
    # read split some single printed words that the small one had right, so it never overrides a success.
    merged = [n for n in NAME_FIELDS if _has_merged_word(spaced.value(n))]
    plain = any(w in ("ocr_pass=standard", "ocr_pass=standard_cls", "ocr_pass=mrz_band") for w in spaced.warnings)
    image = best.image
    if not (merged and plain and source is not None and source is not image and source.width > image.width * 1.2):
        return
    s = source.width / image.width
    if abs(s - source.height / image.height) >= 0.02 * s:
        return
    tokens = [t.model_copy(update={"x0": t.x0 * s, "y0": t.y0 * s, "x1": t.x1 * s, "y1": t.y1 * s})
              for t in best.tokens]
    full = extract_from_tokens(tokens, ocr_ms=best.ocr_ms, ocr_engine=engine_name, image=source,
                               force_type=force_type)
    for name in merged:
        before, after = spaced.value(name), full.value(name)
        if (after and before and name_key(after) == name_key(before)
                and len(str(after).split()) > len(str(before).split())):
            spaced.fields[name] = full.fields[name]


def _has_merged_word(value) -> bool:
    return bool(value) and any(len(w) >= SUSPICIOUS_WORD_LEN for w in str(value).split())


def _looks_rotated(tokens: list[OCRToken]) -> bool:
    """Evidence that the card is turned a quarter: most text boxes are taller than they are wide."""
    words = [t for t in tokens if (t.text or "").strip() and (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
    # two lines suffice: without the angle classifier a sideways card often yields only its longest lines
    if len(words) < 2:
        return False
    tall = sum(1 for t in words if (t.y1 - t.y0) > 1.5 * (t.x1 - t.x0))
    return tall * 2 >= len(words)


def _quarter_turn(tokens: list[OCRToken]) -> int:
    """
    Which way a sideways card must turn (clockwise degrees: 90 or 270), from the first pass's own tall boxes.

    RapidOCR turns every tall text crop a quarter counter-clockwise before reading it. If that already made the
    text readable (the tall lines read with high confidence), the page is turned the same way: 270 clockwise.
    If the tall lines read as low-confidence garbage, it is the other way: 90. MEASURED 2026-11-27 on synthetic
    PAN / passport / licence cards turned both ways: tall-line confidence 0.54-0.77 one way, 0.96-0.99 the other.
    Tesseract OSD was tried first and disagreed with itself on the same turn (90 on a PAN, 270 on a passport).
    """
    tall = [t for t in tokens if (t.y1 - t.y0) > 1.5 * (t.x1 - t.x0)]
    if not tall:
        return 90
    mean = sum(float(t.confidence) for t in tall) / len(tall)
    return 270 if mean >= 0.9 else 90


def _osd_rotation(image) -> int | None:
    """Tesseract orientation detection: the clockwise turn that makes the page upright, when it is sure."""
    try:
        import pytesseract

        from app.agents.document_agent.name_spacing import tesseract_ready

        if not tesseract_ready():
            return None
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT, config="--psm 0")
        angle = int(osd.get("rotate") or 0) % 360
        if angle and float(osd.get("orientation_conf") or 0) >= 1.5:
            return angle
    except Exception as exc:  # noqa: BLE001 - too little text, or no Tesseract: no evidence
        logger.debug("OSD unavailable: %s", type(exc).__name__)
    return None


def _choose_retry(current: "Recognition | None", standard_image, report, *, rotate: bool,
                  tried: set[str], source=None) -> tuple[str, Callable[[], Any]] | None:
    """
    The ONE recovery pass worth paying for, from the first pass's own evidence (targeted mode), or None.

    In order: the MRZ band of a passport whose MRZ did not verify; an orientation fix for a card that read as
    sideways (text boxes taller than wide; the direction from _quarter_turn); a geometry fix the quality report asked
    for (perspective / deskew); the card cut out of a frame it fills little of; a legibility fix the report asked
    for (contrast / brightness / sharpening / denoise / upscale); the same image with the angle classifier; and,
    for a page nothing was identified on, the legacy enhanced image. Every image is built from the DOWNSCALED
    image the first pass read, never the full-resolution upload.
    """
    known = current is not None and current.result.document_type is not DocumentType.UNKNOWN
    unreadable = not known or _quality(current.result)[0] == 0

    if (known and current.result.document_type is DocumentType.PASSPORT and mrz_band_enabled()
            and "mrz_band" not in tried and _mrz_band(current) is not None):
        return "mrz_band", lambda: None

    # A SIDEWAYS CARD is fixed first even when its fields read: RapidOCR reads tall text boxes turned, so the
    # number and dates come out right, but every label sits beside the wrong value (holder and father swapped
    # on a synthetic rotated PAN). The box shapes are the evidence; OSD only chooses the direction.
    if rotate and current is not None and _looks_rotated(current.tokens):
        # the direction from the first pass itself (_quarter_turn); the other direction only if a further
        # retry is allowed
        first = _quarter_turn(current.tokens)
        for angle in (first, 270 if first == 90 else 90):
            label = f"rotate_{angle}"
            if label not in tried and angle in (90, 180, 270):
                # OSD gives the clockwise correction; PIL rotates counter-clockwise
                return label, lambda a=angle: preprocess.standard(standard_image.rotate(-a, expand=True))

    planned = preprocess_plan.plan(report) if report is not None else []
    geometry = [v for v in planned if v.label in ("flatten", "deskew")]
    legibility = [v for v in planned if v.label not in ("flatten", "deskew")]

    def first_changed(variants):
        for variant in variants:
            if variant.label in tried:
                continue
            built = variant.build(standard_image)
            if built is standard_image:            # nothing to change: skip without spending the retry
                tried.add(variant.label)
                continue
            return variant.label, lambda b=built: b
        return None

    # A TALL PHONE PHOTO SHRUNK TOO FAR (2026-11-27, real e-PAN photographed on a phone screen): the first pass read
    # the upload at under half its size, the card's table rows were never even detected, so a crop of the text it
    # did find cannot contain them. One read of the upload at up to FULLRES_SIDE px recovers them.
    if (known and source is not None and "fullres" not in tried
            and max(source.size) >= FULLRES_MIN_FACTOR * max(standard_image.size)):
        return "fullres", lambda: preprocess.fit(source, FULLRES_SIDE)

    choice = first_changed(geometry)
    if choice is not None:
        return choice

    # FAINT CAPTIONS (2026-12-02, real voter-card screenshots): the card is KNOWN but a REQUIRED field is missing --
    # its caption may be too faint to detect ("ELECTOR'S NAME" in light grey). Twice the size + local contrast
    # (CLAHE), INSIDE the retry budget. A FILLER, never the winner (recognise): it only supplies the fields the winning
    # pass lacks -- on the first real card it re-read the date of birth 1990 as 1980 while the standard pass had it
    # right. On a SMALL upload (a screenshot: the card already fills the frame) it comes before the card crop; on a
    # large photo after the crop and the quality report's own fixes.
    faint = None
    if (known and current is not None and "local_contrast" not in tried and local_contrast_enabled()
            and current.result.status is DocumentStatus.PARTIAL):
        faint = ("local_contrast", lambda: preprocess.local_contrast(standard_image))
        small_upload = max((source or standard_image).size) <= local_contrast_small_side()
        if small_upload:
            return faint

    if known and card_crop_enabled() and "card_crop" not in tried:
        cropped = _card_crop(current, source)
        if cropped is not None:
            return "card_crop", lambda c=cropped: preprocess.ocr_ready(c)

    choice = first_changed(legibility)
    if choice is not None:
        return choice

    if faint is not None:
        return faint

    if current is not None and "standard_cls" not in tried:
        return "standard_cls", lambda: standard_image

    if unreadable and "enhanced" not in tried:
        return "enhanced", lambda: preprocess.enhance(standard_image)
    return None


def local_contrast_small_side() -> int:
    """DOCUMENT_OCR_LOCAL_CONTRAST_SMALL_SIDE (default 1000 px): an upload whose long side is at most this is a small
    upload (a screenshot), where the faint-caption pass is tried before the card crop."""
    try:
        return int((os.getenv("DOCUMENT_OCR_LOCAL_CONTRAST_SMALL_SIDE") or "1000").strip())
    except ValueError:
        return 1000


def local_contrast_enabled() -> bool:
    """DOCUMENT_OCR_LOCAL_CONTRAST (default on): the faint-caption recovery pass (preprocess.local_contrast)."""
    return (os.getenv("DOCUMENT_OCR_LOCAL_CONTRAST", "true") or "true").strip().lower() not in {"false", "0", "no", "off"}


#: a date whose year shows only two digits at the end of the token ("02/11/19"): the year was cut off by the read
_CUT_YEAR = re.compile(r"\b\d{1,2}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2}$")


def _date_reread_side() -> int:
    try:
        return int(os.getenv("DOCUMENT_DATE_REREAD_SIDE", "1280"))
    except ValueError:
        return 1280


def recognise(
    engine,
    image,
    *,
    force_type: DocumentType | None = None,
    accept: Callable[[Recognition], bool] | None = None,
    escalate: bool = True,
    rotate: bool = True,
    final: Callable[[Recognition], bool] | None = None,
) -> Recognition | None:
    """
    OCR an image, escalating only while the caller is not satisfied.

    `accept` decides whether a pass is good enough to stop on. It receives the
    Recognition for that pass, so a caller can stop as soon as the document is
    classified (verification only needs the class and the identifier) rather
    than paying for field-completeness it will never look at. The default
    stops when every REQUIRED field is present and valid.

    `rotate` controls the orientation retries specifically. They exist for
    photographs of cards; a page rasterised from a PDF is upright by
    construction, and trying three more full-page passes on one is three more
    multi-second OCR runs that cannot change the answer.

    Returns None when no pass produced any text at all.
    """

    attempts: list[Recognition] = []

    cumulative_ocr_ms = 0.0

    telemetry: dict = {
        "source_width": image.width,
        "source_height": image.height,
        "processed_width": 0,
        "processed_height": 0,
        "ocr_thread": "",
        "ocr_passes": 0,
    }

    def satisfied(candidate: Recognition) -> bool:
        if accept is not None:
            return bool(accept(candidate))

        return _is_complete(candidate.result)

    def attempt(label: str, variant, read: tuple | None = None) -> Recognition | None:
        """One pass. `read` = (tokens, ocr_ms) already OCR'd elsewhere (the parallel rotations), else OCR it here."""
        nonlocal cumulative_ocr_ms

        try:
            telemetry["processed_width"] = variant.width
            telemetry["processed_height"] = variant.height
            telemetry["ocr_thread"] = threading.current_thread().name
            telemetry["ocr_passes"] += 1

            if isinstance(read, Exception):
                raise read
            tokens, ocr_ms = read if read is not None else _read(engine, preprocess.to_array(variant),
                                                                  first=label in _FIRST_PASSES)

        except Exception as exc:
            logger.warning("OCR pass '%s' failed: %s", label, exc)
            return None

        cumulative_ocr_ms += ocr_ms

        if not tokens:
            return None

        # NAME SPACING ONCE, AT THE END (2026-11-27 audit): every pass used to run its own Tesseract crop reads
        # for merged names, including passes that then lost. Passes extract without it; the winning pass is
        # re-extracted with it below (_respace_winner).
        with _spacing_suppressed():
            outcome = extract_from_tokens(
                tokens,
                ocr_ms=cumulative_ocr_ms,
                ocr_engine=engine.name,
                image=variant,
                force_type=force_type,
            )

        outcome.warnings.append(f"ocr_pass={label}")

        candidate = Recognition(
            tokens=tokens,
            image=variant,
            result=outcome,
            ocr_ms=cumulative_ocr_ms,
            engine_name=engine.name,
        )

        attempts.append(candidate)

        return candidate

    # UPRIGHT FIRST (2026-11-30, owner): a card photographed upside down or sideways is turned upright BEFORE the
    # first pass, from RapidOCR's own text detector + 0/180 line classifier (orient.py), so every pass below reads
    # it as if it had been uploaded straight. Only for card photos (`rotate`): a PDF page is upright by
    # construction. No clear evidence -> the image is left exactly as it came.
    orientation = None
    from app.agents.document_agent import orient

    lazy_orient = rotate and orient.lazy()
    if rotate and not lazy_orient:
        image, orientation = orient.upright(image, engine)

    # WHAT IS WRONG WITH THE IMAGE, measured once, before any OCR.
    #
    # Used for two things and nothing else: choosing which recovery
    # transforms are worth trying, and explaining a document that does not
    # pass. It cannot fail a document -- see quality.py. Measuring costs a
    # few milliseconds of OpenCV on an image already in memory, against an
    # OCR pass that costs one to two seconds, so it pays for itself the
    # first time it lets one be skipped.
    # MEASURED WHILE THE FIRST PASS READS (2026-12-21, PAN latency): the report is first needed after that pass
    # (recovery choice, explanations), and ~80 ms of OpenCV ran before every read. Same image, same report.
    from concurrent.futures import ThreadPoolExecutor as _Pool

    _quality_pool = _Pool(max_workers=1)
    _quality_future = _quality_pool.submit(quality.analyse, image)
    _quality_pool.shutdown(wait=False)

    standard_image = preprocess.ocr_ready(image)
    settled = False                       # `final` said no further pass can change the answer
    # Every pass reads WITHOUT name-spacing recovery; the winner alone is re-spaced at the end. If `final` says
    # the page is settled (another card than the one asked for, or an external-only document) its names are
    # never used and the re-spacing is skipped too.
    current = attempt("standard", standard_image)
    report = _quality_future.result()
    if not report.analysed:
        logger.debug("Image quality analysis unavailable; using legacy passes")
    # ORIENTATION FROM THE FIRST PASS (2026-12-21, PAN latency): the up-front check above ran its own detection on
    # every card; now the first pass's boxes settle a clearly upright card (~8 ms) and only anything else pays for
    # orient.upright -- the same decision as before; a turned card is read again turned, the first read dropped.
    if lazy_orient and not orient.clearly_upright(standard_image, current.tokens if current is not None else [],
                                                  engine):
        turned_image, orientation = orient.upright(image, engine)
        if orientation.turned:
            image = turned_image
            report = quality.analyse(image)
            standard_image = preprocess.ocr_ready(image)
            attempts.clear()
            current = attempt("standard", standard_image)
    if final is not None and current is not None and final(current):
        escalate = rotate = False
        settled = True
    # DOCUMENT_OCR_RETRY_MODE: "targeted" (default since 2026-11-27) = at most DOCUMENT_OCR_MAX_RETRIES (1) recovery
    # pass, chosen from what is wrong; "legacy" = the earlier escalation chain below, unchanged.
    legacy_mode = retry_mode() == "legacy"

    # THE MRZ BAND, RE-READ ALONE (2026-11-05). A passport whose first pass found the MRZ but could not verify it
    # (a digit dropped -- the birth date failed its check) paid three more FULL-PAGE passes (angle classifier, card
    # crop, a 2000-2400 px enhanced page): ~4-6 s on 9 / 12 hard synthetic passports. The two MRZ lines are already
    # located; cut just that band, enlarge it and read it again (one small image), swap those lines in. Kept only
    # when it resolves more (_quality); otherwise the usual escalation follows unchanged.
    def band_pass(base: Recognition) -> Recognition | None:
        """The MRZ band of `base` re-read alone and swapped in (see below); None when there is no band."""
        nonlocal cumulative_ocr_ms
        band = _mrz_band(base)
        if band is None:
            return None
        band_image, box, scale = band
        try:
            band_tokens, band_ms = _read(engine, preprocess.to_array(band_image), first=False)
        except Exception as exc:  # noqa: BLE001 - the band is an extra chance, never a failure
            logger.warning("MRZ band pass failed: %s", exc)
            band_tokens, band_ms = [], 0.0
        cumulative_ocr_ms += band_ms
        telemetry["ocr_passes"] += 1
        if not band_tokens:
            return None
        placed = [t.model_copy(update={"x0": box[0] + t.x0 / scale, "x1": box[0] + t.x1 / scale,
                                       "y0": box[1] + t.y0 / scale, "y1": box[1] + t.y1 / scale})
                  for t in band_tokens]
        merged = [t for t in base.tokens if not _mrz_like(t.text)] + placed
        with _spacing_suppressed():
            outcome = extract_from_tokens(merged, ocr_ms=cumulative_ocr_ms, ocr_engine=engine.name,
                                          image=base.image, force_type=force_type)
        outcome.warnings.append("ocr_pass=mrz_band")
        candidate = Recognition(tokens=merged, image=base.image, result=outcome,
                                ocr_ms=cumulative_ocr_ms, engine_name=engine.name)
        attempts.append(candidate)
        return candidate

    if (legacy_mode and current is not None and escalate and not settled and mrz_band_enabled()
            and current.result.document_type is DocumentType.PASSPORT and not _is_complete(current.result)):
        candidate = band_pass(current)
        if candidate is not None and _quality(candidate.result) > _quality(current.result):
            current = candidate

    # THE SAME IMAGE WITH THE ANGLE CLASSIFIER, the first retry in "retry" mode: the first pass skipped it to save
    # time, and on a card it left short the classifier is the cheapest thing that can change the read (dl4: holder
    # name MISSING without it, OK with it -- one more pass of ~0.8 s instead of three escalations, ~5 s). Only for
    # an identified card missing a required field; a card the first pass completed never pays for it.
    if (legacy_mode and current is not None and escalate and _ocr_cls_retry(engine)
            and current.result.document_type is not DocumentType.UNKNOWN and not _is_complete(current.result)):
        reread = attempt("standard_cls", standard_image)
        if reread is not None and _quality(reread.result) > _quality(current.result):
            current = reread

    # A DATE WITH ITS YEAR CUT OFF (2026-12-15, real e-PAN photos of a phone screen): read at DOCUMENT_OCR_MAX_SIDE
    # (1024) the date of birth came out "02/11/19" -- a two-digit year is never taken as a birth date, so the card
    # went to review for a date printed in full. The same photo read sharper (up to DOCUMENT_DATE_REREAD_SIDE, 1280)
    # gives "02/11/1989". One extra pass, only for an identified card missing its date of birth while a date with a
    # cut-off year is on it; the pass with more fields wins on _quality, so it can only add the date.
    if (current is not None and not settled and current.result.document_type is not DocumentType.UNKNOWN
            and "date_of_birth" in _spec_for(current.result)
            and getattr(current.result.fields.get("date_of_birth"), "value", None) in (None, "")
            and max(image.size) > max(standard_image.size)):
        # (no date at all read at 1024 on another e-PAN photo: "01/01/1998" came out only at full size -- so any
        # missing date of birth qualifies, not only a cut-off year; _CUT_YEAR stays for the log)
        sharper = preprocess.fit(image, min(max(image.size), _date_reread_side()))
        reread = attempt("date_reread", sharper)
        if reread is not None and _quality(reread.result) > _quality(current.result):
            current = reread

    # THE CARD, NOT THE DESK. A card photographed small on a table or a phone
    # screen leaves most of the frame to background, and the detector misses
    # whole lines of it: measured on two real licences (dl1, dl4) the holder's
    # name, the guardian and the validity were absent from the full frame and
    # read correctly from the card cropped out of it, at every scale and
    # rotation tried. One extra pass, only for an IDENTIFIED document still
    # missing a required field whose text fills little of the frame; the best
    # pass wins on _quality below, so it can only add fields.
    # 2026-11-04: the test was "any field missing" -- a Voter ID front never prints an address, so EVERY complete
    # card paid this pass for nothing. Now: a REQUIRED field missing (what the comment above always said), or an
    # optional one only when DOCUMENT_OCR_CROP_FOR_OPTIONAL is on.
    if (legacy_mode and current is not None and not settled and card_crop_enabled()
            and current.result.document_type is not DocumentType.UNKNOWN
            and (not _is_complete(current.result)
                 or (_crop_for_optional()
                     and _quality(current.result)[1] < len(_spec_for(current.result))))):
        cropped = _card_crop(current)
        if cropped is not None:
            attempt("card_crop", preprocess.ocr_ready(cropped))

    if legacy_mode and escalate:
        # TARGETED RECOVERY, only when the standard pass fell short, and
        # only for defects that were actually measured.
        #
        # This used to be one unconditional `enhance` -- upscale, grayscale
        # and global autocontrast together, whatever had gone wrong. A
        # clean colour card lost the colour channel the detector uses; a
        # merely-small image got a contrast stretch it did not need.
        #
        # Each variant below addresses one finding, and the loop STOPS at
        # the first pass good enough to satisfy the caller. An image with
        # no findings produces an empty plan and pays for nothing.
        if current is None or not satisfied(current):
            for variant in preprocess_plan.plan(report):
                try:
                    built = variant.build(image)
                    if built is image:          # nothing to change (e.g. no outline to flatten)
                        continue
                    candidate = attempt(variant.label, built)
                except Exception:
                    # A transform that fails costs its own variant and
                    # nothing else. The document still has every other
                    # route to being read.
                    logger.warning(
                        "Preprocessing variant '%s' failed", variant.label,
                        exc_info=True,
                    )
                    continue

                if candidate is not None and satisfied(candidate):
                    current = candidate
                    break

        # THE LEGACY COMBINED PASS, as a safety net rather than a first
        # response. It runs when the targeted variants did not recover the
        # document, and when quality analysis was unavailable -- so an
        # environment without OpenCV behaves exactly as it did before, and
        # this change can only add recoveries, never remove one.
        if current is None or not satisfied(current):
            legacy = preprocess_plan.fallback()
            enhanced = attempt(legacy.label, legacy.build(image))

            if enhanced is not None and satisfied(enhanced):
                current = enhanced

        # Rotations are only worth trying when the document is unreadable,
        # not merely incomplete. UNREADABLE INCLUDES "identified, nothing read":
        # a passport photographed sideways was classified from its header
        # (REPUBLIC OF INDIA reads at any angle) yet resolved ZERO fields, and
        # the identified-type check skipped the rotation that reads it
        # (passport_samples0_1, 2026-10-06). A rotated pass only replaces the
        # current one when it resolves more (_quality).
        best_so_far = max(attempts, key=lambda c: _quality(c.result)) if attempts else None
        unreadable = (best_so_far is None
                      or best_so_far.result.document_type is DocumentType.UNKNOWN
                      # no REQUIRED field read (a computed flag like mrz_valid=False
                      # still counts as a resolved field, so total is not the test)
                      or _quality(best_so_far.result)[0] == 0)
        if rotate and unreadable:
            variants = [(label, preprocess.ocr_ready(rotated)) for label, rotated in preprocess.rotations(image)]
            # THE THREE ROTATIONS ARE READ TOGETHER (2026-10-14): on 12 real passport photos 9 ran all three, one
            # after another, ~2-3 s each. Each is OCR'd on its own engine at the same time; the choice below is
            # the unchanged in-order loop (first rotation that resolves more wins), so the result is the same.
            reads = _read_rotations(variants, engine)
            for (label, rotated_image), read in zip(variants, reads):
                rotated_outcome = attempt(label, rotated_image, read)

                if (
                    rotated_outcome is not None
                    and rotated_outcome.result.document_type
                    is not DocumentType.UNKNOWN
                    and (best_so_far is None
                         or _quality(rotated_outcome.result) > _quality(best_so_far.result))
                ):
                    current = rotated_outcome
                    break

    # ONE TARGETED RETRY (2026-11-27 audit). The chain above could run up to twelve full OCR passes on a hard
    # card (passport P95 32 s on the synthetic held-out set). Here the first pass's own evidence chooses ONE
    # recovery -- the MRZ band, an orientation fix, a geometry / legibility transform the quality report asked
    # for, the card cut out of the frame, or the angle classifier -- built on the DOWNSCALED image and read with
    # the per-line angle classifier. DOCUMENT_OCR_MAX_RETRIES raises the budget (each further retry takes the
    # next choice); the best pass still wins on _quality, so a retry can only add fields.
    if not legacy_mode and escalate and not settled:
        budget = max_retries()
        tried: set[str] = set()
        # Recover while the caller is not satisfied OR a required field is still missing / invalid -- the same
        # test the earlier MRZ-band / angle-classifier / card-crop passes used (a passport the caller accepts on
        # its class and number still needs its MRZ verified for the fields to be right).
        def sideways(candidate) -> bool:
            return rotate and candidate is not None and _looks_rotated(candidate.tokens)

        while budget > 0 and (current is None or not satisfied(current) or not _is_complete(current.result)
                              or sideways(current)):
            plan = _choose_retry(current, standard_image, report, rotate=rotate, tried=tried, source=image)
            if plan is None:
                break
            label, build = plan
            tried.add(label)
            budget -= 1
            try:
                if label == "mrz_band":
                    candidate = band_pass(current)
                else:
                    built = build()
                    candidate = attempt(label, built) if built is not None else None
            except Exception:  # noqa: BLE001 - a failed recovery costs only itself
                logger.warning("Recovery pass '%s' failed", label, exc_info=True)
                candidate = None
            if candidate is not None and (
                    current is None or _quality(candidate.result) > _quality(current.result)
                    # an upright read of a sideways card wins a tie: its labels sit beside their own values
                    or (sideways(current) and not sideways(candidate)
                        and _quality(candidate.result) >= _quality(current.result))):
                current = candidate

    # LEVEL THE READ THAT WON (2026-12-21, a real PAN at ~55 degrees, small in the frame): the first pass read nothing,
    # 'flatten' cut the card out but left it diagonal, and its diagonal boxes put the father's name first. The image
    # that read sideways / diagonally is levelled (deskew.estimate: any tilt; orient.upright: the quarter / half
    # turn) and read once more. Outside the retry budget: it only runs for such a read and only corrects it.
    if (not legacy_mode and escalate and not settled and rotate and current is not None
            and _looks_rotated(current.tokens) and current.image is not None):
        try:
            from app.agents.document_agent import deskew as _deskew

            source_image = current.image
            rotation = _deskew.estimate(source_image, engine)
            levelled = _deskew.straighten(source_image, rotation) if rotation is not None else source_image
            levelled, turned = orient.upright(levelled, engine)
            if rotation is not None or turned.turned:
                candidate = attempt("level", preprocess.standard(levelled))
                if (candidate is not None and not _looks_rotated(candidate.tokens)
                        and _quality(candidate.result) >= _quality(current.result)):
                    current = candidate
        except Exception:  # noqa: BLE001 - a failed recovery costs only itself
            logger.warning("Recovery pass 'level' failed", exc_info=True)

    # A TILTED CARD WITH MERGED NAMES (2026-12-22, dev synthetic PAN at ~10 degrees: "SANJAYGUPTA" / "VIJAYGUPTA"):
    # the read is complete, so no geometry retry ran; a tilted line also defeats the Tesseract re-spacing. When a name
    # still holds a merged word, the tilt is measured and a levelled copy read once more (only such cards pay); the level
    # read is kept when it reads the same letters -- measured: Tesseract split both names on the level line, none on the
    # tilted one.
    level_pick = None

    def _looks_tilted(tokens) -> bool:
        """A tilt read from the boxes alone (no detection): on a tilted line a long box grows taller by its width x
        tan(tilt); short words keep the text height. Median (height - text height) / width of the long boxes >= tan 5."""
        boxes = [(t.x1 - t.x0, t.y1 - t.y0) for t in tokens or [] if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
        short = sorted(h for w, h in boxes if w < 2.5 * h)
        if len(short) < 2:
            return False
        text_h = short[len(short) // 2]
        slopes = sorted((h - text_h) / w for w, h in boxes if w >= 4 * text_h)
        return len(slopes) >= 3 and slopes[len(slopes) // 2] >= 0.087

    def _merged_names(candidate) -> int:
        return sum(1 for n in ("name", "father_name") if _has_merged_word(candidate.result.value(n)))

    if (not legacy_mode and escalate and not settled and current is not None and current.image is not None
            and "level_tilt" not in {w.split("=", 1)[1] for a in attempts for w in a.result.warnings
                                      if w.startswith("ocr_pass=")}
            and (os.getenv("DOCUMENT_LEVEL_TILT", "true") or "true").strip().lower() not in {"0", "false", "no", "off"}
            and _merged_names(current) and _looks_tilted(current.tokens)):
        try:
            from app.agents.document_agent import deskew as _deskew

            tilt = _deskew.estimate(current.image, engine)
            if tilt is not None:
                candidate = attempt("level_tilt", preprocess.standard(_deskew.straighten(current.image, tilt)))
                # the SAME letters read from a level line: the Tesseract re-spacing at the end can now split them
                # (it cannot on a tilted line); a read that changed any letter is not taken
                letters = lambda c, n: re.sub(r"[^A-Z]", "", str(c.result.value(n) or "").upper())  # noqa: E731
                if (candidate is not None and _quality(candidate.result) >= _quality(current.result)
                        and all(letters(candidate, n) == letters(current, n) for n in ("name", "father_name"))):
                    current = level_pick = candidate
        except Exception:  # noqa: BLE001 - a failed recovery costs only itself
            logger.warning("Recovery pass 'level_tilt' failed", exc_info=True)

    # A CARD TURNED 20+ DEGREES (2026-12-22): RapidOCR reads such lines unevenly -- at ~45 degrees it skipped the
    # holder's name line and the father's name became the holder's, VERIFIED. The tilt is known from the quads, so a
    # level copy is read ONCE (no detection search; only such cards pay); the level read wins any tie.
    if (not legacy_mode and current is not None and current.image is not None
            and "level_quad" not in {w.split("=", 1)[1] for a in attempts for w in a.result.warnings
                                     if w.startswith("ocr_pass=")}
            and (os.getenv("DOCUMENT_LEVEL_QUAD", "true") or "true").strip().lower() not in {"0", "false", "no", "off"}):
        quad_tilt = _quad_tilt(current.tokens)
        if quad_tilt is not None and abs(quad_tilt) >= 20:
            try:
                from app.agents.document_agent import deskew as _deskew

                level_image = _deskew.straighten(current.image, quad_tilt)
                candidate = attempt("level_quad", preprocess.standard(level_image))
                if candidate is not None and _quality(candidate.result) >= _quality(current.result):
                    # the element checks (photo, signature) look at the SAME level card the fields came from
                    candidate.source = level_image
                    current = level_pick = candidate
            except Exception:  # noqa: BLE001 - a failed recovery costs only itself
                logger.warning("Recovery pass 'level_quad' failed", exc_info=True)

    # A SMALL CARD IN A BIG PHOTO (2026-11-27, real licences; app/config/ocr_small_card.yaml): even when the pass
    # looks complete, the block its fields came from is cut from the ORIGINAL upload and read once at the OCR size.
    # The re-read wins any tie -- the same fields read from ~4x the pixels -- and loses to a pass that read more.
    preferred = None
    if (not legacy_mode and escalate and not settled and current is not None
            and not _confidently_complete(current.result)):
        try:
            small = _small_card_crop(current, image)
            candidate = attempt("small_card", preprocess.ocr_ready(small)) if small is not None else None
        except Exception:  # noqa: BLE001 - a failed recovery costs only itself
            logger.warning("Recovery pass 'small_card' failed", exc_info=True)
            candidate = None
        if candidate is not None and _quality(candidate.result) >= _quality(current.result):
            current = preferred = candidate

    if not attempts:
        return None

    # equal quality: an upright read beats a sideways one (labels beside their own values); a FILLER pass
    # (local_contrast) never wins -- it only fills the winner's missing fields below
    def _filler(candidate) -> bool:
        return "ocr_pass=local_contrast" in (candidate.result.warnings or [])

    contenders = [a for a in attempts if not _filler(a)] or attempts
    best = max(contenders, key=lambda candidate: (_quality(candidate.result),
                                                  not _looks_rotated(candidate.tokens)))
    # the level read of a tilted card wins a tie: the same letters, and its names can be re-spaced (2026-12-22)
    if level_pick is not None and _quality(level_pick.result) >= _quality(best.result):
        best = level_pick
    if preferred is not None and _quality(preferred.result) >= _quality(best.result):
        best = preferred

    # NAME SPACING ONCE: the winning pass alone is re-extracted with the Tesseract spacing recovery.
    if not settled:
        _respace_winner(best, engine_name=engine.name, force_type=force_type, source=image)

    if len(attempts) > 1:
        best.result.warnings.append(f"ocr_passes_tried={len(attempts)}")
        _fill_missing_from_passes(best, attempts)
        # WHAT THE WHOLE PHOTO SHOWED (2026-12-01): a card-crop pass can win and no longer see the phone's status
        # bar or the second document beside the card; what any pass of THIS upload saw stays on the result.
        for candidate in attempts:
            for warning in candidate.result.warnings:
                if warning.startswith(("screen_recapture=", "multiple_documents=")) \
                        and warning not in best.result.warnings:
                    best.result.warnings.append(warning)

    # NAMES ARE NEVER PUBLISHED FROM A SIDEWAYS / DIAGONAL READ (2026-12-21): its reading order is not the card's
    # (the father's name came first on a real tilted PAN and was VERIFIED as the holder's). Dropped -> REVIEW.
    if rotate and _looks_rotated(best.tokens):
        dropped = [n for n in NAME_FIELDS if n in (best.result.fields or {})]
        for n in dropped:
            best.result.fields.pop(n, None)
        if dropped:
            best.result.warnings.append("names_not_trusted=text_not_level")

    best.ocr_ms = cumulative_ocr_ms
    best.passes = telemetry["ocr_passes"]
    if orientation is not None and orientation.turned:
        best.result.warnings.append(f"auto_oriented={orientation.turned}")
    best.labels = [
        warning.split("=", 1)[1]
        for candidate in attempts
        for warning in candidate.result.warnings
        if warning.startswith("ocr_pass=")
    ]

    best.result.processing.ocr_ms = round(cumulative_ocr_ms, 2)
    best.result.processing.source_width = telemetry["source_width"]
    best.result.processing.source_height = telemetry["source_height"]
    best.result.processing.processed_width = telemetry["processed_width"]
    best.result.processing.processed_height = telemetry["processed_height"]
    best.result.processing.ocr_thread = telemetry["ocr_thread"]
    best.result.processing.ocr_passes = telemetry["ocr_passes"]
    best.quality = report

    # TWO-ENGINE VOTING (voting.py): a required field the primary engine left
    # missing or invalid gets a second opinion; accepted only if it validates,
    # and a valid-but-different value is reported, never silently chosen.
    try:
        from app.agents.document_agent import voting

        best.voting = voting.second_opinion(best)
    except Exception:  # noqa: BLE001 - the primary result stands
        logger.warning("Second OCR opinion failed", exc_info=True)

    if best is not None and best.source is None:
        best.source = image
    return best


def _run_passes(
    engine,
    image,
    force_type: DocumentType | None = None,
) -> DocumentExtractionResult:
    """Shared pass/escalation logic for both entry points."""
    outcome = recognise(
        engine,
        image,
        force_type=force_type,
    )

    if outcome is None:
        return DocumentExtractionResult(
            document_type=DocumentType.UNKNOWN,
            status=DocumentStatus.FAILED,
            ocr_engine=engine.name,
            errors=[
                "OCR returned no text. Image may be blank or unreadable."
            ],
            processing=ProcessingTimes(
                ocr_ms=0.0,
                total_ms=0.0,
            ),
        )

    return outcome.result


__all__ = [
    "extract_document",
    "extract_from_tokens",
    "merge_results",
    "recognise",
    "Recognition",
]

