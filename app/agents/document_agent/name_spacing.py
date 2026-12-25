"""
Word-spacing recovery for name fields.

RapidOCR's recognition model returns a whole text line as one string and
frequently drops the spaces inside a name ("LAXMISANTOSHGUPTA"). Tesseract
reports one box PER WORD, so re-reading just the name region with Tesseract
recovers the word boundaries.

Both engines are free and run locally, so no customer data leaves the host.

SAFETY IS THE POINT HERE. A corrupted name is worse than a name with no
spaces: the compacted form still matches an LOS record through `name_key`,
whereas "AMIT AKHILES HPANDEY" is simply wrong data. The recovered value is
therefore accepted only when it is the SAME LETTERS as the original, merely
regrouped. Anything else is discarded and the original is kept.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

from app.agents.document_agent.schemas import OCRToken

logger = logging.getLogger(__name__)

MIN_WORD_CONFIDENCE = 30.0   # Tesseract reports 0-100
# Upscale target for the name crop. Measured on the sample set: 120px gives
# the identical result as 300px at half the cost (167ms vs 347ms), because
# Tesseract's line segmentation does not need the extra pixels.
# Crop heights tried in order. 120px resolves most names at roughly half the
# cost of the larger size, but a short crop taken from an already-downscaled
# card can lose the word gaps entirely -- one licence produced
# "S/DW of KAMBLE" at 120px and "S/D/W of MANOJ KAMBLE" at 220px. The larger
# size is an escalation, paid only when the cheap pass fails the guard.
CROP_HEIGHTS = (120, 220)
TARGET_CROP_HEIGHT = CROP_HEIGHTS[0]

# Page segmentation modes tried per crop height, cheapest first.
#
# psm 7 ("a single text line") is the natural fit and usually wins. It also
# returns NOTHING at all on some crops: a Maharashtra smart-card licence whose
# guardian token read "S/DWOfRAMESHVERMA" produced an empty result at both crop
# heights under psm 7, so the name stayed unspaced and "RAMESHVERMA" was
# reported where the card prints "RAMESH VERMA". psm 6 ("a uniform block")
# reads that same crop cleanly. Trying it second costs nothing on the crops
# psm 7 already handles, because the search stops at the first success.
CROP_MODES = (7, 6)


_SUPPRESSED: ContextVar[bool] = ContextVar("name_spacing_suppressed", default=False)


@contextmanager
def suppressed():
    """No spacing recovery inside this block, for this request only (a first look whose fields may never be used)."""
    token = _SUPPRESSED.set(True)
    try:
        yield
    finally:
        _SUPPRESSED.reset(token)


def enabled() -> bool:
    return not _SUPPRESSED.get() and os.getenv("DOCUMENT_NAME_SPACING", "true").lower() == "true"


# Where the Windows installer (UB-Mannheim, `winget install UB-Mannheim.TesseractOCR`) puts the program. It does
# NOT add itself to PATH, so on a fresh laptop pytesseract found nothing and every name silently kept RapidOCR's
# missing spaces ("RAHULSHARMA"). TESSERACT_CMD overrides; PATH is tried first.
_WINDOWS_INSTALLS = (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                     r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")


@lru_cache(maxsize=1)
def tesseract_ready() -> bool:
    """
    Point pytesseract at the Tesseract program once: TESSERACT_CMD, else PATH, else the Windows installer's folder.
    False when there is none -- said ONCE as a WARNING (names then keep RapidOCR's spacing), never per request.
    """
    try:
        import pytesseract
    except ImportError:
        logger.warning("Name spacing OFF: pytesseract is not installed (pip install -r requirements.txt).")
        return False
    cmd = (os.getenv("TESSERACT_CMD") or "").strip()
    # a service shipped with its own Tesseract (<service>/tools/tesseract): nothing to install, no PATH to set
    bundled = os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 3, "tools", "tesseract",
                           "tesseract.exe")
    if not cmd and os.path.isfile(bundled):
        cmd = os.path.normpath(bundled)
    if not cmd and not shutil.which("tesseract"):
        local = os.getenv("LOCALAPPDATA")                     # winget's per-user install lands here
        per_user = (os.path.join(local, "Tesseract-OCR", "tesseract.exe"),
                    os.path.join(local, "Programs", "Tesseract-OCR", "tesseract.exe")) if local else ()
        cmd = next((c for c in (*_WINDOWS_INSTALLS, *per_user) if os.path.isfile(c)), "")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        version = pytesseract.get_tesseract_version()
    except Exception:  # noqa: BLE001 - not installed / not runnable
        logger.warning("Name spacing OFF: the Tesseract program was not found, so names keep the OCR's spacing "
                       "(RAHULSHARMA). Install it (Windows: winget install UB-Mannheim.TesseractOCR) or set "
                       "TESSERACT_CMD to tesseract.exe, then restart.")
        return False
    logger.info("Name spacing on: Tesseract %s (%s)", version, pytesseract.pytesseract.tesseract_cmd)
    return True


# ---------------------------------------------------------------------------------------------------------------
# TESSERACT IN PROCESS (2026-12-21, PAN latency): the program costs ~250 ms a read (process start + model load);
# tesserocr keeps the model loaded -> ~25 ms. A small pool of API objects per segmentation mode (an API object is not
# thread-safe; the callers read from short-lived threads, so a thread-local one would be re-made every request).
# ---------------------------------------------------------------------------------------------------------------
import threading as _threading

_API_POOL: dict[int, list] = {}
_API_LOCK = _threading.Lock()
_INPROC_BROKEN = False


def _inprocess_on() -> bool:
    return not _INPROC_BROKEN and (os.getenv("NAME_SPACING_INPROCESS", "true") or "true").strip().lower() not in {
        "0", "false", "no", "off"}


def _tessdata_dir() -> str | None:
    prefix = (os.getenv("TESSDATA_PREFIX") or "").strip()
    if prefix and os.path.isdir(prefix):
        return prefix
    try:
        import pytesseract

        cmd = pytesseract.pytesseract.tesseract_cmd
        cmd = cmd if os.path.isabs(cmd) else (shutil.which(cmd) or "")
        folder = os.path.join(os.path.dirname(cmd), "tessdata") if cmd else ""
        return folder if folder and os.path.isdir(folder) else None
    except Exception:  # noqa: BLE001
        return None


def _words_data(crop, mode: int) -> dict:
    """{"text": [...], "conf": [...]} of the words Tesseract reads in `crop` at page-segmentation `mode` -- in process
    when tesserocr is there, else the Tesseract program (pytesseract.image_to_data), exactly as before."""
    global _INPROC_BROKEN
    if _inprocess_on():
        api = None
        try:
            import tesserocr

            with _API_LOCK:
                free = _API_POOL.setdefault(mode, [])
                api = free.pop() if free else None
            if api is None:
                folder = _tessdata_dir()
                try:
                    api = (tesserocr.PyTessBaseAPI(path=folder, lang="eng", psm=mode) if folder
                           else tesserocr.PyTessBaseAPI(lang="eng", psm=mode))
                except Exception as exc:  # noqa: BLE001 - no model here: the program from now on, said once
                    _INPROC_BROKEN = True
                    logger.warning("Name spacing: in-process Tesseract unavailable (%s); using the program",
                                   type(exc).__name__)
                    raise ImportError from exc
            try:
                api.SetImage(crop)
                api.Recognize()
                level = tesserocr.RIL.WORD
                texts, confs = [], []
                iterator = api.GetIterator()
                for r in (tesserocr.iterate_level(iterator, level) if iterator is not None else []):
                    try:
                        word = r.GetUTF8Text(level) or ""
                    except RuntimeError:          # tesserocr: "No text returned" for an empty word -- no word there
                        continue
                    texts.append(word)
                    confs.append(float(r.Confidence(level)))
                return {"text": texts, "conf": confs}
            finally:
                with _API_LOCK:
                    _API_POOL.setdefault(mode, []).append(api)
        except ImportError:
            _INPROC_BROKEN = True
        except Exception as exc:  # noqa: BLE001 - the program below reads it as before
            logger.debug("in-process Tesseract failed (%s: %s); using the program", type(exc).__name__, str(exc)[:120])
    import pytesseract

    return pytesseract.image_to_data(crop, config=f"--psm {mode}", output_type=pytesseract.Output.DICT)


def _letters(text: str) -> str:
    return re.sub(r"[^A-Z]", "", (text or "").upper())


def word_map(image) -> list[tuple[float, float, float, float, str]] | None:
    """
    Read the WHOLE image once with Tesseract and return word boxes.

    Tesseract reports one box per word, which is exactly the information the
    RapidOCR recogniser discards. Doing this once per document instead of once
    per name field halves the cost on a PAN (name + father) and matters more
    on a licence (name + guardian).

    Returns None when Tesseract is unavailable; callers then keep the
    unspaced value.
    """
    if not tesseract_ready():
        return None
    import pytesseract

    try:
        data = pytesseract.image_to_data(
            image, config="--psm 11", output_type=pytesseract.Output.DICT
        )
    except Exception as exc:
        logger.debug("Tesseract word pass failed: %s", exc)
        return None

    words = []
    for i, text in enumerate(data["text"]):
        word = str(text).strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if conf < MIN_WORD_CONFIDENCE:
            continue
        x, y = float(data["left"][i]), float(data["top"][i])
        words.append((x, y, x + float(data["width"][i]), y + float(data["height"][i]), word))
    return words


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def recover_from_words(
    words, token: OCRToken, value: str | None = None
) -> str | None:
    """
    Rebuild spacing for `token` from a pre-computed Tesseract word map.

    Words whose boxes fall inside the token's box are taken in reading order.
    The letters-identical guard still applies, so a Tesseract misread can never
    replace the extracted value.
    """
    if not enabled() or not words:
        return None

    subject = value if value is not None else token.text
    original = _letters(subject)
    if len(original) < 6:
        return None

    tol_y = max(2.0, token.height * 0.6)
    inside = [
        w for w in words
        if _overlap(w[0], w[2], token.x0, token.x1) > (w[2] - w[0]) * 0.5
        and abs((w[1] + w[3]) / 2 - token.cy) <= tol_y
    ]
    if len(inside) < 2:
        return None

    inside.sort(key=lambda w: w[0])
    candidate = re.sub(r"[^A-Z ]", "", " ".join(w[4] for w in inside).upper())
    candidate = re.sub(r"\s+", " ", candidate).strip()

    if _letters(candidate) != original:
        # no names in logs, at any level (2026-11-27 audit): lengths only
        logger.debug("Spacing rejected (letters differ): %d -> %d letters", len(_letters(subject)),
                     len(_letters(candidate)))
        return None
    if sum(1 for w in candidate.split() if len(w) < 2) > 1:
        return None
    return candidate


def recover(image, token: OCRToken, value: str | None = None) -> str | None:
    """
    Re-read `token`'s region with Tesseract and return a spaced version.

    `value` is the EXTRACTED field value, which may already have had a label
    stripped from it ("S/D/W of: RAMESH VERMA" -> "RAMESH VERMA"). The guard must
    compare against that value, not the raw token: comparing against the token
    let a stripped label reappear in the recovered name.

    Returns None when the region cannot be improved, which is the common case
    for already-spaced names and for crops Tesseract cannot read.
    """
    if not enabled():
        return None

    subject = value if value is not None else token.text
    original = _letters(subject)
    if len(original) < 6:
        return None

    if not tesseract_ready():
        return None
    try:
        from PIL import Image
    except ImportError:
        logger.debug("Pillow not installed; name spacing recovery skipped.")
        return None

    try:
        pad = max(2, int(token.height * 0.35))
        box = (
            max(0, int(token.x0) - pad),
            max(0, int(token.y0) - pad),
            min(image.width, int(token.x1) + pad),
            min(image.height, int(token.y1) + pad),
        )
        base = image.crop(box)
        if base.width < 8 or base.height < 8:
            return None
    except Exception as exc:
        logger.debug("Name spacing crop failed: %s", exc)
        return None

    # A card photographed sideways gives a crop taller than it is wide, and
    # Tesseract reads horizontal text only -- it returned nothing at all for
    # a real rotated licence whose name was perfectly legible once turned
    # upright. The upright crop is always tried first, so nothing changes for
    # the ordinary case.
    variants = [base]
    if base.height > base.width * 1.3:
        variants += [base.rotate(90, expand=True), base.rotate(270, expand=True)]

    from concurrent.futures import ThreadPoolExecutor

    for variant in variants:
        for target in CROP_HEIGHTS:
            # THE MODES OF ONE CROP, CONCURRENTLY: each is its own Tesseract
            # process, and the first success IN MODE ORDER is taken -- exactly
            # what the sequential loop returned. A licence whose psm 7 read came
            # back empty paid two reads in series (~350 ms); now it pays one.
            with ThreadPoolExecutor(max_workers=len(CROP_MODES)) as pool:
                results = list(pool.map(lambda mode: _read_crop(variant, target, original, mode),
                                        CROP_MODES))
            for recovered in results:
                if recovered:
                    return recovered
    return None


def _read_crop(base, target: int, original: str, mode: int = 7) -> str | None:
    """
    One Tesseract pass at a given crop height and segmentation mode.

    The crop is normalised to `target` px tall, DOWNSCALING when the source is
    large: an earlier version only upscaled, so a crop from a high-resolution
    photo stayed huge and Tesseract paid for pixels it does not need.
    """
    try:
        import pytesseract
        from PIL import Image

        ratio = target / base.height
        crop = base.resize(
            (max(8, int(base.width * ratio)), target), Image.LANCZOS
        )
        data = _words_data(crop, mode)
    except Exception as exc:
        logger.debug(
            "Tesseract pass failed at %dpx psm%d: %s", target, mode, type(exc).__name__
        )
        return None

    words = [
        str(w).strip()
        for w, c in zip(data["text"], data["conf"])
        if str(w).strip() and float(c) >= MIN_WORD_CONFIDENCE
    ]
    if len(words) < 2:
        return None

    candidate = " ".join(words).upper()
    candidate = re.sub(r"[^A-Z ]", "", candidate)
    candidate = re.sub(r"\s+", " ", candidate).strip()

    # The crop often contains more than the value: a label in front of it
    # ("S/D/W of: RAMESH VERMA"), and on a rotated card a whole block of
    # neighbouring fields around it. Search every CONTIGUOUS run of words for
    # one whose letters reconstruct the extracted value exactly. An earlier
    # version only considered trailing runs, which could not find a name
    # sitting in the middle of such a block. The letters-identical guard
    # itself is never relaxed -- only where the run may start and end.
    if _letters(candidate) != original:
        words_out = candidate.split()
        for start in range(len(words_out)):
            for end in range(start + 1, len(words_out) + 1):
                run = " ".join(words_out[start:end])
                if _letters(run) == original:
                    candidate = run
                    break
            else:
                continue
            break

    # The decisive guard: same letters in the same order, only regrouped.
    # This rejects Tesseract misreads outright instead of trusting them.
    if _letters(candidate) != original:
        logger.debug(
            "Name spacing rejected at %dpx psm%d: letters differ (%d letters)",
            target,
            mode,
            len(_letters(candidate)),
        )
        return None

    # Fragmentation guard: Tesseract sometimes splits a word into loose
    # letters ("A J I T"). A single one-character word is NOT fragmentation
    # though -- Indian names carry initials, and a real Telangana licence
    # prints "VENKATAIAH V", which this rejected outright.
    parts = candidate.split()
    if sum(1 for w in parts if len(w) < 2) > 1:
        return None

    return candidate


# ---- ANY TEXT, NOT ONLY NAMES (2026-12-04, owner: "generic fix chahiye") -------------------------------------------
# A licence address came back "203/8,2NDFLOORSOMSHIVAMBUILDINGVARALADEVIROAD...": RapidOCR drops the word gaps of
# tight card print, and only NAMES were ever re-spaced. The same Tesseract crop read re-spaces any token, with a
# guard of its own: the token's letters AND digits, in order, must be exactly what Tesseract read -- only the gaps
# may change, and the token's own punctuation is kept where it was. So a misread can never alter a value.

#: a token needs re-spacing when it holds a run of at least this many letters with no gap ("SOMSHIVAMBUILDING")
MERGED_RUN = 12
_RUN = re.compile(r"[A-Z]{%d,}" % MERGED_RUN)


def needs_respacing(text: str | None) -> bool:
    t = str(text or "").upper()
    return "<" not in t and bool(_RUN.search(t))       # an MRZ line (its '<' fillers) is never touched


def _alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


#: the share of the token's letters / digits that must match Tesseract's read, in order, for its gaps to be used
MIN_ALIGNED = 0.9


def _breaks_into(original: str, words: list[str]) -> str | None:
    """`original` with a space added where Tesseract's `words` have a gap, or None when the two reads do not agree.

    The crop often holds more than the token (a neighbouring line), and Tesseract may misread a letter. So the
    token's letters / digits are ALIGNED to Tesseract's (difflib): at least MIN_ALIGNED of them must match in order,
    and only gaps that fall between two matched characters are taken. The characters are always the token's own --
    Tesseract decides only where the spaces go -- and existing spaces and punctuation stay where they were."""
    import difflib

    mine = _alnum(original)
    if not mine:
        return None
    theirs, gaps = "", set()
    for word in words:
        chunk = _alnum(word)
        if not chunk:
            continue
        if theirs:
            gaps.add(len(theirs))                       # a gap before this word, at this position of `theirs`
        theirs += chunk
    matcher = difflib.SequenceMatcher(None, mine, theirs, autojunk=False)
    to_mine: dict[int, int] = {}
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            to_mine[b + k] = a + k
    if len(to_mine) < MIN_ALIGNED * len(mine):
        return None
    boundaries = {to_mine[g] for g in gaps
                  if g in to_mine and (g - 1) in to_mine and to_mine[g] == to_mine[g - 1] + 1
                  and 0 < to_mine[g] < len(mine)}
    if not boundaries:
        return None
    out, seen = [], 0
    for ch in original:
        if ch.upper().isalnum() and ch.isascii():
            if seen in boundaries and out and out[-1] != " ":
                out.append(" ")
            seen += 1
        out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def respace_token(image, token: OCRToken) -> str | None:
    """`token`'s text with the word gaps Tesseract sees in its crop, or None when nothing is gained or the guard
    refuses (letters / digits not identical). Same crop, sizes and modes as `recover`."""
    if not enabled() or _SUPPRESSED.get() or not needs_respacing(token.text) or not tesseract_ready():
        return None
    try:
        import pytesseract
        from PIL import Image

        pad = max(2, int(token.height * 0.35))
        box = (max(0, int(token.x0) - pad), max(0, int(token.y0) - pad),
               min(image.width, int(token.x1) + pad), min(image.height, int(token.y1) + pad))
        base = image.crop(box)
        if base.width < 8 or base.height < 8:
            return None
        for target in CROP_HEIGHTS:
            ratio = target / base.height
            crop = base.resize((max(8, int(base.width * ratio)), target), Image.LANCZOS)
            for mode in CROP_MODES:
                data = _words_data(crop, mode)
                words = [str(w).strip() for w, c in zip(data["text"], data["conf"])
                         if str(w).strip() and float(c) >= MIN_WORD_CONFIDENCE]
                if len(words) < 2:
                    continue
                spaced = _breaks_into(token.text, words)
                if spaced and spaced != re.sub(r"\s+", " ", token.text).strip():
                    return spaced
    except Exception as exc:  # noqa: BLE001 - spacing is an enhancement; the token stands as read
        logger.debug("text re-spacing failed: %s", type(exc).__name__)
    return None


def apply_gaps(value: str, token_text: str, spaced_token: str) -> str | None:
    """`value` with the word gaps `spaced_token` adds to `token_text`, placed by LETTERS / DIGITS, not by raw text:
    an extractor drops a caption ("Address:") or rejoins lines, so the token is rarely a plain substring of the
    field. The token's letters / digits are found in the value's (exactly, or the longest shared run of at least
    MERGED_RUN), and a space goes before each mapped character that starts a word in `spaced_token`. Only spaces are
    added; None when nothing maps."""
    import difflib

    def alnum_positions(text: str) -> tuple[str, list[int]]:
        chars, where = [], []
        for i, ch in enumerate(text):
            if ch.isascii() and ch.isalnum():
                chars.append(ch.upper())
                where.append(i)
        return "".join(chars), where

    tok, _ = alnum_positions(token_text)
    starts, seen, prev_gap = set(), 0, False
    for ch in spaced_token:
        if ch.isascii() and ch.isalnum():
            if prev_gap and seen:
                starts.add(seen)                      # alnum index (in the token) that begins a new word
            seen += 1
            prev_gap = False
        elif ch == " ":
            prev_gap = True
    if not starts or not tok:
        return None
    val, where = alnum_positions(value)
    at = val.find(tok)
    if at >= 0:
        mapping = {k: at + k for k in range(len(tok))}
    else:
        block = difflib.SequenceMatcher(None, tok, val, autojunk=False).find_longest_match(0, len(tok), 0, len(val))
        if block.size < MERGED_RUN:
            return None
        mapping = {block.a + k: block.b + k for k in range(block.size)}
    insert = sorted({where[mapping[k]] for k in starts if k in mapping and mapping[k] > 0})
    out, last = [], 0
    for pos in insert:
        if value[pos - 1] != " ":
            out.append(value[last:pos])
            out.append(" ")
            last = pos
    out.append(value[last:])
    new = "".join(out)
    return new if new != value else None


__all__ = [
    "recover", "recover_from_words", "word_map", "enabled",
    "MIN_WORD_CONFIDENCE", "needs_respacing", "respace_token", "apply_gaps",
]