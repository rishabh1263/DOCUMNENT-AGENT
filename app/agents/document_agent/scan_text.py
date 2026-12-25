"""
TEXT FROM A SCANNED OR PHOTOGRAPHED DOCUMENT, in reading-order lines -- for the
text-layer parsers (salary slip, ...) that otherwise read nothing from a scan.

MEASURED NEED (2026-10-03): the salary-slip parser read 7/7 fields from a real
native-text slip and 0/7 from the SAME slip as an image-only PDF, rotated, blurred,
low-resolution, JPEG-compressed or photographed -- it had no OCR path at all.

    rasterise   PDF pages via PyMuPDF (no poppler process), image files directly
    orient      Tesseract OSD turns a sideways / upside-down page upright
                (SCAN_OSD_ENABLED, default on; only when OSD is confident)
    ocr         the engine configured FOR THE DOCUMENT TYPE:
                  <TYPE>_OCR_ENGINE = rapidocr (default) | tesseract
                  <TYPE>_OCR_LANG   = tesseract languages, e.g. eng+hin
    lines       tokens regrouped into lines by vertical position, so a parser
                that reads "Caption  value" lines reads a scan as it reads text

NOTHING HERE DECIDES ANYTHING: it returns text. The parser and its own checks
(e.g. net pay = gross - deductions) decide whether what was read can be trusted.
"""

from __future__ import annotations

import io
import logging
import os
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")


def is_image(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def rasterise(path: str, *, dpi: int = 200, max_pages: int = 2) -> list[Any]:
    """PIL images of the first `max_pages` pages (or the image itself)."""
    from PIL import Image

    if is_image(path):
        try:
            return [Image.open(path).convert("RGB")]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not open image: %s", exc)
            return []
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz  # type: ignore[no-redef]
        with fitz.open(path) as doc:
            return [Image.open(io.BytesIO(page.get_pixmap(dpi=dpi).tobytes("png"))).convert("RGB")
                    for page in list(doc)[:max_pages]]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not rasterise PDF: %s", exc)
        return []


def orient(image: Any) -> Any:
    """Upright, by Tesseract OSD -- unchanged when OSD is off, unavailable or unsure."""
    if (os.getenv("SCAN_OSD_ENABLED", "true") or "true").lower() != "true":
        return image
    try:
        import pytesseract

        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT, config="--psm 0")
        angle = int(osd.get("rotate") or 0)
        if angle and float(osd.get("orientation_conf") or 0) >= 1.5:
            return image.rotate(-angle, expand=True, fillcolor="white")
    except Exception as exc:  # noqa: BLE001 - too little text, or no tesseract: leave it
        logger.debug("OSD skipped: %s", exc)
    return image


def deskew(image: Any, max_angle: float = 5.0) -> Any:
    """
    Straighten a slightly tilted page (a phone photo, a skewed scan).

    MEASURED NEED: a 3-degree tilt drifted tokens across rows, values attached to
    the wrong captions, and the slip read 1/7 fields (the arithmetic check kept it
    PARTIAL). The angle is the one whose horizontal projection profile is sharpest
    -- text rows line up -- on a binarised, downscaled copy; only |angle| >= 0.5
    degrees is corrected (SCAN_DESKEW_ENABLED, default on).
    """
    if (os.getenv("SCAN_DESKEW_ENABLED", "true") or "true").lower() != "true":
        return image
    try:
        import numpy as np

        small = image.convert("L")
        scale = 900 / max(small.size)
        if scale < 1:
            small = small.resize((int(small.width * scale), int(small.height * scale)))
        ink = (np.asarray(small) < 160).astype(np.uint8) * 255
        from PIL import Image as _Image

        ink_img = _Image.fromarray(ink)
        def sharpness(angle: float, img: Any = None) -> float:
            turned = (img or ink_img).rotate(angle, expand=False, fillcolor=0)
            return float(np.var(np.asarray(turned).sum(axis=1, dtype=np.float64)))

        best_angle, best_score = 0.0, -1.0
        if max_angle <= 5.0:                                  # as before: -5..5 in 0.2-degree steps
            for tenth in range(-50, 51, 2):
                angle = tenth / 10
                score = sharpness(angle)
                if score > best_score:
                    best_angle, best_score = angle, score
        else:
            # 2026-12-21 (ITR): a wider range, coarse 1-degree steps then 0.2 around the best -- about the same work
            # 2026-12-23: the coarse steps look at a half-size copy (a quarter of the work); the fine ones as before
            half = ink_img.resize((max(1, ink_img.width // 2), max(1, ink_img.height // 2)))
            for whole in range(-int(max_angle), int(max_angle) + 1):
                score = sharpness(float(whole), half)
                if score > best_score:
                    best_angle, best_score = float(whole), score
            centre, best_score = best_angle, -1.0
            for tenth in range(-10, 11, 2):
                angle = centre + tenth / 10
                score = sharpness(angle)
                if score > best_score:
                    best_angle, best_score = angle, score
        if abs(best_angle) >= 0.5:
            if max_angle <= 5.0:
                return image.rotate(best_angle, expand=True, fillcolor="white")      # as before
            # 2026-12-21 (ITR): smooth resampling (NEAREST left jagged glyphs) and the white margins the turn added cut
            # away (they made the whole page shrink further at the OCR size)
            turned = image.convert("RGB").rotate(best_angle, resample=_Image.BICUBIC, expand=True, fillcolor="white")
            box = _Image.fromarray((np.asarray(turned.convert("L")) < 200).astype(np.uint8) * 255).getbbox()
            if box:
                pad = int(0.01 * max(turned.size))
                turned = turned.crop((max(0, box[0] - pad), max(0, box[1] - pad), min(turned.width, box[2] + pad),
                                      min(turned.height, box[3] + pad)))
            return turned
    except Exception as exc:  # noqa: BLE001 - leave the page as it is
        logger.debug("Deskew skipped: %s", exc)
    return image


def _tokens_to_lines(tokens: list[Any]) -> str:
    if not tokens:
        return ""
    ordered = sorted(tokens, key=lambda t: (t.cy, t.x0))
    lines: list[list[Any]] = [[ordered[0]]]
    for token in ordered[1:]:
        last = lines[-1][-1]
        if abs(token.cy - last.cy) <= max(6.0, last.height * 0.6):
            lines[-1].append(token)
        else:
            lines.append([token])
    return "\n".join(" ".join(t.text for t in sorted(line, key=lambda x: x.x0)) for line in lines)


def engine_for(document_type: str) -> tuple[str, str]:
    key = str(document_type or "").upper()
    name = (os.getenv(f"{key}_OCR_ENGINE") or "rapidocr").strip().lower()
    lang = (os.getenv(f"{key}_OCR_LANG") or "eng").strip()
    return name, lang


def ocr_page(image: Any, *, engine: str = "rapidocr", lang: str = "eng") -> str:
    """One page's text, as lines, from the chosen engine."""
    if engine == "tesseract":
        try:
            import pytesseract

            return pytesseract.image_to_string(image, lang=lang, config="--psm 6")
        except Exception as exc:  # noqa: BLE001 - fall back to the default engine
            logger.warning("Tesseract OCR failed (%s); using RapidOCR", exc)
    from app.agents.document_agent import preprocess as PP
    from app.agents.document_agent.ocr import get_engine

    tokens, _ = get_engine().read_array(PP.to_array(PP.standard(image)))
    return _tokens_to_lines(tokens)


def _scan_config(document_type: str) -> dict[str, Any]:
    """config financial_documents.yaml scan_ocr.<TYPE> (upright / osd / osd_min_tokens / early_stop); {} = old way."""
    try:
        import yaml

        path = Path(__file__).resolve().parents[2] / "config" / "financial_documents.yaml"
        return ((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("scan_ocr") or {}).get(
            str(document_type or "").upper()) or {}
    except Exception as exc:  # noqa: BLE001 - no config: the old behaviour
        logger.debug("scan_ocr config unreadable: %s", exc)
        return {}


def _iter_rasterise(path: str, *, dpi: int = 200, max_pages: int = 2, pages: list[int] | None = None, most_side: int = 0):
    """Pages one at a time: a page that is never read is never rendered (early stop). `pages`: only these (0-based).
    `most_side`: a page larger than A4 is drawn with this many pixels on its long side, not more."""
    from PIL import Image

    if is_image(path):
        try:
            yield Image.open(path).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not open image: %s", exc)
        return
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz  # type: ignore[no-redef]
        with fitz.open(path) as doc:
            chosen = [doc[i] for i in pages if 0 <= i < doc.page_count] if pages is not None else list(doc)
            for page in chosen[:max_pages]:
                fits = int(most_side * 72 / max(page.rect.width, page.rect.height, 1)) if most_side else dpi
                pix = page.get_pixmap(dpi=max(36, min(dpi, fits)), alpha=False)
                if pix.n == 3:                    # the same pixels without packing and unpacking a PNG (~0.3 s a page)
                    yield Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                else:
                    yield Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not rasterise PDF: %s", exc)


def level(tokens: list[Any], *, most: float = 0.035) -> list[Any]:
    """
    The words with the page's left-over tilt taken out of their heights (2026-12-23).

    A degree of tilt that straightening the picture left behind puts an amount 12 pixels off its own caption, half way
    to the next row. The slope kept is the one at which the most words stand level with each other; it may differ
    between the top and the bottom of the page (a photo taken at an angle). A page that is already level, or has too few
    words to tell, is returned as it is. `most`: 2 degrees, less than half a row.
    """
    import numpy as np

    if len(tokens) < 20:
        return tokens
    x = np.array([(t.x0 + t.x1) / 2 for t in tokens])
    y = np.array([t.cy for t in tokens])
    across = x - float(np.median(x))
    down = 2 * (y - y.min()) / max(1.0, float(y.max() - y.min())) - 1            # -1 at the top, 1 at the bottom
    a, b = np.triu_indices(len(tokens), 1)
    near = (np.abs(y[a] - y[b]) <= 1.5 * most * np.abs(x[a] - x[b]) + 4) & (np.abs(x[a] - x[b]) > 40)
    a, b = a[near], b[near]
    dy, dx, dv = y[a] - y[b], across[a] - across[b], (across * down)[a] - (across * down)[b]
    best, slope, change = -1.0, 0.0, 0.0
    for turn in np.arange(-0.016, 0.0161, 0.002):
        for tilt in np.arange(-most, most + 1e-9, 0.0025):
            score = float(np.exp(-((dy - tilt * dx - turn * dv) / 2.0) ** 2).sum()) * (1 - 4 * abs(float(turn)))
            if score > best:
                best, slope, change = score, float(tilt), float(turn)
    flat = float(np.exp(-(dy / 2.0) ** 2).sum())
    if best < 1.1 * flat:
        return tokens
    off = (slope + change * down) * across
    return [t.model_copy(update={"y0": t.y0 - float(o), "y1": t.y1 - float(o)}) for t, o in zip(tokens, off)]


def _without_side_print(tokens: list[Any]) -> list[Any]:
    """Without the captions printed sideways along a table ("TAX DETAILS"): as tall as several rows, they tied those
    rows into one line."""
    if len(tokens) < 20:
        return tokens
    usual = sorted(t.height for t in tokens)[len(tokens) // 2]
    return [t for t in tokens if not (t.height > 2.2 * usual and t.x1 - t.x0 < t.height)]


class PageText(str):
    """A page's text that still knows where each word stood (`tokens`), for a reader that needs the layout."""

    tokens: list[Any]

    def __new__(cls, tokens: list[Any], *, rows: bool = True):
        """`rows`: a page that is a table -- its rows are levelled and the print along its side is left out."""
        tokens = level(_without_side_print(tokens)) if rows else tokens
        page = super().__new__(cls, _tokens_to_lines(tokens))
        page.tokens = tokens
        return page


def _read_tokens(image: Any, *, upright: bool, side: int = 0, read: Any = None, recogniser: str = "", find_side: int = 0) -> list[Any]:
    """The words of a page, placed on its standard (downsized) copy. `side`: read a copy this large instead (a lone "0"
    of a full page is lost at the standard size). `read`: how the engine is asked, when not simply for the whole page. `recogniser`, `find_side`: see ocr.reading_with."""
    from app.agents.document_agent import preprocess as PP
    from app.agents.document_agent.ocr import get_engine, reading_with

    standard = PP.standard(image)
    page = standard if side <= max(standard.size) else PP.fit(image, side) if max(image.size) > side else image
    with reading_with(get_engine(), recogniser, find_side) as engine:
        tokens = read(PP.to_array(page)) if read else engine.read_array(PP.to_array(page), upright=upright)[0]
    ratio = standard.height / page.height
    if ratio != 1:
        for t in tokens:
            t.x0, t.x1, t.y0, t.y1 = t.x0 * ratio, t.x1 * ratio, t.y0 * ratio, t.y1 * ratio
    return tokens


def _confident_level(tokens: list[Any]) -> float:
    """How much clear, level text a read holds: the confidence of the wide (not standing) tokens, summed."""
    return float(sum(float(t.confidence) for t in tokens or []
                     if (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0 and (t.y1 - t.y0) <= 1.5 * (t.x1 - t.x0)
                     and float(t.confidence) >= 0.8))


def _wrong_way(page: Any, tokens: list[Any], min_tokens: int) -> str:
    """Why the first read shows a page that is not upright ("" = upright): "few" confident tokens, "sideways" (most
    boxes standing: a quarter turn), or "upside_down" (the 0/180 line classifier on its widest lines, ~10 ms)."""
    words = [t for t in tokens or [] if str(getattr(t, "text", "")).strip() and (t.x1 - t.x0) > 0 and (t.y1 - t.y0) > 0]
    if len(words) < min_tokens:
        return "few"
    if sum(1 for t in words if (t.y1 - t.y0) > 1.5 * (t.x1 - t.x0)) >= 0.4 * len(words):
        return "sideways"
    try:
        return "upside_down" if _upside_down(page, words) else ""
    except Exception:  # noqa: BLE001 - no evidence: as read
        return ""


def _upside_down(page: Any, words: list[Any]) -> bool:
    """The 0/180 classifier on the widest lines: a clear majority says 180."""
    import numpy as np

    from app.agents.document_agent import preprocess as PP
    from app.agents.document_agent.ocr import get_engine

    rapid = getattr(get_engine(), "_engine", None)
    if rapid is None or not hasattr(rapid, "text_cls"):
        return False
    std = PP.standard(page).convert("RGB")
    wide = sorted([t for t in words if (t.x1 - t.x0) >= 1.5 * (t.y1 - t.y0)], key=lambda t: -(t.x1 - t.x0))[:12]
    crops = [np.ascontiguousarray(np.asarray(std.crop((max(0, int(t.x0)), max(0, int(t.y0)), int(t.x1) + 1,
                                                       int(t.y1) + 1)))[:, :, ::-1]) for t in wide]
    crops = [c for c in crops if c.shape[0] >= 4 and c.shape[1] >= 4]
    if len(crops) < 3:
        return False
    _imgs, results, _ms = rapid.text_cls(crops)
    votes = [str(label) for label, score in results if float(score) >= 0.9]
    return len(votes) >= 3 and sum(1 for v in votes if v == "180") >= 0.6 * len(votes)


def _turn_upright(page: Any, tokens: list[Any], upright: bool, max_angle: float, why: str, recogniser: str = "") -> tuple[list[Any], bool]:
    """A wrong-way page turned, only the turns its evidence allows: standing boxes -> 90 / 270; upside down -> 180;
    too little text -> OSD, else all three. The read with the most confident level text wins (the original competes)."""
    best, best_score, turned = tokens, _confident_level(tokens), False
    if why == "sideways":
        candidates = [page.rotate(a, expand=True, fillcolor="white") for a in (90, 270)]
    elif why == "upside_down":
        candidates = [page.rotate(180, expand=True, fillcolor="white")]
    else:
        osd = orient(page)
        candidates = [osd] if osd is not page else [page.rotate(a, expand=True, fillcolor="white") for a in (90, 180, 270)]
    for candidate in candidates:
        again = _read_tokens(deskew(candidate, max_angle), upright=upright, recogniser=recogniser)
        score = _confident_level(again)
        if score > best_score * 1.15:
            best, best_score, turned = again, score, True
    return best, turned


def iter_scanned_pages(path: str, *, document_type: str, max_pages: int = 2, pages: list[int] | None = None,
                       turn_few: bool = True, worth: Any = None, begun: dict | None = None, find_side: int | None = None):
    """
    PAGE BY PAGE, so the caller can stop as soon as it has what it needs (2026-11-12).

    Yields (page_text, info). With scan_ocr.<TYPE>.osd = fallback the page is read as it is first, and only a read
    with fewer than osd_min_tokens tokens is turned upright by Tesseract OSD and read again (the better of the two
    kept) -- OSD cost ~0.9 s on every already-upright ITR / salary-slip page. A type with no scan_ocr settings is read
    exactly as scanned_text always did (OSD first, the classifier on).

    For a caller that looks for one page among many (2026-12-25): `turn_few`=False leaves a page with hardly any words
    (an ID card, a photo) as it is instead of trying it all ways round (info["wrong_way"] = "few"); `worth` is asked
    after half of the lines, and a page it finds not worth it is given up there (info["part"] = what was read; handed
    back as `begun`, the page is read on from there). `find_side`: instead of the configured one (0 = the full picture).
    """
    cfg = _scan_config(document_type)
    engine, lang = engine_for(document_type)
    upright = bool(cfg.get("upright", False))
    side = int(cfg.get("side", 0) or 0)
    recogniser = str(cfg.get("recogniser") or "")
    find_side = int(cfg.get("find_side", 0) or 0) if find_side is None else find_side
    osd = str(cfg.get("osd", "always")).lower()
    min_tokens = int(cfg.get("osd_min_tokens", 25))
    max_angle = float(cfg.get("deskew_max_angle", 5.0))
    orientation_check = bool(cfg.get("orientation_check", False))
    known = (begun or {}).get("picture")                              # drawn and straightened when the page was begun
    for image in [known[0]] if known else _iter_rasterise(path, max_pages=max_pages, pages=pages, most_side=int(cfg.get("draw_side", 0) or 0)):
        rotated, read = False, image
        try:
            if engine == "tesseract":
                page = orient(image) if osd != "off" else image
                rotated = page is not image
                yield ocr_page(deskew(page), engine=engine, lang=lang), {"engine": engine, "rotated": rotated}
                continue
            page = orient(image) if osd == "always" else image
            rotated = page is not image
            read = known[1] if known else deskew(page, max_angle)
            part: list[dict | None] = [None]

            def in_parts(array: Any) -> list[Any]:
                from app.agents.document_agent.ocr import get_engine

                found, part[0] = get_engine().read_while(array, worth or (lambda texts: True), begun)
                return found

            tokens = _read_tokens(read, upright=upright, side=side, read=in_parts if worth or begun else None, recogniser=recogniser, find_side=find_side)
            if part[0]:
                part[0]["picture"] = (image, read)
                yield PageText([], rows=False), {"engine": engine, "rotated": rotated, "image": None, "part": part[0]}
                continue
            # the words' places are those of the straightened page: cut from the page before it, a tilted page's lines
            # missed their print and an upright slip was taken for an upside-down one (2.2 s)
            looked_at = read if cfg.get("check_straightened") else page
            why = _wrong_way(looked_at, tokens, min_tokens) if orientation_check and not rotated else ""
            if why == "few" and not turn_few:
                yield (PageText(tokens, rows=bool(cfg.get("level_rows", False))),
                       {"engine": engine, "rotated": rotated, "image": read, "wrong_way": why})
                continue
            if why:
                tokens, turned = _turn_upright(page, tokens, upright, max_angle, why, recogniser)
                rotated = rotated or turned
                read = None if turned else read            # the picture no longer matches the tokens' places
            elif osd == "fallback" and len(tokens) < min_tokens:
                turned = orient(image)
                if turned is not image:
                    again = _read_tokens(deskew(turned), upright=upright, recogniser=recogniser)
                    if len(again) > len(tokens):
                        tokens, rotated, read = again, True, None
            # `image`: for a second look at this page (larger_text); never logged or returned
            read = read and (begun or {}).get("large", read)          # as large as it was drawn
            yield PageText(tokens, rows=bool(cfg.get("level_rows", False))), {"engine": engine, "rotated": rotated, "image": read}
        except Exception as exc:  # noqa: BLE001 - one page never costs the others
            logger.warning("OCR failed on a page: %s", exc)
            yield "", {"engine": engine, "rotated": rotated}


def glances(path: str, pages: list[int], *, document_type: str, share: float, enough: Any = None):
    """
    The first lines of each scanned page: enough to know whose slip it is and of which month (2026-12-25).

    Yields (page, its text, `begun`); a page that cannot be drawn or read upright is left out. Hand `begun` to
    iter_scanned_pages and the page is read on from there: nothing is drawn, straightened, searched or read twice.
    Drawing and straightening a page (0.7 s) goes on beside the reading of the page before it. `share` of the lines are
    read, fewer when `enough(texts)` says so.
    """
    from concurrent.futures import ThreadPoolExecutor

    from app.agents.document_agent import preprocess as PP
    from app.agents.document_agent.ocr import get_engine

    cfg = _scan_config(document_type)
    if engine_for(document_type)[0] == "tesseract" or not hasattr(get_engine(), "read_while") or not pages:
        return
    side, max_angle = int(cfg.get("side", 0) or 0), float(cfg.get("deskew_max_angle", 5.0))

    def sized(page: Any) -> tuple[Any, Any]:
        """(the page as drawn, the copy it is read from)"""
        return page, PP.fit(page, side) if side and max(page.size) > side else page

    def picture(n: int) -> tuple[Any, Any] | None:
        image = next(iter(_iter_rasterise(path, max_pages=1, pages=[n], most_side=int(cfg.get("draw_side", 0) or 0))), None)
        if image is None:
            return None
        return sized(deskew(image, max_angle))

    def top_of(page: Any) -> tuple[list[Any], dict | None]:
        part: list[dict | None] = [None]

        def first_lines(array: Any) -> list[Any]:
            found, part[0] = get_engine().read_while(array, enough, None, share)
            return found

        return _read_tokens(page, upright=bool(cfg.get("upright", False)), side=side, read=first_lines,
                            recogniser=str(cfg.get("recogniser") or ""), find_side=int(cfg.get("find_side", 0) or 0)), part[0]

    with ThreadPoolExecutor(1) as beside:
        ahead = beside.submit(picture, pages[0])
        try:
            for k, n in enumerate(pages):
                drawn = ahead
                if k + 1 < len(pages):
                    ahead = beside.submit(picture, pages[k + 1])
                try:
                    read, page = drawn.result() or (None, None)
                    if page is None:
                        continue
                    tokens, begun = top_of(page)
                    if sum(float(t.confidence) >= 0.8 for t in tokens) < 0.6 * max(1, len(tokens)):
                        why = _wrong_way(page, tokens, 8)             # print read this badly may stand on its head
                        turns = {"sideways": (90, 270), "upside_down": (180,)}.get(why, ())
                        lying = read
                        for angle in turns:
                            turned = sized(deskew(lying.rotate(angle, expand=True, fillcolor="white"), max_angle))
                            again, begun_again = top_of(turned[1])
                            if _confident_level(again) > 1.15 * _confident_level(tokens):
                                tokens, begun, (read, page) = again, begun_again, turned
                                if sum(float(t.confidence) >= 0.8 for t in tokens) >= 0.8 * len(tokens):
                                    break                             # it stands upright now
                    if begun:
                        begun.update(picture=(read, page), large=read)
                        yield n, PageText(tokens, rows=bool(cfg.get("level_rows", False))), begun
                except Exception as exc:  # noqa: BLE001 - the page is then read as any other
                    logger.warning("glance at a page failed: %s", type(exc).__name__)
        finally:
            ahead.cancel()


def spaced_again(image: Any, tokens: list[Any], value: str) -> str:
    """
    `value` with the spaces between its words, when the page read lost them ("RAVIKUMARSHAH").

    The letters are sharper on a larger copy but the recogniser then often joins the words; the same line cut from the
    standard copy (one line, about 30 ms) keeps them apart. Only spaces are ever taken from it, never a letter.
    """
    from app.agents.document_agent import preprocess as PP
    from app.agents.document_agent.ocr import get_engine

    def letters(s: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", s.upper())

    want = letters(value)
    token = next((t for t in tokens or [] if want and want in letters(t.text)), None)
    read_line = getattr(get_engine(), "read_line", None)
    if image is None or token is None or read_line is None:
        return value
    page = PP.standard(image)
    # a tight cut: with more of the lines above and below in it the recogniser joined the words or lost letters
    edge = 0.2 * token.height
    box = (max(0, int(token.x0 - 4)), max(0, int(token.y0 - edge)), min(page.width, int(token.x1 + 5)),
           min(page.height, int(token.y1 + edge + 1)))
    again = read_line(PP.to_array(page.crop(box))).upper()
    parts, rest = [], want
    for word in re.findall(r"[A-Z0-9.']+", again):
        w = letters(word)
        if w and rest.startswith(w):
            parts.append(w)
            rest = rest[len(w):]
        elif parts:
            break
    return " ".join(parts) if not rest and len(parts) > len(value.split()) else value


def larger_text(image: Any, side: int, *, upright: bool = True) -> str:
    """The whole page read again at `side` pixels on its long edge -- the standard pass brings every page down to
    preprocess.max_side(), where a small print loses letters and lone zeros (2026-12-23). "" when that is no larger."""
    from app.agents.document_agent import preprocess as PP

    if image is None or min(side, max(image.size)) <= PP.max_side():
        return ""
    return PageText(_read_tokens(image, upright=upright, side=side))


def scanned_text(path: str, *, document_type: str, max_pages: int = 2) -> tuple[list[str], dict[str, Any]]:
    """Page texts of a scan, and how they were produced (engine, pages, orientation)."""
    engine, lang = engine_for(document_type)
    pages, rotated = [], 0
    for image in rasterise(path, max_pages=max_pages):
        upright = orient(image)
        rotated += upright is not image
        upright = deskew(upright)
        try:
            pages.append(ocr_page(upright, engine=engine, lang=lang))
        except Exception as exc:  # noqa: BLE001 - one page never costs the others
            logger.warning("OCR failed on a page: %s", exc)
            pages.append("")
    return pages, {"engine": engine, "lang": lang, "pages": len(pages), "rotated_pages": rotated}


__all__ = ["engine_for", "glances", "is_image", "PageText", "iter_scanned_pages", "larger_text", "ocr_page", "orient", "rasterise", "scanned_text", "spaced_again"]
