"""
IDENTITY-DOCUMENT PDF PAGES: native text first, then the smallest image that holds the card (2026-11-27 audit).

LICENCE: this module uses pypdfium2 (PDFium, Apache-2.0 / BSD-3) only. It replaces the identity path's use of
PyMuPDF (AGPL) and of the poppler subprocess (pdf2image). PyMuPDF elsewhere in the repo is untouched -- see
docs/ocr/OCR_CONFIGURATION.md for the list and the licensing decision the owner has to make.

What a page becomes, cheapest first:
  1. TEXT LAYER   the page's own words as line tokens (milliseconds), when the layer is USABLE: enough
                  alphanumeric words, no replacement characters, mostly printable. Whether it is also COMPLETE
                  for the document is decided by the caller from the extraction (the same rule as before).
  2. ONE PICTURE  a scan / photo saved as a PDF: the picture itself as stored, at its own resolution -- also
                  when it covers only part of the page (a card scanned onto A4), which the earlier 85 %-of-page
                  rule sent to a 300 dpi render of the whole sheet.
  3. RENDER       several pictures, vector art, or a picture placed rotated: the page rendered by PDFium at
                  DOCUMENT_PDF_PAGE_DPI (200) to find where the content is, then ONLY that region rendered again
                  at DOCUMENT_PDF_DPI (300). A card on a white A4 sheet is read at full resolution without
                  rendering 2480 x 3508 pixels of paper.

PDFium is not thread-safe: every call into it holds _LOCK (renders of different pages therefore run one at a
time; each takes tens of milliseconds, against hundreds for the poppler subprocess it replaces).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from app.agents.document_agent.schemas import OCRToken

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()

#: A text layer with fewer alphanumeric words than this is not trusted to describe the page.
NATIVE_MIN_WORDS = 8


def _int_env(name: str, default: int) -> int:
    try:
        return int((os.getenv(name) or "").strip() or default)
    except ValueError:
        return default


def page_dpi() -> int:
    """DOCUMENT_PDF_PAGE_DPI: the whole-page look used to locate the content (default 200)."""
    return max(72, _int_env("DOCUMENT_PDF_PAGE_DPI", 200))


def region_dpi() -> int:
    """DOCUMENT_PDF_DPI: the resolution the located card region is read at (default 300)."""
    return max(72, _int_env("DOCUMENT_PDF_DPI", 300))


def available() -> bool:
    try:
        import pypdfium2  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def open_document(source: bytes | str):
    """A PdfDocument from bytes or a path. Raises on a broken / encrypted file (the caller reports it)."""
    import pypdfium2 as pdfium

    with _LOCK:
        data = source if isinstance(source, (bytes, bytearray)) else open(source, "rb").read()
        return pdfium.PdfDocument(bytes(data))


def page_count(source: bytes | str) -> int:
    """Pages in the PDF, from its index; 0 when it cannot be opened."""
    try:
        with _LOCK:
            doc = open_document(source)
            try:
                return len(doc)
            finally:
                doc.close()
    except Exception:  # noqa: BLE001
        return 0


def text_tokens(doc, index: int, zoom: float) -> list[OCRToken]:
    """The page's text layer as line tokens, in pixel coordinates of a render at `zoom` x 72 dpi."""
    with _LOCK:
        page = doc[index]
        try:
            width, height = page.get_size()
            textpage = page.get_textpage()
            try:
                tokens = []
                for i in range(textpage.count_rects()):
                    left, bottom, right, top = textpage.get_rect(i)
                    text = (textpage.get_text_bounded(left, bottom, right, top) or "").strip()
                    if not text:
                        continue
                    tokens.append(OCRToken(text=" ".join(text.split()), confidence=1.0,
                                           x0=left * zoom, y0=(height - top) * zoom,
                                           x1=right * zoom, y1=(height - bottom) * zoom))
                return tokens
            finally:
                textpage.close()
        finally:
            page.close()


def text_usable(tokens: list[OCRToken]) -> bool:
    """
    Whether a text layer can be trusted to say what is printed (not whether it completes the document):
    enough alphanumeric words, no U+FFFD (a font without a usable Unicode map), and mostly printable text.
    """
    words = [w for t in tokens for w in (t.text or "").split()]
    if sum(1 for w in words if any(ch.isalnum() for ch in w)) < NATIVE_MIN_WORDS:
        return False
    text = "".join(t.text for t in tokens)
    if "�" in text:
        return False
    printable = sum(1 for ch in text if ch.isprintable())
    return printable >= 0.95 * max(1, len(text))


def max_render_pixels() -> int:
    """DOCUMENT_PDF_MAX_PIXELS (default 30 MP; an A4 page at 300 dpi is ~8.7 MP): the most pixels one PDF page or one
    embedded picture is ever turned into."""
    import os

    try:
        return max(1_000_000, int((os.getenv("DOCUMENT_PDF_MAX_PIXELS") or "30000000").strip()))
    except ValueError:
        return 30_000_000


def render(doc, index: int, dpi: int, box: tuple[float, float, float, float] | None = None):
    """The page (or `box` = (x0, y0, x1, y1) in PDF points, top-left origin) as an RGB PIL image."""
    with _LOCK:
        page = doc[index]
        try:
            width, height = page.get_size()
            crop = (0, 0, 0, 0)
            if box is not None:
                x0, y0, x1, y1 = box
                crop = (max(0.0, x0), max(0.0, height - y1), max(0.0, width - x1), max(0.0, y0))
            scale = dpi / 72
            w = max(1.0, width - crop[0] - crop[2])
            h = max(1.0, height - crop[1] - crop[3])
            cap = max_render_pixels()
            if w * h * scale * scale > cap:
                # A PAGE BIGGER THAN ANY DOCUMENT (review 2026-12-02, P0): a 200 x 200-inch MediaBox at 200 dpi is a
                # 40k x 40k bitmap (~4.8 GB) that kills the worker; rendered at the scale that fits the cap instead
                scale = (cap / (w * h)) ** 0.5
            bitmap = page.render(scale=scale, crop=crop)
            return bitmap.to_pil().convert("RGB")
        finally:
            page.close()


def _image_objects(page) -> list[Any]:
    import pypdfium2.raw as pdfium_c

    return list(page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,), max_depth=2))


def page_image(doc, index: int):
    """
    (image, how) for an OCR read of page `index`: the stored picture of a scanned page, or a render of only the
    region that holds content. `how` is one of "embedded_image", "region_render", "page_render".
    """
    from app.agents.document_agent import preprocess

    with _LOCK:
        page = doc[index]
        try:
            width, height = page.get_size()
            rotation = page.get_rotation() % 360
            textpage = page.get_textpage()
            try:
                words = sum(1 for i in range(textpage.count_rects())
                            if (textpage.get_text_bounded(*textpage.get_rect(i)) or "").strip())
            finally:
                textpage.close()
            images = _image_objects(page)
            picture = None
            if len(images) == 1 and words <= 3:
                obj = images[0]
                a, b, c, d, _e, _f = obj.get_matrix().get()
                upright = abs(b) < 1e-6 and abs(c) < 1e-6 and a > 0 and d > 0
                try:
                    px_w, px_h = obj.get_px_size()
                except Exception:  # noqa: BLE001 - size unknown: the capped page render reads it instead
                    px_w = px_h = None
                if px_w is None or px_w * px_h > max_render_pixels():
                    upright = False                  # an embedded bitmap past the cap is never decoded whole
                if upright:
                    picture = obj.get_bitmap(render=False).to_pil().convert("RGB")
                    if rotation:
                        picture = picture.rotate(-rotation, expand=True)
                    if min(picture.size) < 200:
                        picture = None
            bounds = [obj.get_bounds() for obj in images] if images and words <= 3 else []
        finally:
            page.close()

    if picture is not None:
        # a full-page scan (scanner A4) still carries the card somewhere on white paper: cut it out
        box = preprocess.locate_content(picture)
        if box is not None:
            return picture.crop(box), "embedded_image"
        return picture, "embedded_image"

    if bounds and not rotation:
        # several pictures (front and back scanned side by side, a scan in tiles): only their region
        left = min(b[0] for b in bounds); bottom = min(b[1] for b in bounds)
        right = max(b[2] for b in bounds); top = max(b[3] for b in bounds)
        if (right - left) * (top - bottom) < 0.85 * width * height:
            return render(doc, index, region_dpi(), (left, height - top, right, height - bottom)), "region_render"

    # anything else: look at the page at a modest resolution, find the content, read only that at full resolution
    overview = render(doc, index, page_dpi())
    box = preprocess.locate_content(overview)
    if box is None:
        return overview, "page_render"
    if rotation:
        # a /Rotate page renders turned; its region in page space is not the box seen here -- crop the look itself
        return overview.crop(box), "page_render"
    scale = 72 / page_dpi()
    return render(doc, index, region_dpi(), tuple(v * scale for v in box)), "region_render"


__all__ = ["available", "open_document", "page_count", "page_image", "region_dpi", "page_dpi", "render",
           "text_tokens", "text_usable", "NATIVE_MIN_WORDS"]
