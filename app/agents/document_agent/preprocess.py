"""
Image preprocessing for OCR.

Two jobs:

  1. Downscale oversized images. Measured on the sample set, capping the long
     side at 1280px cut the Driving Licence from 5175ms to 2827ms with no
     accuracy loss. ID cards carry little fine detail, so the extra pixels buy
     nothing.

  2. Provide escalation variants. When a first pass extracts poorly, the
     pipeline retries with an upscaled or rotated image rather than giving up.
     This is what makes low-quality and rotated inputs work.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def _int_env(name: str, default: int) -> int:
    """An empty env value counts as unset; int("") would otherwise raise."""
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def max_side() -> int:
    return _int_env("DOCUMENT_OCR_MAX_SIDE", 1280)


def upscale_below() -> int:
    """
    Images smaller than this are upscaled in the STANDARD pass.

    Default 0 (disabled). Measured on the sample set, upscaling a 181x279 PAN
    to 700px made the detector miss text that it read correctly at native
    size. Upscaling therefore belongs in the escalation pass, which only runs
    when the standard pass came back incomplete.
    """
    return _int_env("DOCUMENT_OCR_UPSCALE_BELOW", 0)


def load(image_path: str) -> Image.Image:
    """Open an image, honouring EXIF orientation."""
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def load_stream(stream) -> Image.Image:
    """Open an image from a file-like object, honouring EXIF orientation."""
    img = Image.open(stream)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def fit(img: Image.Image, target: int | None = None) -> Image.Image:
    """Scale the long side to `target`, up or down. Aspect ratio preserved."""
    target = target or max_side()
    longest = max(img.size)
    if longest == target:
        return img
    ratio = target / longest
    return img.resize(
        (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
        Image.LANCZOS,
    )


def standard(img: Image.Image) -> Image.Image:
    """
    The default pass: downscale only.

    Large images come down to max_side, which is pure speed with no measured
    accuracy cost. Small images are left at native resolution.
    """
    longest = max(img.size)
    if longest > max_side():
        return fit(img, max_side())
    if upscale_below() and longest < upscale_below():
        return fit(img, upscale_below())
    return img


def gray_denoise_enabled() -> bool:
    # OFF by default (2026-11-05): on the HELD-OUT set non-local means gave 98.8% field / 94.2% documents -- exactly
    # what the pass without it gives -- for ~0.17 s more per card; the dev gain did not carry over. On: =true.
    return (os.getenv("DOCUMENT_OCR_GRAY_DENOISE") or "false").strip().lower() in {"true", "1", "yes", "on"}


def ocr_ready(img: Image.Image) -> Image.Image:
    """
    The image an OCR pass reads: `standard`, then grayscale + non-local-means denoise.

    MEASURED 2026-11-05 on the synthetic dev set (120 cards, one process per variant, same images), documents fully
    correct: baseline 92.5% | grayscale 93.3% | grayscale + NON-LOCAL MEANS 95.0% (field 98.1 -> 98.6%, PAN 100%) |
    grayscale + bilateral 95.8% BUT it swapped the holder and father names on a real PAN layout
    (tests/document_agent/test_pan_layouts.py f3) -- rejected | CLAHE 92.5% (and p95 22 s). The display / stored
    image stays in colour -- only what the recogniser reads changes. HELD-OUT: no gain (98.8% / 94.2% with and
    without), so OFF by default; on: DOCUMENT_OCR_GRAY_DENOISE=true.
    """
    out = standard(img)
    if not gray_denoise_enabled():
        return out
    try:
        import cv2

        gray = cv2.cvtColor(np.asarray(out.convert("RGB")), cv2.COLOR_RGB2GRAY)
        gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
        return Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
    except Exception:  # noqa: BLE001 - no OpenCV / a bad image: the standard pass, as before
        return out


def enhance(img: Image.Image) -> Image.Image:
    """
    Escalation pass: upscale and raise local contrast.

    Used only when the standard pass produced a poor result, so the cost is
    paid only on hard documents.
    """
    bigger = fit(img, max(max_side(), int(max(img.size) * 1.6)))
    grey = ImageOps.grayscale(bigger)
    equalised = ImageOps.autocontrast(grey, cutoff=1)
    return equalised.convert("RGB")


def local_contrast(img: Image.Image, max_long_side: int = 1600) -> Image.Image:
    """
    Recovery pass for FAINT CAPTIONS (2026-12-02, real voter-card screenshots): the grey "ELECTOR'S NAME" /
    "HUSBAND'S NAME" captions were not detected at all, so the names beside them had no label. Twice the size (at
    most max_long_side) and CLAHE -- local contrast, not global -- made them readable while the values stayed as
    they were. Run only when a known document still misses a required field.
    """
    import cv2

    long_side = max(img.size)
    target = max(long_side, min(2 * long_side, max_long_side))
    bigger = fit(img, target) if target != long_side else img
    grey = np.asarray(ImageOps.grayscale(bigger))
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(grey)
    return Image.fromarray(clahe).convert("RGB")


def rotations(img: Image.Image) -> list[tuple[str, Image.Image]]:
    """Orientation variants, tried only when a document looks unreadable."""
    return [
        ("rotate_270", img.rotate(270, expand=True)),
        ("rotate_90", img.rotate(90, expand=True)),
        ("rotate_180", img.rotate(180, expand=True)),
    ]


# ==========================================================================
# TARGETED TRANSFORMS
# ==========================================================================
#
# One defect, one transform. `enhance` above bundles an upscale, a
# grayscale conversion and a global autocontrast, and applies all three
# whenever the first OCR pass disappoints -- whatever actually went wrong.
# That helps a washed-out photograph and costs detail on a clean one.
#
# These are selected from the quality findings by
# app/agents/document_agent/preprocess_plan.py. None of them is applied
# unless something measured says it is needed, and NONE of them replaces
# the original: every one returns a new image and the caller keeps the
# source.


def deskew(img: Image.Image, degrees: float) -> Image.Image:
    """
    Rotate by a measured angle.

    Small angles only. A large "skew" is not a tilt, it is a page in
    landscape, and rotating by 40 degrees to correct that produces a
    diagonal document nobody can read. The orientation retries handle
    quarter turns.
    """
    if abs(degrees) < 0.2 or abs(degrees) > 25:
        return img
    return img.rotate(
        degrees, expand=True, resample=Image.BICUBIC,
        fillcolor=(255, 255, 255),
    )


def _find_card(img: Image.Image):
    """(tilt degrees folded to -45..45, the card's 4 corners in `img` pixels) from its outline, or None.
    The outline is the largest solid, rectangle-like blob: Otsu both ways, then two fixed "bright" cuts (a pale card
    held in a hand merges with the hand under Otsu)."""
    import cv2

    grey = np.asarray(img.convert("L"))
    scale = min(1.0, 700 / max(grey.shape))
    small = cv2.GaussianBlur(cv2.resize(grey, None, fx=scale, fy=scale) if scale < 1 else grey, (5, 5), 0)
    best = None
    for mode, level in ((cv2.THRESH_BINARY, 0), (cv2.THRESH_BINARY_INV, 0), (cv2.THRESH_BINARY, 150), (cv2.THRESH_BINARY, 170)):
        _, mask = cv2.threshold(small, level, 255, mode + (cv2.THRESH_OTSU if not level else 0))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            rect = cv2.minAreaRect(c)
            w, h = rect[1]
            if 0.08 * small.size <= area <= 0.92 * small.size and w * h and area / (w * h) >= 0.8:
                if best is None or area > best[0]:
                    best = (area, rect)
    if best is None:
        return None
    angle = best[1][2] % 90
    angle = angle - 90 if angle > 45 else angle
    return angle, cv2.boxPoints(best[1]) / scale


def tilt_correct(img: Image.Image, min_degrees: float = 8.0) -> Image.Image:
    """
    Straighten a card photographed at an angle (e.g. 30-60 degrees), which `deskew` refuses (it only does <= 25).

    The angle comes from the card's outline (`_find_card`). Quarter turns are left to the sideways-card step, so the
    angle is folded to the nearest axis: -45..45 degrees. Unchanged when no outline is found or the card is already
    within 8 degrees of straight.
    shortcut: a hand or desk merging with the card can skew the outline's angle; then the retry just fails to help.
    """
    if (os.getenv("DOCUMENT_OCR_TILT") or "on").strip().lower() == "off":
        return img
    try:
        found = _find_card(img)
        if found is None or abs(found[0]) < min_degrees:
            return img
        return img.rotate(found[0], expand=True, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    except Exception:  # noqa: BLE001 - leave the image as it is
        return img


def straighten_card(img: Image.Image, min_degrees: float = 8.0, margin: float = 0.04) -> Image.Image:
    """
    A tilted card turned straight AND cropped out of its background, from the full-resolution upload, so the OCR size
    is spent on the card and not on the hand / desk around it. Unchanged (the same object) when no outline is found
    or the tilt is under `min_degrees`: an upright photo is never touched. Quarter turns are left to orient.upright.
    Off with DOCUMENT_OCR_TILT=off or DOCUMENT_CARD_NORMALISE=off.
    """
    if any((os.getenv(k) or "on").strip().lower() == "off" for k in ("DOCUMENT_OCR_TILT", "DOCUMENT_CARD_NORMALISE")):
        return img
    try:
        found = _find_card(img)
        if found is None or abs(found[0]) < min_degrees:
            return img
        angle, corners = found
        turned = img.rotate(angle, expand=True, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
        # PIL turns counter-clockwise about the centre; the canvas grows, so the centre moves with it
        theta = np.deg2rad(angle)
        d = corners - np.array([img.width / 2, img.height / 2])
        x = d[:, 0] * np.cos(theta) + d[:, 1] * np.sin(theta) + turned.width / 2
        y = -d[:, 0] * np.sin(theta) + d[:, 1] * np.cos(theta) + turned.height / 2
        pad_x, pad_y = margin * (x.max() - x.min()), margin * (y.max() - y.min())
        box = (max(0, int(x.min() - pad_x)), max(0, int(y.min() - pad_y)),
               min(turned.width, int(x.max() + pad_x)), min(turned.height, int(y.max() + pad_y)))
        return turned.crop(box) if box[2] - box[0] > 50 and box[3] - box[1] > 50 else turned
    except Exception:  # noqa: BLE001 - leave the image as it is
        return img


def boost_contrast(img: Image.Image) -> Image.Image:
    """
    Raise LOCAL contrast, leaving the image in colour.

    CLAHE rather than a global autocontrast: a document with a shadow
    across one half has plenty of global range and no local contrast where
    it matters, and stretching the histogram does nothing for it.

    Falls back to a global stretch when OpenCV is unavailable, so this is
    never the reason a document cannot be read.
    """
    try:
        import cv2

        array = np.array(img.convert("RGB"))
        lab = cv2.cvtColor(array, cv2.COLOR_RGB2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        equalised = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8)
        ).apply(lightness)
        merged = cv2.merge((equalised, a_channel, b_channel))
        return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))
    except Exception:
        return ImageOps.autocontrast(img.convert("RGB"), cutoff=1)


def sharpen(img: Image.Image) -> Image.Image:
    """
    An unsharp mask, for a blurred photograph.

    Modest by design. Aggressive sharpening manufactures edges, and a
    manufactured edge is a character the OCR engine reads confidently and
    wrongly -- which is worse than not reading it at all.
    """
    return img.filter(ImageFilter.UnsharpMask(radius=2, percent=140, threshold=3))


def brighten(img: Image.Image) -> Image.Image:
    """Lift a dark photograph without clipping the highlights."""
    return ImageEnhance.Brightness(img).enhance(1.6)


def denoise(img: Image.Image) -> Image.Image:
    """
    A gentle median, for a grainy image.

    Median rather than a blur: it removes speckle while leaving character
    strokes intact, which is the opposite of what a Gaussian does.
    """
    return img.filter(ImageFilter.MedianFilter(size=3))


def upscale(img: Image.Image, factor: float = 2.0) -> Image.Image:
    """
    Enlarge a small image so the detector can find the text.

    Capped, because upscaling past the point of adding real detail costs
    OCR time for nothing.
    """
    target = min(int(max(img.size) * factor), max(max_side() * 2, 2000))
    return fit(img, target)


def locate_enabled() -> bool:
    """DOCUMENT_LOCATE_CARD (default true): crop a card / cards out of a mostly blank page before OCR."""
    return (os.getenv("DOCUMENT_LOCATE_CARD") or "true").strip().lower() not in {"false", "0", "no", "off"}


#: The located content must fill at most this share of the page; above it the page IS the document.
LOCATE_MAX_AREA = 0.6
#: ...and at least this share (below it, what was found is a speck, a stamp or a page number, not a card).
LOCATE_MIN_AREA = 0.01


def locate_content(img: Image.Image) -> tuple[int, int, int, int] | None:
    """
    THE CARD ON THE SHEET (2026-11-27 audit): the box (x0, y0, x1, y1) around everything printed on a
    mostly-blank page -- a card scanned or photocopied onto A4, front and back side by side -- or None.

    Deterministic, OpenCV only: the page is downscaled to ~1000 px, ink is separated from paper by Otsu, ink
    blobs are closed into regions, regions smaller than a speck (toner noise, a page number) are dropped, and
    the box is the union of what is left plus a margin. None -- READ THE WHOLE PAGE, as before -- when:
      - OpenCV is missing or the page is not mostly paper (a phone photo on a desk fills the frame),
      - the content fills more than LOCATE_MAX_AREA of the page (the page is the document), or
      - it fills less than LOCATE_MIN_AREA (nothing card-sized was found).
    Several cards on one sheet give one box around all of them: nothing is ever cut away from a card.
    """
    if not locate_enabled():
        return None
    try:
        import cv2
    except Exception:  # noqa: BLE001
        return None
    try:
        rgb = np.asarray(img.convert("RGB"))
        height, width = rgb.shape[:2]
        scale = min(1.0, 1000 / max(height, width))
        small = cv2.resize(rgb, (max(1, int(width * scale)), max(1, int(height * scale))),
                           interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        # mostly paper: the bright mode must cover at least half the page
        if float((grey > 200).mean()) < 0.5:
            return None
        _, ink = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, small.shape[1] // 40),) * 2)
        regions = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel)
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(regions, 8)
        page_area = small.shape[0] * small.shape[1]
        keep = [stats[i] for i in range(1, count) if stats[i][cv2.CC_STAT_AREA] >= 0.002 * page_area]
        if not keep:
            return None
        x0 = min(s[cv2.CC_STAT_LEFT] for s in keep)
        y0 = min(s[cv2.CC_STAT_TOP] for s in keep)
        x1 = max(s[cv2.CC_STAT_LEFT] + s[cv2.CC_STAT_WIDTH] for s in keep)
        y1 = max(s[cv2.CC_STAT_TOP] + s[cv2.CC_STAT_HEIGHT] for s in keep)
        share = (x1 - x0) * (y1 - y0) / page_area
        if not LOCATE_MIN_AREA <= share <= LOCATE_MAX_AREA:
            return None
        margin = int(0.02 * max(small.shape[:2]))
        x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
        x1, y1 = min(small.shape[1], x1 + margin), min(small.shape[0], y1 + margin)
        return (int(x0 / scale), int(y0 / scale), min(width, int(x1 / scale)), min(height, int(y1 / scale)))
    except Exception:  # noqa: BLE001 - any doubt: the whole page, as before
        return None


def to_array(img: Image.Image) -> np.ndarray:
    """
    Convert to the BGR channel order OpenCV-based engines expect.

    RapidOCR reads files with cv2, which yields BGR. Passing PIL's RGB array
    silently swaps red and blue and measurably degrades recognition -- it
    turned "INCOME TAX DEPARTMENT" into "INOOMETAXDEPARTMENT" and broke
    classification on a low-resolution sample.
    """
    return np.array(img)[:, :, ::-1].copy()


__all__ = [
    "load", "load_stream", "fit", "standard", "enhance", "rotations", "to_array",
    "max_side", "upscale_below",
    # Targeted transforms, selected from quality findings.
    "boost_contrast", "brighten", "denoise", "deskew", "sharpen", "upscale",
]

def flatten(img):
    """
    PERSPECTIVE CORRECTION: a document photographed at an angle on a desk, warped
    flat. The document is the largest four-cornered outline covering at least a
    quarter of the frame; with none found, the image is returned UNCHANGED (the
    pipeline then skips this variant at no OCR cost). OpenCV only.
    """
    try:
        import cv2
        import numpy as np
        from PIL import Image

        rgb = np.asarray(img.convert("RGB"))
        scale = 1000 / max(rgb.shape[:2])
        small = cv2.resize(rgb, None, fx=scale, fy=scale) if scale < 1 else rgb
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        edges = cv2.dilate(cv2.Canny(grey, 50, 150), np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area = small.shape[0] * small.shape[1]
        quad = None
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(approx) == 4 and cv2.contourArea(approx) >= 0.25 * area:
                quad = approx.reshape(4, 2).astype("float32") / (scale if scale < 1 else 1)
                break
        if quad is None:
            return img
        s, d = quad.sum(axis=1), np.diff(quad, axis=1).ravel()
        tl, br, tr, bl = quad[np.argmin(s)], quad[np.argmax(s)], quad[np.argmin(d)], quad[np.argmax(d)]
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if width < 200 or height < 120:
            return img
        # an outline already filling the frame is not a perspective problem
        if width * height >= 0.92 * rgb.shape[0] * rgb.shape[1]:
            return img
        target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
        matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype="float32"), target)
        return Image.fromarray(cv2.warpPerspective(rgb, matrix, (width, height)))
    except Exception:  # noqa: BLE001 - no OpenCV / odd image: unchanged
        return img
