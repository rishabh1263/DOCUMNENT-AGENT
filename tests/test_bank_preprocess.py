"""Phase 2 preprocessing tests. Synthetic pages drawn with Pillow; checks are measurements, not OCR."""
import hashlib
import io
import shutil

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.agents.bank_statement import preprocess_pages as PP
from app.agents.bank_statement.ingest import ingest


def _ingest(*args, **kwargs):
    """Phase 1/2 tests: OCR is Phase 3's concern."""
    return ingest(*args, ocr=False, **kwargs)
from app.agents.document_agent import scan_text

W, H = 1240, 1754
HAS_TESSERACT = shutil.which("tesseract") is not None


@pytest.fixture(autouse=True)
def _out_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BANK_STATEMENT_PROCESSED_DIR", str(tmp_path / "processed"))


def make_page(rows: int = 34) -> Image.Image:
    """A white page of statement-like text lines (no ruled border, so no accidental document outline)."""
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    for i in range(rows):
        y = 90 + i * 46
        draw.text((90, y), f"01/04/2025  UPI/CR/{4000 + i}/SALARY ACME  {1000 + i}.00  {5000 + i * 7}.50", fill="black", font=font)
    return img


def ink(img: Image.Image, level: int = 200) -> int:
    return int((np.asarray(img.convert("L")) < level).sum())


def tilted(img: Image.Image, degrees: float) -> Image.Image:
    return img.rotate(degrees, expand=True, fillcolor="white", resample=Image.BICUBIC)


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def scanned_pdf(pages: list) -> bytes:
    """Each item: a PIL image (an image-only page) or the string 'text' (a digital page)."""
    doc = pymupdf.open()
    for item in pages:
        page = doc.new_page()
        if item == "text":
            page.insert_textbox(pymupdf.Rect(40, 40, 550, 800), "Statement of Account 01/04/2025 narration " * 12, fontsize=10)
        else:
            page.insert_image(page.rect, stream=png(item))
    return doc.tobytes()


# 1 + 12: an already-clean, correctly oriented page is left exactly as it is
def test_clean_page_is_not_transformed():
    src = make_page()
    before = src.tobytes()
    out, rep = PP.process_page(src, 1, "doc-clean-0001")
    assert rep["preprocessing_status"] == PP.NOT_REQUIRED
    assert rep["applied_rotation"] == 0 and rep["applied_skew_correction"] == 0.0
    assert rep["image_enhancement_applied"] == [] and not rep["perspective_correction_applied"]
    assert out.tobytes() == before and src.tobytes() == before


# 2, 3, 4: quarter turns
def test_sideways_pages_are_recognised_upright_is_not():
    upright = make_page()
    assert not PP._looks_sideways(upright)
    assert PP._looks_sideways(upright.rotate(90, expand=True))
    assert PP._looks_sideways(upright.rotate(270, expand=True))


def test_sideways_without_tesseract_is_reported_not_guessed():
    if HAS_TESSERACT:
        pytest.skip("Tesseract present: direction is resolved instead")
    out, rep = PP.process_page(make_page().rotate(90, expand=True), 1, "doc-side-0001")
    assert rep["applied_rotation"] == 0 and rep["detected_rotation"] is None
    assert any("sideways" in w for w in rep["warnings"]) and rep["preprocessing_status"] == PP.PARTIAL


@pytest.mark.skipif(not HAS_TESSERACT, reason="direction of a quarter turn needs Tesseract OSD")
@pytest.mark.parametrize("turn", [90, 180, 270])
def test_rotation_is_corrected_with_tesseract(turn):
    out, rep = PP.process_page(make_page().rotate(turn, expand=True), 1, "doc-rot-0001")
    assert rep["applied_rotation"] == (360 - turn) % 360 and not PP._looks_sideways(out)


# 5: slight tilt
@pytest.mark.parametrize("tilt", [-4.0, 2.5, 6.0])
def test_tilt_is_corrected_and_content_kept(tilt):
    src = tilted(make_page(), tilt)
    out, rep = PP.process_page(src, 1, "doc-tilt-0001")
    assert abs(rep["applied_skew_correction"] + tilt) <= 0.6
    assert abs(scan_text.estimate_skew(out)) <= 0.6
    assert ink(out) >= 0.85 * ink(src)                       # nothing cropped away


def test_blank_page_is_not_given_an_arbitrary_tilt():
    assert scan_text.estimate_skew(Image.new("RGB", (W, H), "white")) == 0.0


# 6: phone photo, document seen at an angle on a dark desk
def test_perspective_is_corrected_for_a_photo():
    page = make_page().resize((1000, 1400))
    canvas = np.full((2000, 1600, 3), 70, np.uint8)
    canvas[300:1700, 300:1300] = np.asarray(page)
    src = np.float32([[300, 300], [1300, 300], [1300, 1700], [300, 1700]])
    dst = np.float32([[380, 260], [1230, 330], [1330, 1750], [250, 1660]])
    photo = Image.fromarray(cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(src, dst), (1600, 2000),
                                                borderValue=(70, 70, 70)))
    out, rep = PP.process_page(photo, 1, "doc-persp-0001", photo=True)
    assert rep["document_boundary_detected"] and rep["perspective_correction_applied"]
    assert out.width < photo.width and 0.55 < out.width / out.height < 0.9      # a portrait page, background gone


# 11: a photo with no document outline keeps its original geometry and says so
def test_no_boundary_keeps_the_image():
    src = make_page()
    out, rep = PP.process_page(src, 1, "doc-nobound-01", photo=True)
    assert rep["document_boundary_detected"] is False and not rep["perspective_correction_applied"]
    assert out.size == src.size and any("boundary not found" in w for w in rep["warnings"])
    assert rep["preprocessing_status"] == PP.PARTIAL


# 7: low light
def test_low_light_is_brightened():
    dark = Image.fromarray((np.asarray(make_page()) * 0.2).astype(np.uint8))
    out, rep = PP.process_page(dark, 1, "doc-dark-0001")
    assert rep["image_quality"]["brightness"] < 70
    assert {"brighten", "contrast"} & set(rep["image_enhancement_applied"])
    assert np.asarray(out.convert("L")).mean() > rep["image_quality"]["brightness"]


# 8: blur is flagged and gently sharpened, never rejected
def test_blur_is_sharpened_not_rejected():
    blurred = make_page().filter(ImageFilter.GaussianBlur(4))
    out, rep = PP.process_page(blurred, 1, "doc-blur-0001")
    assert rep["preprocessing_status"] != PP.FAILED and "sharpen" in rep["image_enhancement_applied"]


# 9: scanned multi-page PDF, each page on its own
def test_scanned_multipage_pdf(tmp_path):
    data = scanned_pdf([make_page(), tilted(make_page(), 3), make_page()])
    digest = hashlib.sha256(data).hexdigest()
    r = _ingest(data, "scan.pdf")
    assert r["pdf_type"] == "scanned" and r["total_pages"] == 3
    reports = [p["preprocessing"] for p in r["pages"]]
    assert [x["page_number"] for x in reports] == [1, 2, 3]
    assert all(x["preprocessing_status"] in (PP.SUCCESS, PP.PARTIAL, PP.NOT_REQUIRED) for x in reports)
    assert abs(reports[1]["applied_skew_correction"] + 3) <= 0.6
    for x in reports:
        assert (PP.output_dir() / x["processed_image_reference"]).is_file()
    assert hashlib.sha256(data).hexdigest() == digest        # the upload is untouched


# 10: mixed PDF: the digital page keeps the Phase 1 path
def test_mixed_pdf_only_preprocesses_scanned_pages():
    r = _ingest(scanned_pdf(["text", make_page()]), "mixed.pdf")
    assert r["pdf_type"] == "mixed"
    assert r["pages"][0]["preprocessing"]["preprocessing_status"] == PP.NOT_REQUIRED
    assert r["pages"][0]["preprocessing"]["processed_image_reference"] is None
    assert r["pages"][0]["extracted_text"]                   # Phase 1 output unchanged
    assert r["pages"][1]["preprocessing"]["processed_image_reference"]


def test_digital_pdf_is_never_rendered(monkeypatch):
    monkeypatch.setattr(PP, "render_page", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rendered")))
    r = _ingest(scanned_pdf(["text", "text"]), "digital.pdf")
    assert r["pdf_type"] == "digital"


# failures are per page and clearly reported
def test_one_bad_page_does_not_stop_the_document(monkeypatch):
    real = PP.render_page
    calls = []

    def flaky(page, dpi=None):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(page, dpi)

    monkeypatch.setattr(PP, "render_page", flaky)
    r = _ingest(scanned_pdf([make_page(), make_page(), make_page()]), "scan.pdf")
    statuses = [p["preprocessing"]["preprocessing_status"] for p in r["pages"]]
    assert statuses[1] == PP.FAILED and statuses[0] != PP.FAILED and statuses[2] != PP.FAILED
    assert r["pages"][1]["preprocessing"]["errors"] == ["Preprocessing failed (RuntimeError)."]


# phone photo as an image upload; the uploaded bytes are never modified; opt-out keeps the Phase 1 shape
def test_image_upload_and_opt_out():
    data = png(tilted(make_page(), 2.0))
    digest = hashlib.sha256(data).hexdigest()
    r = _ingest(data, "photo.png")
    assert r["processing_status"] == "OCR_REQUIRED" and r["pages"][0]["preprocessing"]["page_number"] == 1
    assert hashlib.sha256(data).hexdigest() == digest
    assert "preprocessing" not in _ingest(data, "photo.png", preprocess=False)["pages"][0]


def test_cleanup_removes_processed_pages():
    r = _ingest(scanned_pdf([make_page()]), "scan.pdf")
    ref = r["pages"][0]["preprocessing"]["processed_image_reference"]
    assert (PP.output_dir() / ref).is_file()
    PP.cleanup(r["document_id"])
    assert not (PP.output_dir() / ref).exists()
