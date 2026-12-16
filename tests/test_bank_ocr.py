"""
Phase 3 OCR tests. Synthetic pages only. Most use a scripted fake provider (fast, exact); the 'real' ones run
RapidOCR through the same interface, because PaddleOCR is a large optional install (its tests skip without it).
"""
import importlib.util
import time

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.agents.bank_statement import ocr_pages as OP
from app.agents.bank_statement import ocr_service as S
from app.agents.bank_statement import reading_order as RO
from app.agents.bank_statement.ingest import ingest
from test_bank_preprocess import make_page, png, scanned_pdf, tilted

HAS_PADDLE = importlib.util.find_spec("paddleocr") is not None


class Fake:
    """Returns a scripted list of elements for every page; counts the calls."""

    name = "fake"

    def __init__(self, script=None, fail_on=()):
        self.calls, self.script, self.fail_on = 0, script, set(fail_on)

    def read(self, rgb):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("engine crashed")
        if self.script is not None:
            return self.script
        return [S.Element(f"word{i}", 0.97, 100, 100 + 40 * i, 300, 130 + 40 * i) for i in range(8)]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setenv("BANK_STATEMENT_PROCESSED_DIR", str(tmp_path / "processed"))
    provider = Fake()
    S.reset()
    S._CACHE["fake"] = provider
    monkeypatch.setenv("BANK_STATEMENT_OCR_ENGINE", "fake")
    yield provider
    S.reset()


@pytest.fixture
def real(monkeypatch, tmp_path):
    monkeypatch.setenv("BANK_STATEMENT_PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("BANK_STATEMENT_OCR_ENGINE", "rapidocr")
    S.reset()
    yield
    S.reset()


def text_page(size=26, rows=14) -> Image.Image:
    img = Image.new("RGB", (1240, 1754), "white")
    draw, font = ImageDraw.Draw(img), ImageFont.load_default(size=size)
    for i in range(rows):
        draw.text((90, 90 + i * int(size * 1.8)), f"01/04/2025  UPI/CR/{4000 + i}/SALARY ACME  {1000 + i}.00  {5000 + i}.50",
                  fill="black", font=font)
    return img


def check_blocks(page):
    for b in page["text_blocks"]:
        assert len(b["bounding_box"]) == 4 and all(isinstance(v, float) for v in b["bounding_box"])
        assert 0.0 <= b["confidence"] <= 1.0 and isinstance(b["reading_order"], int)


# ---- real OCR (RapidOCR behind the provider interface) ------------------------------------------------------------
def test_clear_scanned_pdf_is_read(real):
    r = ingest(scanned_pdf([text_page()]), "scan.pdf")
    page = r["pages"][0]
    assert page["extraction_method"] == "OCR" and page["page_number"] == 1
    assert page["ocr_status"] in (OP.SUCCESS, OP.LOW) and page["average_confidence"] > 0.5
    assert "SALARY" in page["extracted_text"].upper() and "4000" in page["extracted_text"]
    check_blocks(page)
    assert r["processing_status"] in ("SUCCESS", "PARTIAL") and r["extraction_summary"]["pages_ocr"] == 1


def test_phone_photo_tilted_is_read_after_phase2(real):
    r = ingest(png(tilted(text_page(), 3.0)), "photo.png")
    page = r["pages"][0]
    assert abs(page["preprocessing"]["applied_skew_correction"] + 3) <= 0.6      # Phase 2 straightened it first
    assert "SALARY" in page["extracted_text"].upper() and page["page_number"] == 1
    check_blocks(page)


def test_low_quality_scan_is_flagged_not_crashed(real):
    blurry = text_page().filter(ImageFilter.GaussianBlur(2.2))
    page = ingest(scanned_pdf([blurry]), "scan.pdf")["pages"][0]
    assert page["ocr_status"] in (OP.SUCCESS, OP.LOW, OP.INSUFFICIENT) and isinstance(page["errors"], list)


def test_very_small_text_never_crashes(real):
    page = ingest(scanned_pdf([text_page(size=7, rows=30)]), "scan.pdf")["pages"][0]
    assert page["ocr_status"] in (OP.SUCCESS, OP.LOW, OP.INSUFFICIENT) and page["extraction_method"] == "OCR"


def test_multipage_scan_keeps_page_numbers(real):
    r = ingest(scanned_pdf([text_page(rows=8), text_page(rows=9), text_page(rows=10)]), "scan.pdf")
    assert [p["page_number"] for p in r["pages"]] == [1, 2, 3]
    assert all(p["extraction_method"] == "OCR" and p["text_blocks"] for p in r["pages"])


# ---- digital pages are never OCR'd; failures stay on their page ---------------------------------------------------
def test_digital_pdf_does_not_run_ocr(fake):
    r = ingest(scanned_pdf(["text", "text"]), "digital.pdf")
    assert fake.calls == 0 and r["processing_status"] == "SUCCESS"
    page = r["pages"][0]
    assert page["extraction_method"] == "DIGITAL_PDF" and page["ocr_status"] == "NOT_REQUIRED"
    assert page["coordinate_space"] == "pdf_points" and page["text_blocks"][0]["bbox"]       # Phase 1 field kept
    assert page["text_blocks"][0]["bounding_box"] == page["text_blocks"][0]["bbox"]
    assert page["text_blocks"][0]["confidence"] is None and page["text_blocks"][0]["reading_order"] == 1


def test_mixed_pdf_ocrs_only_the_scanned_page(fake):
    r = ingest(scanned_pdf(["text", make_page(), "text"]), "mixed.pdf")
    assert fake.calls == 1
    assert [p["extraction_method"] for p in r["pages"]] == ["DIGITAL_PDF", "OCR", "DIGITAL_PDF"]
    assert r["pages"][1]["coordinate_space"] == "processed_image_pixels" and r["pages"][1]["page_size"]
    assert r["extraction_summary"]["pages_digital"] == 2 and r["extraction_summary"]["pages_ocr"] == 1


def test_one_failed_page_does_not_stop_the_document(fake):
    fake.fail_on = {2}
    r = ingest(scanned_pdf([make_page(), make_page(), make_page()]), "scan.pdf")
    statuses = [p["ocr_status"] for p in r["pages"]]
    assert statuses[1] == OP.FAILED and statuses[0] != OP.FAILED and statuses[2] != OP.FAILED
    assert r["pages"][1]["errors"] == ["OCR failed (RuntimeError)."]
    assert r["pages"][0]["text_blocks"] and r["pages"][2]["text_blocks"] and r["processing_status"] == "PARTIAL"


def test_blank_page_is_not_sent_to_ocr(fake):
    r = ingest(scanned_pdf([Image.new("RGB", (1240, 1754), "white")]), "blank.pdf")
    assert r["pages"][0]["ocr_status"] == OP.BLANK and fake.calls == 0


def test_corrupted_image_is_reported(fake):
    data = png(make_page())
    r = ingest(data[: len(data) // 2], "broken.png")
    assert r["processing_status"] == "FAILED" and r["errors"][0]["code"] == "CORRUPT_IMAGE"


def test_ocr_can_be_switched_off(fake):
    r = ingest(scanned_pdf([make_page()]), "scan.pdf", ocr=False)
    assert fake.calls == 0 and r["processing_status"] == "OCR_REQUIRED" and r["pages"][0]["ocr_status"] == "NOT_PERFORMED"


# ---- the engine behind the interface -------------------------------------------------------------------------------
def test_model_initialisation_failure_is_reported_per_page(monkeypatch, tmp_path):
    monkeypatch.setenv("BANK_STATEMENT_PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("BANK_STATEMENT_OCR_ENGINE", "paddleocr")
    S.reset()

    def boom(self, cfg):
        raise S.OcrUnavailable("PaddleOCR could not be initialised (RuntimeError).")

    monkeypatch.setattr(S.PaddleProvider, "__init__", boom)
    r = ingest(scanned_pdf([make_page(), make_page()]), "scan.pdf")
    assert r["processing_status"] == "FAILED"
    assert all(p["ocr_status"] == OP.FAILED and "could not be initialised" in p["errors"][0] for p in r["pages"])
    S.reset()


def test_provider_is_built_once_and_reused(monkeypatch):
    built = []

    class Counting(Fake):
        def __init__(self, cfg):
            super().__init__()
            built.append(1)

    S.reset()
    monkeypatch.setitem(S._PROVIDERS, "counting", Counting)
    cfg = {"engine": "counting"}
    assert S.get_provider(cfg) is S.get_provider(cfg) and len(built) == 1
    S.reset()


def test_a_slow_page_times_out(monkeypatch, tmp_path):
    monkeypatch.setenv("BANK_STATEMENT_PROCESSED_DIR", str(tmp_path / "processed"))

    class Slow(Fake):
        def read(self, rgb):
            time.sleep(0.6)
            return []

    S.reset()
    S._CACHE["slow"] = Slow()
    monkeypatch.setattr(OP, "settings", lambda: {**OP._file_settings(), "engine": "slow", "timeout_seconds": 0.1})
    page = ingest(scanned_pdf([make_page()]), "scan.pdf")["pages"][0]
    assert page["ocr_status"] == OP.FAILED and "did not finish" in page["errors"][0]
    time.sleep(0.6)
    S.reset()


def test_text_is_returned_exactly_as_read(fake):
    fake.script = [S.Element("O0I1S5 1,000.50", 0.41, 10, 10, 300, 40), S.Element("1.000,50", 0.62, 320, 10, 500, 40)]
    page = ingest(scanned_pdf([make_page()]), "scan.pdf")["pages"][0]
    assert [b["text"] for b in page["text_blocks"]] == ["O0I1S5 1,000.50", "1.000,50"]
    assert [b["confidence"] for b in page["text_blocks"]] == [0.41, 0.62]
    assert page["ocr_status"] == OP.INSUFFICIENT                       # few elements: flagged, text kept


def test_low_confidence_page_is_flagged_not_dropped(fake):
    fake.script = [S.Element(f"w{i}", 0.5, 50, 50 + 40 * i, 200, 80 + 40 * i) for i in range(10)]
    page = ingest(scanned_pdf([make_page()]), "scan.pdf")["pages"][0]
    assert page["ocr_status"] == OP.LOW and len(page["text_blocks"]) == 10 and "review" in page["warnings"][-1]


# ---- reading order ------------------------------------------------------------------------------------------------
def test_reading_order_keeps_columns_separate_and_lines_together():
    e = S.Element
    elements = [e("1,000.00", 0.9, 700, 102, 800, 128), e("01/04/2025", 0.9, 50, 100, 180, 130),
                e("SALARY", 0.9, 250, 101, 400, 129), e("02/04/2025", 0.9, 50, 160, 180, 190),
                e("Footer", 0.9, 50, 900, 150, 930)]
    blocks = RO.arrange(elements)
    assert [b["text"] for b in blocks] == ["01/04/2025", "SALARY", "1,000.00", "02/04/2025", "Footer"]
    assert [b["line_number"] for b in blocks] == [1, 1, 1, 2, 3]
    assert blocks[-1]["block_number"] > blocks[0]["block_number"]            # a big gap: another block
    assert [b["reading_order"] for b in blocks] == [1, 2, 3, 4, 5]
    assert RO.page_text(blocks).split("\n")[0] == "01/04/2025\tSALARY\t1,000.00"   # columns not merged into prose


@pytest.mark.skipif(not HAS_PADDLE, reason="PaddleOCR is an optional large install")
def test_paddleocr_reads_a_clear_page(monkeypatch, tmp_path):
    monkeypatch.setenv("BANK_STATEMENT_PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setenv("BANK_STATEMENT_OCR_ENGINE", "paddleocr")
    S.reset()
    try:
        S.get_provider(OP.settings())
    except S.OcrUnavailable:
        pytest.skip("PaddleOCR is installed but its models are not available (first use downloads them)")
    page = ingest(scanned_pdf([text_page()]), "scan.pdf")["pages"][0]
    assert page["text_blocks"] and "SALARY" in page["extracted_text"].upper()
    check_blocks(page)
