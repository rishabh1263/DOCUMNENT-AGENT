import pymupdf

from app.agents.bank_statement.ingest import ingest


def _ingest(*args, **kwargs):
    """Phase 1/2 tests: OCR is Phase 3's concern."""
    return ingest(*args, ocr=False, **kwargs)

TEXT = "Statement of Account 01/04/2025 Opening balance 1000.00 narration " * 10


def _pdf(kinds, **save):
    doc = pymupdf.open()
    for kind in kinds:
        page = doc.new_page()
        if kind == "text":
            page.insert_textbox(pymupdf.Rect(40, 40, 550, 800), TEXT, fontsize=10)
        else:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 600, 800), False)
            pix.set_rect(pix.irect, (200, 200, 200))
            page.insert_image(page.rect, pixmap=pix)
    return doc.tobytes(**save)


def test_digital():
    r = _ingest(_pdf(["text"]), "a.pdf")
    assert (r["processing_status"], r["pdf_type"], r["total_pages"]) == ("SUCCESS", "digital", 1)
    assert r["pages"][0]["extracted_text"] and r["pages"][0]["text_blocks"][0]["bbox"]
    assert r["document_type_detected"] == "UNKNOWN"


def test_scanned():
    r = _ingest(_pdf(["image"]), "a.pdf")
    assert (r["processing_status"], r["pdf_type"]) == ("OCR_REQUIRED", "scanned")


def test_mixed():
    r = _ingest(_pdf(["text", "image"]), "a.pdf")
    assert (r["processing_status"], r["pdf_type"]) == ("OCR_REQUIRED", "mixed")


def test_corrupted():
    assert _ingest(b"%PDF-1.7\n" + b"garbage" * 50, "a.pdf")["errors"][0]["code"] == "CORRUPT_PDF"


def test_empty():
    assert _ingest(b"", "a.pdf")["errors"][0]["code"] == "EMPTY_FILE"


def test_password_protected():
    data = _pdf(["text"], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    assert _ingest(data, "a.pdf")["errors"][0]["code"] == "PDF_ENCRYPTED"


def test_unsupported_format():
    assert _ingest(b"hello", "a.txt")["errors"][0]["code"] == "UNSUPPORTED_FILE_TYPE"


def test_multi_page():
    r = _ingest(_pdf(["text"] * 12), "a.pdf")
    assert r["total_pages"] == 12 and len(r["pages"]) == 12
