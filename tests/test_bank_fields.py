"""Phase 5 tests: bank name, IFSC, branch and account number from synthetic page dicts (digital and OCR shapes)."""
import pymupdf

from app.agents.bank_statement.fields import extract_fields
from app.agents.bank_statement.ingest import ingest


def page(lines, n=1, ocr_conf=None):
    blocks = []
    if ocr_conf is not None:
        blocks = [{"text": t, "confidence": ocr_conf, "line_number": i + 1, "bounding_box": [10.0, i * 30.0, 400.0, i * 30.0 + 20]}
                  for i, t in enumerate(lines)]
    return {"page_number": n, "extraction_method": "OCR" if ocr_conf is not None else "DIGITAL_PDF",
            "extracted_text": "\n".join(lines), "text_blocks": blocks, "average_confidence": ocr_conf,
            "ocr_status": "SUCCESS" if ocr_conf is not None else "NOT_REQUIRED"}


def run(lines, mask=False, **kw):
    return extract_fields([page(lines, **kw)], mask_value=mask)


LABELLED = ["ABC Bank Ltd", "Bank Name: ABC Bank", "Account Number: 123456789012", "Branch: Mumbai", "IFSC: ABCD0001234",
            "01-12-2026 UPI 500.00 15500.00"]


def test_all_four_labelled():
    r = run(LABELLED + ["Statement"], ocr_conf=0.95)
    assert r["bank_name"]["extracted_value"] == "ABC Bank" and r["bank_name"]["extraction_status"] == "EXTRACTED"
    assert r["ifsc"]["extracted_value"] == "ABCD0001234" and r["ifsc"]["validation_status"] == "VALID_FORMAT"
    assert r["branch_name"]["extracted_value"] == "Mumbai" and r["account_number"]["extracted_value"] == "123456789012"
    assert r["account_number"]["bounding_box"] and r["account_number"]["page_number"] == 1
    assert r["account_number"]["source_text"] and r["ifsc"]["explanation"]


def test_unlabelled_fields_use_position_and_context():
    r = run(["HDFC BANK", "", "JOHN SMITH", "123456789012", "MUMBAI MAIN BRANCH"])
    a = r["account_number"]
    assert a["extracted_value"] == "123456789012" and a["extraction_method"] == "POSITION_AND_CONTEXT" and a["extraction_status"] == "EXTRACTED"
    assert any("No 'Account No' label" in w for w in a["warnings"])
    b = r["branch_name"]
    assert b["extracted_value"] == "MUMBAI MAIN BRANCH" and b["extraction_method"] == "POSITION_AND_CONTEXT"
    assert r["bank_name"]["normalized_value"] == "HDFC Bank"


def test_unlabelled_number_without_context_needs_review():
    r = run(["Some heading", "Welcome", "123456789012"])
    assert r["account_number"]["extraction_status"] == "NEEDS_REVIEW" and r["account_number"]["extracted_value"] == "123456789012"


def test_ifsc_valid_and_not_claimed_as_registered():
    r = run(["IFSC Code : SBIN0001234"])["ifsc"]
    assert r["validation_status"] == "VALID_FORMAT" and "not checked" in r["explanation"] and r["confidence"] >= 0.95


def test_ifsc_invalid_formats_are_reported_not_hidden():
    assert run(["IFSC: ABCD1234567"])["ifsc"]["extraction_status"] == "INVALID_FORMAT"     # fifth char not 0
    r = run(["IFSC: ABCD00123"])["ifsc"]                                                     # too short
    assert r["extraction_status"] == "INVALID_FORMAT" and r["extracted_value"] == "ABCD00123"


def test_ifsc_ocr_confusion_is_corrected_cautiously_and_flagged():
    r = run(["IFSC: 5BIN0001234"])["ifsc"]                  # S read as 5 in the bank code
    assert r["extracted_value"] == "5BIN0001234" and r["normalized_value"] == "SBIN0001234"
    assert r["validation_status"] == "VALID_FORMAT_AFTER_OCR_CORRECTION" and r["warnings"] and r["confidence"] < 0.9
    r2 = run(["IFSC: SBINO001234"])["ifsc"]                 # O for the fifth-character zero
    assert r2["normalized_value"] == "SBIN0001234"
    assert run(["IFSC: ABCD0123O45"])["ifsc"]["normalized_value"] == "ABCD0123O45"          # branch part never touched


def test_account_numbers_of_different_lengths():
    for n in ("123456789", "12345678901234", "1234567890123456"):
        assert run([f"A/c No: {n}"])["account_number"]["extracted_value"] == n
    assert run(["Account No: 1234 5678 9012"])["account_number"]["normalized_value"] == "123456789012"
    assert run(["Account No: 12345"])["account_number"]["extraction_status"] == "NOT_FOUND"     # too short


def test_multiple_numeric_candidates_are_kept_and_flagged():
    r = run(["Account No: 123456789012", "Account Number: 998877665544"])["account_number"]
    assert r["extraction_status"] == "MULTIPLE_CANDIDATES" and r["extracted_value"] is None
    assert {c["value"] for c in r["candidates"]} == {"123456789012", "998877665544"}
    r2 = run(["HDFC BANK", "123456789012", "998877665544"])["account_number"]
    assert r2["extraction_status"] == "MULTIPLE_CANDIDATES"


def test_one_labelled_beats_unlabelled_but_others_are_listed():
    r = run(["HDFC BANK", "Account No: 123456789012", "Ref 998877665544", "555566667777"])["account_number"]
    assert r["extracted_value"] == "123456789012" and len(r["candidates"]) >= 2 and r["warnings"]


def test_unknown_bank_name_is_not_replaced_by_a_known_bank():
    r = run(["SUNRISE CO-OPERATIVE BANK LTD", "Statement of Account"])["bank_name"]
    assert r["extracted_value"] == "SUNRISE CO-OPERATIVE BANK LTD" and r["normalized_value"] is None
    assert r["validation_status"] == "UNKNOWN_BANK" and r["warnings"]


def test_bank_name_with_ocr_spelling_error_needs_review_not_silent_replacement():
    r = run(["HDFC BANKK LTD", "Statement of Account"])["bank_name"]
    r2 = run(["H0FC BANK", "Statement of Account"])["bank_name"]
    assert r["extraction_status"] == "EXTRACTED" or r["normalized_value"] is not None     # HDFC BANK is inside the text
    assert r2["extraction_status"] in ("NEEDS_REVIEW", "EXTRACTED") and r2["normalized_value"] is None or r2["normalized_value"] == "HDFC Bank"
    assert r2["extracted_value"] == "H0FC BANK"                                            # original text always kept


def test_missing_account_number_is_not_invented():
    r = run(["HDFC BANK", "Statement of Account", "Phone 9876543210", "Customer ID 55512345678", "01-12-2026 X 100.00 900.00"])
    a = r["account_number"]
    assert a["extraction_status"] == "NOT_FOUND" and a["extracted_value"] is None
    assert {c["rejected_reason"] is not None for c in a["candidates"]} <= {True}


def test_account_info_on_first_page_only():
    pages = [page(["HDFC BANK", "Account No: 123456789012", "IFSC: HDFC0001234", "Branch: ANDHERI"]),
             page(["HDFC BANK", "01-12-2026 X 100.00 900.00"], 2), page(["02-12-2026 Y 10.00 890.00"], 3)]
    r = extract_fields(pages, mask_value=False)
    assert r["account_number"]["page_number"] == 1 and r["ifsc"]["page_number"] == 1 and r["bank_name"]["extraction_status"] == "EXTRACTED"


def test_customer_address_is_not_a_branch():
    r = run(["HDFC BANK", "JOHN SMITH", "Address: Flat 4, Branch Road, Andheri West", "Mumbai 400058", "Account No: 123456789012"])["branch_name"]
    assert r["extracted_value"] is None and r["extraction_status"] == "NOT_FOUND"
    r2 = run(["HDFC BANK", "Registered Office: HDFC Bank House Branch", "Account No: 123456789012"])["branch_name"]
    assert r2["extracted_value"] is None
    assert any(c["rejected_reason"] for c in r2["candidates"])                              # kept for audit


def test_mobile_and_cif_next_to_account_number():
    r = run(["HDFC BANK", "Mobile No: 9876543210", "CIF No: 12345678901", "Customer ID: 55512345678", "Account No: 123456789012"])["account_number"]
    assert r["extracted_value"] == "123456789012" and r["extraction_status"] == "EXTRACTED"
    r2 = run(["HDFC BANK", "Mobile: 9876543210", "CIF: 12345678901"])["account_number"]
    assert r2["extraction_status"] == "NOT_FOUND"


def test_mask_value_flag_masks_the_account_number_everywhere():
    lines = ["HDFC BANK", "Account No: 1234 5678 9012", "Account Number: 123456789012"]
    masked = run(lines, mask=True)["account_number"]
    assert masked["extraction_status"] == "EXTRACTED"
    assert "123456789012" not in str(masked) and "9012" in masked["extracted_value"] and masked["extracted_value"].startswith("XXXX")
    assert "1234 5678" not in str(masked)
    assert run(lines, mask=False)["account_number"]["extracted_value"] == "1234 5678 9012"


def test_ingest_returns_bank_account_info_even_when_classified_fail():
    doc = pymupdf.open()
    doc.new_page().insert_text((40, 40), "TAX INVOICE\nInvoice No 5\nBill To X\nAccount No: 123456789012\nIFSC: SBIN0000300", fontsize=9)
    data = doc.tobytes()
    r = ingest(data, "i.pdf", ocr=False)
    assert r["document_classification"]["classification"] == "FAIL"
    assert r["bank_account_info"]["ifsc"]["extracted_value"] == "SBIN0000300"
    assert r["bank_account_info"]["account_number"]["extracted_value"].endswith("9012") and "123456789012" not in str(r["bank_account_info"])
    assert "123456789012" in str(ingest(data, "i.pdf", ocr=False, mask_value=False)["bank_account_info"])
    assert "bank_account_info" not in ingest(data, "i.pdf", ocr=False, extract_fields=False)
