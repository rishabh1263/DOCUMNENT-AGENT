"""
Phase 4 tests: classification of synthetic page dicts (the shape Phases 1-3 return), so no OCR is needed.
The key promise: genuine statements are not rejected because optional fields are missing.
"""
import pymupdf
import pytest

from app.agents.bank_statement import classify_config
from app.agents.bank_statement.classify import classify
from app.agents.bank_statement.ingest import ingest


def rows(n=12, start=15000.0, day0=1):
    """Consistent transaction rows: the balance always moves by the row's amount."""
    out, bal = [], start
    for i in range(n):
        amt = 500.0 + 25 * i
        credit = i % 3 == 0
        bal = bal + amt if credit else bal - amt
        out.append(f"{(day0 + i) % 28 + 1:02d}-12-2026 UPI PAYMENT {i} {amt:.2f} {'CR' if credit else 'DR'} {bal:.2f}")
    return out


HEADER = ["HDFC BANK LIMITED", "Statement of Account", "Account Holder Name : JOHN SMITH", "Account No : 123456789012",
          "IFSC : HDFC0001234", "Branch : ANDHERI WEST", "Opening Balance 15000.00", "Closing Balance 20000.00",
          "Date Narration Withdrawals Deposits Balance"]


def page(lines, n=1, ocr_conf=None):
    blocks = []
    if ocr_conf is not None:
        blocks = [{"text": t, "confidence": ocr_conf, "line_number": i + 1, "bounding_box": [0, i * 20, 500, i * 20 + 15]}
                  for i, t in enumerate(lines)]
    return {"page_number": n, "extraction_method": "OCR" if ocr_conf is not None else "DIGITAL_PDF",
            "extracted_text": "\n".join(lines), "text_blocks": blocks, "average_confidence": ocr_conf,
            "ocr_status": "SUCCESS" if ocr_conf is not None else "NOT_REQUIRED"}


def verdict(lines, **kw):
    return classify([page(lines, **kw)])


def ind(result, name):
    return next(i for i in result["indicators"] if i["indicator_name"] == name)


def test_complete_statement_passes():
    r = verdict(HEADER + rows())
    assert r["classification"] == "PASS" and r["total_score"] >= 80 and r["document_type"] == "BANK_STATEMENT"
    assert ind(r, "bank_name")["detected_value"] == "HDFC Bank" and ind(r, "running_balance")["detection_status"] == "DETECTED"
    assert ind(r, "account_number")["detected_value"] == "XXXXXXXX9012"            # masked, never the full number
    assert "123456789012" not in str(r)
    for i in r["indicators"]:                                                        # every indicator is explained
        assert {"indicator_name", "detected_value", "detection_status", "confidence", "points_awarded",
                "maximum_points", "explanation", "expected_evidence"} <= set(i)
    assert r["recommended_action"].startswith("Proceed")


def test_missing_ifsc_still_passes():
    r = verdict([l for l in HEADER if "IFSC" not in l] + rows())
    assert r["classification"] == "PASS" and ind(r, "ifsc")["points_awarded"] == 0 and "ifsc" in r["missing_indicators"]


def test_missing_branch_still_passes():
    assert verdict([l for l in HEADER if "Branch" not in l] + rows())["classification"] == "PASS"


def test_no_account_holder_label():
    r = verdict([l for l in HEADER if "Holder" not in l] + rows())
    assert r["classification"] == "PASS" and ind(r, "account_holder")["detection_status"] == "NOT_DETECTED"


def test_no_account_number_label_is_only_possible():
    lines = [l for l in HEADER if "Account No" not in l and "Holder" not in l]
    lines.insert(1, "JOHN SMITH")
    lines.insert(2, "123456789012")
    r = verdict(lines + rows())
    a = ind(r, "account_number")
    assert a["detection_status"] == "POSSIBLE" and 0 < a["points_awarded"] < a["maximum_points"]
    assert r["classification"] == "PASS"


def test_unlabelled_example_from_the_spec():
    r = verdict(["HDFC BANK", "JOHN SMITH", "123456789012", "01-12-2026 UPI PAYMENT 500 DR 15500",
                 "02-12-2026 SALARY 25000 CR 40500", "03-12-2026 ATM 1000 DR 39500"])
    assert ind(r, "account_number")["detection_status"] == "POSSIBLE"
    assert ind(r, "bank_name")["detection_status"] == "DETECTED" and r["classification"] != "FAIL"


def test_a_phone_number_is_not_an_account_number():
    r = verdict(["HDFC BANK", "Mobile 9876543210", "Customer ID 55512345678"] + rows())
    assert ind(r, "account_number")["detection_status"] == "NOT_DETECTED"


def test_poor_ocr_confidence_lowers_credit_and_is_flagged():
    good, poor = verdict(HEADER + rows(), ocr_conf=0.95), verdict(HEADER + rows(), ocr_conf=0.4)
    assert good["total_score"] > poor["total_score"] and good["classification"] == "PASS"
    assert ind(poor, "ifsc")["detection_status"] in ("POSSIBLE", "NOT_DETECTED")
    assert "low" in ind(poor, "bank_name")["explanation"].lower()
    assert poor["ocr_confidence"] is None or poor["ocr_confidence"] <= 0.4        # reported apart from the verdict confidence
    assert poor["classification_confidence"] != poor["ocr_confidence"]


def test_three_indicators_missing_still_passes():
    lines = [l for l in HEADER if not any(k in l for k in ("IFSC", "Branch", "Holder", "Opening", "Closing"))]
    r = verdict(lines + rows())
    assert r["classification"] == "PASS" and len(r["missing_indicators"]) >= 3


def test_non_banking_document():
    r = verdict(["Residential rent agreement", "This agreement is made on 01-12-2026 between the landlord and tenant",
                 "Monthly rent Rs 25000 payable by the 5th of each month"])
    assert r["classification"] == "FAIL" and r["document_type"] == "NOT_BANK_STATEMENT" and r["reasons"]


def test_bank_letter_or_advert_is_not_a_statement():
    letter = verdict(["HDFC BANK LIMITED", "Dear Customer,", "We are pleased to inform you that your account 123456789012 has been opened.",
                      "IFSC HDFC0001234", "Yours sincerely", "Branch Manager"])
    advert = verdict(["ICICI BANK", "Exclusive offer! Pre approved personal loan. Apply now", "Low interest rates. Congratulations"])
    assert letter["classification"] == "FAIL" and advert["classification"] == "FAIL"
    assert letter["conflicting_indicators"] and advert["conflicting_indicators"]


def test_invoice_with_bank_details():
    r = verdict(["TAX INVOICE", "Invoice No: 2026/114", "Bill To: ACME TRADERS", "GSTIN 27ABCDE1234F1Z5", "Date 05-12-2026",
                 "Items 1 x Consulting 25000.00", "Pay to: State Bank of India", "Account No: 123456789012", "IFSC: SBIN0000300",
                 "Branch: FORT"])
    assert r["classification"] == "FAIL" and any("Invoice" in c for c in r["conflicting_indicators"])


def test_generic_transaction_table_is_not_a_bank_statement():
    r = verdict(["Expense report", "Date Item Debit Credit Balance"] + rows())
    assert r["classification"] != "PASS"
    assert any("account/statement evidence" in x or "Score" in x for x in r["reasons"])


def test_unknown_bank_is_reported_not_rejected():
    lines = ["SUNRISE CO-OPERATIVE BANK LTD"] + [l for l in HEADER if "HDFC" not in l and "IFSC" not in l] + rows()
    r = verdict(lines)
    b = ind(r, "bank_name")
    assert b["detection_status"] == "POSSIBLE" and "Unrecognised" in b["detected_value"] and r["classification"] == "PASS"


def test_conflicting_evidence_blocks_pass():
    r = verdict(HEADER + rows() + ["TAX INVOICE", "Invoice No 77", "Bill To X"])
    assert r["classification"] == "REVIEW" and r["conflicting_indicators"]
    r2 = verdict(["HDFC BANK", "Statement of Account", "Payslip for the month", "Pay slip"] + rows(2))
    assert r2["classification"] != "PASS"


def test_two_banks_in_the_header_is_a_conflict():
    r = verdict(["HDFC BANK", "ICICI BANK"] + HEADER[1:] + rows())
    assert ind(r, "bank_name")["detection_status"] == "CONFLICT" and r["conflicting_indicators"]


def test_multi_page_statement():
    pages = [page(HEADER + rows(8), 1), page(["HDFC BANK LIMITED", "Date Narration Withdrawals Deposits Balance"] + rows(10, 20000.0, 9), 2),
             page(rows(10, 18000.0, 17), 3)]
    r = classify(pages)
    assert r["classification"] == "PASS"
    assert ind(r, "transaction_rows")["evidence_pages"] == [1, 2, 3]


def test_unread_pages_never_pass_silently():
    scanned = {"page_number": 1, "extraction_method": None, "extracted_text": "", "text_blocks": [], "ocr_status": "NOT_PERFORMED"}
    r = classify([scanned])
    assert r["classification"] == "REVIEW" and "not read" in " ".join(r["reasons"]) and "OCR" in r["recommended_action"]


def test_weights_and_thresholds_come_from_env(monkeypatch):
    nobranch = [l for l in HEADER if "Branch" not in l] + rows()
    assert verdict(nobranch)["total_score"] >= 90
    monkeypatch.setenv("BANK_CLASSIFY_WEIGHTS", "branch:100,bank_name:0,account_number:0,ifsc:0,statement_terms:0,transaction_dates:0,"
                                                "debit_credit:0,running_balance:0,transaction_rows:0,opening_closing_balance:0")
    assert verdict(nobranch)["total_score"] == 0.0 and verdict(HEADER + rows())["total_score"] == 100.0
    monkeypatch.setenv("BANK_CLASSIFY_PASS_THRESHOLD", "99")
    monkeypatch.setenv("BANK_CLASSIFY_WEIGHTS", "")
    assert verdict(nobranch)["classification"] == "REVIEW"


def test_bad_env_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("BANK_CLASSIFY_WEIGHTS", "nonsense")
    monkeypatch.setenv("BANK_CLASSIFY_PASS_THRESHOLD", "abc")
    cfg = classify_config.load()
    assert cfg.weights == classify_config.DEFAULT_WEIGHTS and cfg.pass_threshold == 70


def test_deterministic():
    assert verdict(HEADER + rows()) == verdict(HEADER + rows())


def test_ingest_adds_classification_and_can_switch_it_off(monkeypatch):
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((40, 40), "\n".join(HEADER + rows(8)), fontsize=8)
    data = doc.tobytes()
    r = ingest(data, "s.pdf", ocr=False)
    assert r["document_classification"]["classification"] in ("PASS", "REVIEW") and r["processing_status"] == "SUCCESS"
    assert "document_classification" not in ingest(data, "s.pdf", ocr=False, classify=False)
    monkeypatch.setenv("BANK_CLASSIFY_ENABLED", "false")
    assert "document_classification" not in ingest(data, "s.pdf", ocr=False)
