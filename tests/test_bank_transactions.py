"""
Phase 6 tests: synthetic statements laid out with real positions. `digital` pages carry word boxes (as PyMuPDF gives them);
`ocr` pages carry one box per printed line (as the OCR layer gives them), split into words by character position.
"""
import pymupdf
import pytest

from app.agents.bank_statement.ingest import ingest
from app.agents.bank_statement.transactions.extract import extract_transactions

CW, LH = 6.0, 14.0
COLS = [40, 140, 330, 410, 490]


def _words(x, text, y):
    out = []
    for w in str(text).split():
        out.append([x, y, x + len(w) * CW, y + 10, w])
        x += (len(w) + 1) * CW
    return out


def digital(n, header, rows, cols=COLS, top=100, extra=()):
    """rows: list of rows; a row is a list of cells; a cell is a str or a list of lines (multi-line narration)."""
    words, y = [], top
    if header:
        for x, c in zip(cols, header):
            words += _words(x, c, y)
        y += LH * 1.5
    for row in rows:
        height = max(len(c) if isinstance(c, list) else 1 for c in row)
        for x, c in zip(cols, row):
            for k, line in enumerate(c if isinstance(c, list) else [c]):
                if line:
                    words += _words(x, line, y + k * LH)
        y += LH * height + 4
    for line in extra:
        words += _words(cols[0], line, y + 10)
        y += LH
    return {"page_number": n, "extraction_method": "DIGITAL_PDF", "extracted_text": "", "text_blocks": [], "_words": words,
            "ocr_status": "NOT_REQUIRED"}


def ocr(n, lines, conf=0.95):
    blocks = [{"text": t, "confidence": conf, "line_number": i + 1, "bounding_box": [10.0, 100.0 + i * LH * 1.5, 10.0 + len(t) * CW, 110.0 + i * LH * 1.5]}
              for i, t in enumerate(lines)]
    return {"page_number": n, "extraction_method": "OCR", "extracted_text": "\n".join(lines), "text_blocks": blocks,
            "average_confidence": conf, "ocr_status": "SUCCESS"}


def fixed(cells, widths=(12, 28, 12, 12, 12)):
    return "".join(str(c).ljust(w) for c, w in zip(cells, widths)).rstrip()


def tx(pages):
    return extract_transactions(pages if isinstance(pages, list) else [pages])


HDR_A = ["Date", "Particulars", "Withdrawal", "Deposit", "Balance"]
ROWS_A = [["01-12-2026", "UPI PAYMENT TO SHOP", "500.00", "", "14,500.00"], ["02-12-2026", "SALARY ACME", "", "25,000.00", "39,500.00"],
          ["03-12-2026", "ATM WDL", "1,000.00", "", "38,500.00"]]


def test_separate_debit_and_credit_columns():
    r = tx(digital(1, HDR_A, ROWS_A))
    t = r["transactions"]
    assert [(x["transaction_date"], x["debit_amount"], x["credit_amount"], x["balance"]) for x in t] == [
        ("2026-12-01", 500.0, 0.0, 14500.0), ("2026-12-02", 0.0, 25000.0, 39500.0), ("2026-12-03", 1000.0, 0.0, 38500.0)]
    assert t[0]["description"] == "UPI PAYMENT TO SHOP" and t[0]["validation_status"] == "VALID" and t[0]["confidence"] >= 0.9
    assert t[0]["balance_type"] == "UNKNOWN" and t[0]["currency"] == "INR" and t[0]["page_number"] == 1 and t[0]["bounding_box"]
    s = r["transaction_summary"]
    assert (s["total_transactions"], s["total_debits"], s["total_credits"], s["first_transaction_date"], s["last_transaction_date"]) == (3, 1500.0, 25000.0, "2026-12-01", "2026-12-03")
    assert t[0]["raw_row"]["debit_amount"] == "500.00" and t[0]["source_text"].startswith("01-12-2026")


def test_single_amount_column_with_dr_cr_column():
    r = tx(digital(1, ["Date", "Description", "Amount", "DR/CR", "Balance"],
                   [["01-12-2026", "UPI PAYMENT", "500.00", "DR", "14,500.00"], ["02-12-2026", "SALARY", "25,000.00", "CR", "39,500.00"]]))
    a, b = r["transactions"]
    assert (a["debit_amount"], a["credit_amount"]) == (500.0, 0.0) and (b["debit_amount"], b["credit_amount"]) == (0.0, 25000.0)
    assert a["unresolved_amount"] is None and a["validation_status"] == "VALID"


def test_positive_and_negative_amounts():
    r = tx(digital(1, ["Date", "Description", "Amount", "Balance"], [["01-12-2026", "POS", "-500.00", "14,500.00"], ["02-12-2026", "SALARY", "+25,000.00", "39,500.00"],
                                                                      ["03-12-2026", "REFUND", "300.00", "39,800.00"]], cols=[40, 140, 330, 430]))
    a, b, c = r["transactions"]
    assert a["debit_amount"] == 500.0 and b["credit_amount"] == 25000.0
    assert c["credit_amount"] == 300.0 and any("positive" in w for w in c["warnings"])        # signed table: unsigned = positive


def test_dr_cr_suffix_and_prefix():
    suf = tx(digital(1, ["Date", "Description", "Amount", "Balance"], [["01-12-2026", "POS", "500.00 DR", "15,500.00 CR"], ["02-12-2026", "SAL", "25000.00 CR", "40,500.00 CR"]], cols=[40, 140, 330, 430]))
    a, b = suf["transactions"]
    assert a["debit_amount"] == 500.0 and b["credit_amount"] == 25000.0 and a["balance_type"] == "CR" and a["balance"] == 15500.0
    pre = tx(digital(1, ["Date", "Description", "Amount", "Balance"], [["01-12-2026", "POS", "DR 500.00", "15,500.00"], ["02-12-2026", "SAL", "CR 25000.00", "40,500.00"]], cols=[40, 140, 330, 430]))
    assert pre["transactions"][0]["debit_amount"] == 500.0 and pre["transactions"][1]["credit_amount"] == 25000.0


def test_different_date_formats_become_iso():
    dates = ["01/12/2026", "02.12.2026", "03-Dec-2026", "04 Dec 2026", "2026-12-05"]
    r = tx(digital(1, HDR_A, [[d, "X", "10.00", "", "90.00"] for d in dates]))
    assert [t["transaction_date"] for t in r["transactions"]] == ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05"]


def test_multi_line_narration_is_one_transaction():
    r = tx(digital(1, HDR_A, [["01-12-2026", ["UPI PAYMENT TO", "MERCHANT NAME REF 123456"], "500.00", "", "15,500.00"], ["02-12-2026", "SALARY", "", "100.00", "15,600.00"]]))
    t = r["transactions"]
    assert len(t) == 2 and t[0]["description"] == "UPI PAYMENT TO MERCHANT NAME REF 123456" and t[0]["debit_amount"] == 500.0


def test_amount_printed_on_the_continuation_line():
    r = tx(digital(1, HDR_A, [["01-12-2026", ["NEFT TO", "RENT"], ["", "500.00"], "", ["", "15,500.00"]], ["02-12-2026", "SAL", "", "10.00", "15,510.00"]]))
    assert r["transactions"][0]["debit_amount"] == 500.0 and r["transactions"][0]["balance"] == 15500.0


def test_multi_page_with_repeated_headers_keeps_order_and_pages():
    p1 = digital(1, HDR_A, ROWS_A[:2], extra=["Page 1 of 2"])
    p2 = digital(2, HDR_A, [ROWS_A[2], ["04-12-2026", "CHQ 123", "10.00", "", "38,490.00"]])
    r = tx([p1, p2])
    t = r["transactions"]
    assert [x["transaction_date"] for x in t] == ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    assert [x["page_number"] for x in t] == [1, 1, 2, 2] and len(t) == 4                  # headers and "Page 1 of 2" are no rows
    assert [x["sequence"] for x in t] == [1, 2, 3, 4] and "Page" not in t[1]["description"]


def test_narration_continuing_on_the_next_page_is_not_lost_or_split():
    p1 = digital(1, HDR_A, [ROWS_A[0], ["02-12-2026", ["UPI PAYMENT TO"], "700.00", "", "13,800.00"]])
    p2 = digital(2, HDR_A, [[ "", ["MERCHANT NAME REF 99"], "", "", ""], ["03-12-2026", "SAL", "", "20.00", "13,820.00"]])
    t = tx([p1, p2])["transactions"]
    assert len(t) == 3 and t[1]["description"] == "UPI PAYMENT TO MERCHANT NAME REF 99" and any("continues on page 2" in w for w in t[1]["warnings"])


def test_pages_without_headers_reuse_the_previous_layout():
    t = tx([digital(1, HDR_A, ROWS_A[:2]), digital(2, None, [ROWS_A[2]], top=60)])
    assert len(t["transactions"]) == 3 and t["transactions"][2]["extraction_method"].endswith("CARRIED")


def _chain_rows():
    bal, rows = 10000.0, []
    for i, (kind, amt) in enumerate([("d", 500), ("c", 2000), ("d", 250), ("c", 100), ("d", 75), ("c", 1200), ("d", 300)], start=1):
        bal += amt if kind == "c" else -amt
        rows.append([f"{i:02d}-12-2026", f"UPI PAYMENT {i}", f"{amt}.00" if kind == "d" else "", f"{amt}.00" if kind == "c" else "", f"{bal:,.2f}"])
    return rows


def test_statement_without_headers_infers_columns_from_the_balance_pattern():
    t = tx(digital(1, None, _chain_rows()))["transactions"]
    assert len(t) == 7 and t[0]["extraction_method"].endswith("INFERRED")
    assert (t[0]["debit_amount"], t[0]["credit_amount"], t[1]["credit_amount"], t[1]["debit_amount"]) == (500.0, 0.0, 2000.0, 0.0)
    assert t[0]["balance"] == 9500.0 and t[0]["confidence"] < 0.8 and t[0]["validation_status"] == "NEEDS_REVIEW"   # inferred: reviewed


def test_headerless_columns_that_cannot_be_told_apart_are_flagged_not_guessed():
    rows = _chain_rows()
    for r in rows:
        r[4] = "10,000.00"                                  # balances that explain nothing
    t = tx(digital(1, None, rows))["transactions"]
    assert t and all(x["debit_amount"] is None and x["credit_amount"] is None and x["unresolved_amount"] is not None for x in t)
    assert all(x["validation_status"] == "NEEDS_REVIEW" for x in t)


def test_missing_balance_and_missing_description():
    r = tx(digital(1, HDR_A, [["01-12-2026", "POS", "500.00", "", ""], ["02-12-2026", "", "", "10.00", "20.00"]]))
    a, b = r["transactions"]
    assert a["balance"] is None and a["validation_status"] == "INCOMPLETE" and any("Balance is blank" in w for w in a["warnings"])
    assert b["description"] is None and b["validation_status"] == "INCOMPLETE" and b["credit_amount"] == 10.0


def test_ambiguous_single_amount_is_preserved_and_flagged():
    r = tx(digital(1, ["Date", "Description", "Amount", "Balance"], [["01-12-2026", "POS", "500.00", "14,500.00"], ["02-12-2026", "SAL", "25,000.00", "39,500.00"]], cols=[40, 140, 330, 430]))
    for t in r["transactions"]:
        assert t["debit_amount"] is None and t["credit_amount"] is None and t["unresolved_amount"] in (500.0, 25000.0)
        assert t["validation_status"] == "NEEDS_REVIEW" and any("direction" in w for w in t["warnings"])
    assert r["transaction_summary"]["transactions_with_unresolved_amount"] == 2 and r["transaction_summary"]["total_debits"] == 0


def test_ocr_mistakes_in_amounts_and_dates_are_flagged_not_hidden():
    lines = [fixed(HDR_A), fixed(["0l-12-2026", "UPI PAYMENT", "5O0.00", "", "14,500.00"]), fixed(["02-12-2026", "SALARY", "", "25,000.00", "39,500.00"])]
    a, b = tx(ocr(1, lines))["transactions"]
    assert a["transaction_date"] == "2026-12-01" and a["debit_amount"] == 500.0 and a["validation_status"] == "NEEDS_REVIEW"
    assert sum("corrected" in w for w in a["warnings"]) == 2 and a["extraction_method"].startswith("OCR")
    assert b["validation_status"] == "VALID"


def test_invalid_date_keeps_the_text():
    lines = [fixed(HDR_A), fixed(["31-02-2026", "X", "5.00", "", "10.00"])]
    t = tx(ocr(1, lines))["transactions"][0]
    assert t["transaction_date"] is None and "31-02-2026" in t["source_text"] and t["validation_status"] == "NEEDS_REVIEW"


def test_low_ocr_confidence_lowers_transaction_confidence():
    lines = [fixed(HDR_A), fixed(ROWS_A[0])]
    hi, lo = tx(ocr(1, lines, 0.97))["transactions"][0], tx(ocr(1, lines, 0.5))["transactions"][0]
    assert lo["confidence"] < hi["confidence"] and lo["validation_status"] == "NEEDS_REVIEW" and hi["validation_status"] == "VALID"


def test_duplicate_rows_are_flagged_but_never_dropped():
    same = ["05-12-2026", "ATM WDL", "500.00", "", "9,500.00"]
    t = tx(digital(1, HDR_A, [same, same]))["transactions"]
    assert len(t) == 2 and t[0]["validation_status"] == "VALID" and "POSSIBLE_DUPLICATE" in t[1]["warnings"][-1] and t[1]["validation_status"] == "NEEDS_REVIEW"
    legit = tx(digital(1, HDR_A, [["05-12-2026", "ATM WDL", "500.00", "", "9,500.00"], ["05-12-2026", "ATM WDL", "500.00", "", "9,000.00"]]))["transactions"]
    assert len(legit) == 2 and all(x["validation_status"] == "VALID" for x in legit)


def test_unknown_bank_format_through_configurable_captions(monkeypatch):
    header = ["Posted", "Memo", "Out", "In", "Running"]
    before = tx(digital(1, header, ROWS_A))["transactions"]                              # unknown wording: columns inferred, and reviewed
    assert before and all(x["extraction_method"].endswith("INFERRED") and x["validation_status"] == "NEEDS_REVIEW" for x in before)
    monkeypatch.setenv("BANK_TXN_COLUMN_ALIASES_EXTRA", "transaction_date=posted,description=memo,debit_amount=out,credit_amount=in,balance=running")
    t = tx(digital(1, header, ROWS_A))["transactions"]
    assert len(t) == 3 and t[1]["credit_amount"] == 25000.0 and t[1]["extraction_method"].endswith("HEADER") and t[1]["validation_status"] == "VALID"


def test_opening_balance_and_footer_lines_are_not_transactions():
    rows = [["01-12-2026", "Opening Balance", "", "", "15,000.00"]] + ROWS_A
    r = tx(digital(1, HDR_A, rows, extra=["Closing Balance 38,500.00", "Page 1 of 1"]))
    assert len(r["transactions"]) == 3 and r["transaction_summary"]["non_transaction_rows"][0]["description"] == "Opening Balance"


def test_a_page_without_a_table_gives_no_transactions():
    page = digital(1, None, [], extra=["Account Summary", "Opening Balance 15,000.00", "Statement date 01-12-2026"])
    r = tx(page)
    assert r["transactions"] == [] and r["transaction_summary"]["warnings"]


def test_unread_pages_are_reported():
    scanned = {"page_number": 2, "extraction_method": None, "extracted_text": "", "text_blocks": [], "ocr_status": "NOT_PERFORMED"}
    r = tx([digital(1, HDR_A, ROWS_A), scanned])
    assert len(r["transactions"]) == 3 and any("not read" in w for w in r["transaction_summary"]["warnings"])


def test_ingest_end_to_end_on_a_digital_pdf():
    doc = pymupdf.open()
    pg = doc.new_page()
    for x, c in zip(COLS, HDR_A):
        pg.insert_text((x, 100), c, fontsize=9)
    for i, row in enumerate(ROWS_A):
        for x, c in zip(COLS, row):
            if c:
                pg.insert_text((x, 120 + i * 16), c, fontsize=9)
    data = doc.tobytes()
    r = ingest(data, "s.pdf", ocr=False)
    assert [t["debit_amount"] for t in r["transactions"]] == [500.0, 0.0, 1000.0] and r["transaction_summary"]["total_transactions"] == 3
    assert all("_words" not in p for p in r["pages"])
    assert "transactions" not in ingest(data, "s.pdf", ocr=False, extract_transactions=False)
