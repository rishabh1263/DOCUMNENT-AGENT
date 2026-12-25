"""A second, larger look at an ITR whose first read left something open; later pages by their corner. Made-up data."""
from __future__ import annotations

from decimal import Decimal

import pytest

from app.agents.document_agent import scan_text
from app.agents.itr import extract as X, figures as F

ACK = "123456789012345"
GOOD = f"""INDIAN INCOME TAX RETURN ACKNOWLEDGEMENT Assessment Year 2026-27
PAN ABCPK1234F
Name ASHA VERMA
Form Number ITR-3
e-Filing Acknowledgement Number {ACK}
Total Income 1A 7,03,560
Net tax payable 3 50,000
Total tax, interest and Fee payable 5 50,000
Taxes Paid 6 52,000
(+) Tax Payable /(-) Refundable (5-6) 7 (-) 2,000"""
OPEN = GOOD.replace("Taxes Paid 6 52,000", "Taxes Paid 6")
NO_PAN = GOOD.replace("ABCPK1234F", "ABCPK1234)")


def _look(monkeypatch, first: str, larger: list[str]):
    reads = iter(larger)
    monkeypatch.setattr(scan_text, "larger_text", lambda *a, **k: next(reads, ""))
    return X._second_look(X._parse([first], "SCANNED", 1), [first], {first: object()}, 1)


def test_a_complete_first_read_is_never_read_again(monkeypatch):
    monkeypatch.setattr(scan_text, "larger_text", lambda *a, **k: pytest.fail("read again"))
    first = X._parse([GOOD], "SCANNED", 1)
    assert X._second_look(first, [GOOD], {GOOD: object()}, 1) is first


def test_a_larger_read_that_adds_up_is_taken(monkeypatch):
    out = _look(monkeypatch, OPEN, [GOOD])
    assert out.reconciliation == "RECONCILED" and out.taxes_paid == Decimal("52000")


def test_a_larger_read_that_does_not_add_up_is_not_taken(monkeypatch):
    out = _look(monkeypatch, OPEN, [GOOD.replace("52,000", "57,000")] * 2)
    assert out.reconciliation != "RECONCILED"


@pytest.mark.parametrize("other", [("ABCPK1234F", "ABCPK1284F"), (ACK, "923456789012345"), ("2026-27", "2025-26")])
def test_a_larger_read_of_another_return_is_not_taken(monkeypatch, other):
    out = _look(monkeypatch, OPEN, [GOOD.replace(*other)] * 2)
    assert out.pan == "ABCPK1234F" and out.reconciliation != "RECONCILED"


def test_a_new_pan_needs_two_reads_alike(monkeypatch):
    assert _look(monkeypatch, NO_PAN, [GOOD, GOOD.replace("1234F", "1284F")]).pan is None
    assert _look(monkeypatch, NO_PAN, [GOOD, GOOD]).pan == "ABCPK1234F"


def test_the_barcode_line_names_the_pan_only_for_this_return():
    line = f"\nabcpk1234j04{ACK}ffaa01"
    assert X._parse([NO_PAN + line], "SCANNED", 1).pan == "ABCPK1234J"
    assert X._parse([NO_PAN + line.replace(ACK, "9" * 15)], "SCANNED", 1).pan is None
    assert X._parse([NO_PAN.replace("ABCPK1234)", "ABCPK1299)") + line], "SCANNED", 1).pan is None


def test_the_second_look_stands_after_a_further_page_is_read(monkeypatch, tmp_path):
    path, looks = tmp_path / "scan.pdf", []
    path.write_bytes(b"x")
    texts = [OPEN, "Computation of income, a page that says nothing about the return"]
    monkeypatch.setattr(X, "_page_texts", lambda p: ["", ""])
    monkeypatch.setattr(X, "ocr_enabled", lambda: True)
    monkeypatch.setattr(X, "_latest_assessment_year", lambda: "2030-31")
    monkeypatch.setattr(X, "_pages_worth_reading", lambda *a: [1])
    monkeypatch.setattr(X, "max_ocr_pages", lambda: 3)
    monkeypatch.setattr(scan_text, "iter_scanned_pages", lambda p, *, document_type, max_pages=2, pages=None: iter(
        [(texts[i], {"image": object()}) for i in (pages or range(2))]))
    monkeypatch.setattr(scan_text, "larger_text", lambda *a, **k: looks.append(1) or GOOD)
    out = X.extract_itr(str(path))
    assert out.reconciliation == "RECONCILED" and out.taxes_paid == Decimal("52000") and len(looks) == 1


def test_the_verifiers_pan_is_never_the_returns():
    other = "\nand verified by RAVI KUMAR having PAN ZZZPK9999Z on 10-Jul-2026"
    assert X._parse([NO_PAN + other], "SCANNED", 1).pan is None
    assert X._parse([GOOD + other], "SCANNED", 1).pan == "ABCPK1234F"
    assert X._parse([NO_PAN + other + f"\nabcpk1234j04{ACK}ffaa01"], "SCANNED", 1).pan == "ABCPK1234J"


def test_a_pan_row_and_barcode_that_disagree_are_not_guessed():
    assert X._parse([GOOD + f"\nabcpk1284f04{ACK}ffaa01"], "SCANNED", 1).pan is None


@pytest.mark.parametrize("line, section", [
    ("Filed u/s 139(1)-Onorbefore duedate e-FilingAcknowledgementNumber 1", "139(1)-On or before due date"),
    ("Filed w/s 139(4)-After due date e-Fling Acknowledgement Number 1", "139(4)-After due date"),
    ("Filed u/s 139(8A)-Updated Return e-Filing Acknowledgement Number 1", "139(8A)-Updated Return")])
def test_status_and_section_come_from_their_own_line(line, section):
    out = X._parse([GOOD + "\nStatus Individual Form Number TR-3\n" + line + "\nCurrent Year businessloss,if any 1 0"],
                   "SCANNED", 1)
    assert (out.status_of_taxpayer, out.filed_under_section) == ("Individual", section)
    assert out.current_year_business_loss == Decimal(0)


def test_misread_status_and_section_words_are_the_forms_own():
    read = F.inline_header("Status Indlvidual Form Nunber ITR-1\nFiled u/s 139-On or before due dat e-Filing Acknowledgement Number 1")
    assert read == {"status_of_taxpayer": "Individual", "filed_under_section": "139(1)-On or before due date"}
    assert F.inline_header("Status Limited Liability Partnership Form Number ITR-5")["status_of_taxpayer"] == \
        "Limited Liability Partnership"


def test_the_filing_date_is_in_the_acknowledgement_number():
    from datetime import date

    assert X._date_in_acknowledgement("123456789150925") == date(2025, 9, 15)
    assert X._date_in_acknowledgement("123456789459925") is None and X._date_in_acknowledgement("150925") is None


def test_i_and_l_are_one_letter_and_a_round_letter_is_zero():
    read = F.read_figures("Net amount payable 7 1,20,000\nTaxpald u/s140B 8 1,20,000\nTax due(7-8) 9 D", scan=True)
    assert [read[f][0] for f in ("total_tax_and_interest_payable", "taxes_paid", "tax_payable_or_refundable")] == [
        Decimal(120000), Decimal(120000), Decimal(0)]


def _page(rows, *, amounts=True, shift=0):
    """A page as OCR gives it: captions, the column of row numbers, the column of amounts."""
    from app.agents.document_agent.schemas import OCRToken

    tokens = [OCRToken(text=t, confidence=.99, x0=10, x1=400, y0=y, y1=y + 12) for t, y in (
        ("e-Filing Acknowledgement Number", 20),)]
    for i, (caption, number, value) in enumerate(rows):
        y = 100 + 24 * i
        tokens.append(OCRToken(text=caption, confidence=.99, x0=60, x1=60 + 6 * len(caption), y0=y + shift, y1=y + 12 + shift))
        tokens.append(OCRToken(text=number, confidence=.99, x0=500, x1=500 + 7 * len(number), y0=y, y1=y + 12))
        if value and amounts:
            tokens.append(OCRToken(text=value, confidence=.99, x0=640 - 7 * len(value), x1=640, y0=y, y1=y + 12))
    return scan_text.PageText(tokens)


def _rows(payable="0", paid="0", net="0", income="7,03,560"):
    return [("Current Year business loss, if any", "1", "0"), ("Total Income", "1A", income),
            ("Book Profit under MAT, where applicable", "2", "0"),
            ("Adjusted Total Income under AMT, where applicable", "3", "0"), ("Net tax payable", "4", "0"),
            ("Interest and Fee Payable", "5", "0"), ("Total tax, interest and Fee payable", "6", payable),
            ("Taxes Paid", "7", paid), ("(+) Tax Payable /(-) Refundable (6-7)", "8", net),
            ("Accreted Income as per section 115TD", "9", "0")]


def test_a_row_number_is_never_an_amount():
    # a real return: the "0"s of two rows were not found, 6 - 7 is within a rupee of 0 and it was answered as verified
    out = X._parse([_page(_rows(payable="", paid=""))], "SCANNED", 1)
    assert out.total_tax_and_interest_payable is None and out.taxes_paid is None and out.reconciliation != "RECONCILED"
    text = "Total tax, interest and Fee payable 6\nTaxes Paid 7\n(+) Tax Payable /(-) Refundable (6-7) 0"
    assert X._parse([text], "SCANNED", 1).reconciliation != "RECONCILED"           # nor when only the text is known


def test_amounts_are_read_from_their_own_column_and_row():
    out = X._parse([_page(_rows("50,000", "52,000", "(-) 2,000"))], "SCANNED", 1)
    assert (out.total_income, out.total_tax_and_interest_payable, out.taxes_paid, out.tax_payable_or_refundable) == (
        Decimal(703560), Decimal(50000), Decimal(52000), Decimal(-2000))
    assert out.current_year_business_loss == 0 and out.reconciliation == "RECONCILED"


def test_the_row_numbers_name_the_rows_when_the_captions_are_shifted():
    out = X._parse([_page(_rows("50,000", "0", "50,000"), shift=-9)], "SCANNED", 1)
    assert (out.total_tax_and_interest_payable, out.taxes_paid, out.tax_payable_or_refundable) == (
        Decimal(50000), Decimal(0), Decimal(50000))


def test_a_lost_refund_sign_comes_back_only_from_the_arithmetic():
    assert X._parse([_page(_rows("50,000", "52,000", "2,000"))], "SCANNED", 1).tax_payable_or_refundable == -2000
    assert X._parse([_page(_rows("50,000", "52,000", "3,000"))], "SCANNED", 1).reconciliation == "MISMATCH"


def test_one_lost_zero_is_proved_by_the_arithmetic_and_no_columns_say_nothing():
    from app.agents.itr.place import by_place

    out = X._parse([_page(_rows("50,000", "50,000", ""))], "SCANNED", 1)
    assert out.tax_payable_or_refundable == 0 and out.reconciliation == "RECONCILED"
    assert by_place(_page(_rows()[:2]).tokens) == {} and by_place([]) == {} and by_place(None) == {}


def _tilted(page, slope, turn=0.0):
    tokens = [t.model_copy(update={"y0": t.y0 + (slope + turn * t.y0) * (t.cx - 300), "y1": t.y1 + (slope + turn * t.y0) * (t.cx - 300)})
              for t in page.tokens]
    return scan_text.PageText(tokens)


@pytest.mark.parametrize("slope,turn", [(0.03, 0.0), (-0.03, 0.0), (0.028, -0.00008)])
def test_a_tilt_left_on_the_page_does_not_move_an_amount_off_its_row(slope, turn):
    # a real return: the income stood 14 pixels above its caption and a two-digit number was answered for it
    out = X._parse([_tilted(_page(_rows("50,000", "52,000", "(-) 2,000")), slope, turn)], "SCANNED", 1)
    assert (out.total_income, out.total_tax_and_interest_payable, out.taxes_paid, out.tax_payable_or_refundable) == (
        Decimal(703560), Decimal(50000), Decimal(52000), Decimal(-2000))


def test_print_along_the_side_does_not_join_rows_and_other_documents_are_left_alone():
    from app.agents.document_agent.schemas import OCRToken

    side = OCRToken(text="s", confidence=.6, x0=20, x1=34, y0=120, y1=260)
    tokens = _page(_rows()).tokens + [side]
    assert side not in scan_text.PageText(tokens).tokens
    assert scan_text.PageText(tokens, rows=False).tokens is tokens
    # 2026-12-25: a salary slip is a table too and is levelled as well; a type without settings is left as it was
    assert scan_text._scan_config("SALARY_SLIP").get("level_rows") and not scan_text._scan_config("SALE_DEED").get("level_rows")


@pytest.mark.parametrize("printed,form", [("Form.Number. ITR-4", "ITR-4"), ("Form Number TTR-4", "ITR-4"), ("Form Number", None)])
def test_the_form_is_never_the_first_of_the_headers_list_on_a_scan(printed, form):
    text = "Data of the Return of Income in Form ITR-1(SAHAJ), ITR-2, ITR-4 filed\nStatus Individual " + printed
    assert X._parse([text], "SCANNED", 1).form_number == form


def test_spaces_come_back_to_a_name_but_never_a_letter(monkeypatch):
    from PIL import Image

    from app.agents.document_agent import ocr
    from app.agents.document_agent.schemas import OCRToken

    token = OCRToken(text="RAVIKUMARSHAH", confidence=.9, x0=10, x1=200, y0=10, y1=24)
    page = Image.new("RGB", (300, 60), "white")
    for again, want in (("RAVI KUMAR SHAH", "RAVI KUMAR SHAH"), ("RAVI KUMAR SHAW", "RAVIKUMARSHAH"), ("", "RAVIKUMARSHAH")):
        monkeypatch.setattr(ocr, "get_engine", lambda again=again: type("E", (), {"read_line": lambda self, a: again})())
        assert scan_text.spaced_again(page, [token], "RAVIKUMARSHAH") == want


def test_a_name_and_a_number_off_their_captions_line_are_still_read():
    from app.agents.document_agent.schemas import OCRToken

    def at(text, x0, y0):
        return OCRToken(text=text, confidence=.9, x0=x0, x1=x0 + 7 * len(text), y0=y0, y1=y0 + 16)

    ack = "123456789" + "150725"
    head = [at("Name", 60, 60), at("RAVI KUMAR SHAH", 170, 50), at("Address", 60, 84), at("12 LAKE ROAD PUNE", 170, 84), at(ack, 560, 0)]
    out = X._parse([scan_text.PageText(head + _page(_rows()).tokens)], "SCANNED", 1)
    assert out.name == "RAVI KUMAR SHAH" and out.acknowledgement_number == ack
    two = [at("987654321150725", 560, 700)]                             # two different numbers: neither
    assert X._parse([scan_text.PageText(head + two + _page(_rows()).tokens)], "SCANNED", 1).acknowledgement_number is None


def test_the_verifier_gives_the_name_only_with_the_returns_own_pan():
    line = "electronically transmitted and verifiedby RAVI SHAHhaving PAN ABCPS1234F on 15-Jul-2025"
    assert X._verifier_with_pan(line, "ABCPS1234F") == "RAVI SHAH"
    assert X._verifier_with_pan(line, "ABCPK9999F") is None and X._verifier_with_pan(line, None) is None


class _Tok:
    def __init__(self, text, y):
        self.text, self.cy, self.x0, self.x1, self.y0, self.y1, self.confidence = text, y, 10, 200, y - 5, y + 5, .99


@pytest.mark.parametrize("corner, read", [("Computation of income", False), ("Assessment Year 2025-26", False),
                                          ("Assessment Year 2026-27", True), ("Assessment Year", True), ("", False)])
def test_a_later_page_is_read_only_when_it_may_be_a_later_year(monkeypatch, corner, read):
    from PIL import Image

    monkeypatch.setattr(scan_text, "_iter_rasterise", lambda *a, **k: iter([Image.new("RGB", (800, 1000), "white")]))
    monkeypatch.setattr(scan_text, "_read_tokens", lambda *a, **k: [_Tok(corner, 50)] if corner else [])
    monkeypatch.setattr(scan_text, "_tokens_to_lines", lambda ts: "\n".join(t.text for t in ts))
    monkeypatch.setattr(scan_text, "_wrong_way", lambda *a, **k: "")
    assert X._pages_worth_reading("x.pdf", [1], "2025-26") == ([1] if read else [])


def test_a_turned_page_is_always_read(monkeypatch):
    from PIL import Image

    monkeypatch.setattr(scan_text, "_iter_rasterise", lambda *a, **k: iter([Image.new("RGB", (800, 1000), "white")]))
    monkeypatch.setattr(scan_text, "_read_tokens", lambda *a, **k: [_Tok("xx", 50)])
    monkeypatch.setattr(scan_text, "_tokens_to_lines", lambda ts: "xx")
    monkeypatch.setattr(scan_text, "_wrong_way", lambda *a, **k: "sideways")
    assert X._pages_worth_reading("x.pdf", [1], "2025-26") == [1]
