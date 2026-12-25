"""A salary slip read by the place of its words (by_place.py). All people and figures are made up."""
from decimal import Decimal as D

import pytest

from app.agents.salary_slip import by_place as B


def page(*rows, step=20, width=8):
    """rows of (x, text) -> cells, as a page read shows them."""
    return [B.Cell(text, x, 20 + i * step, x + width * len(text), 34 + i * step) for i, row in enumerate(rows) for x, text in row]


SLIP = [[(300, "Payslip for the month of JUNE 2026")],
        [(20, "Employee ID"), (150, "40217"), (420, "Name"), (560, "ANIL PATIL")],
        [(20, "Date of Joining"), (150, "06-Aug-2019"), (420, "Designation"), (560, "Field Officer")],
        [(20, "UAN"), (150, "100200300400"), (420, "Paid Days"), (560, "30")],
        [(20, "Earnings"), (200, "Amount"), (300, "YTD"), (420, "Deductions"), (560, "Amount"), (660, "YTD")],
        [(20, "Basic"), (200, "30,000.00"), (300, "90,000.00"), (420, "PF Employee"), (560, "3,600.00"), (660, "10,800.00")],
        [(20, "HRA"), (200, "15,000.00"), (300, "45,000.00"), (420, "Prof Tax"), (560, "200.00"), (660, "600.00")],
        [(20, "Gross Earnings"), (200, "45,000.00"), (300, "1,35,000.00"), (420, "Total Deductions"), (560, "3,800.00"), (660, "11,400.00")],
        [(20, "Net Pay:"), (200, "41,200.00"), (300, "1,23,600.00")]]


def money(slip):
    return tuple(slip.money[k] for k in ("gross", "deductions", "net"))


def test_each_value_comes_from_its_own_cell():
    slip = B.read_slip(page(*SLIP))
    assert slip.fields == {"code": "40217", "name": "ANIL PATIL", "joining": "06-Aug-2019", "designation": "Field Officer", "uan": "100200300400"}
    assert money(slip) == (D("45000.00"), D("3800.00"), D("41200.00")) and slip.adds_up is True
    assert slip.period == "JUNE 2026" and slip.basic == D("30000.00")


def test_the_year_to_date_is_never_given_as_the_month():
    rows = [list(r) for r in SLIP]
    rows[8] = [(20, "Net Pay:"), (200, "41,700.00"), (300, "1,23,600.00")]            # this month's figure misread
    slip = B.read_slip(page(*rows))
    assert slip.adds_up is False and slip.money["net"] == D("41700.00")


def test_a_changed_net_pay_does_not_pass():
    rows = [list(r) for r in SLIP]
    rows[8] = [(20, "Net Pay:"), (200, "71,200.00")]
    assert B.read_slip(page(*rows)).adds_up is False


@pytest.mark.parametrize("net,ok", [("41,201.00", True), ("41,202.00", False)])
def test_one_rupee_of_rounding_and_no_more(net, ok):
    rows = [list(r) for r in SLIP]
    rows[8] = [(20, "Net Pay:"), (200, net)]
    assert B.read_slip(page(*rows)).adds_up is ok


def test_a_bare_total_belongs_to_its_half():
    slip = B.read_slip(page([(60, "ACTUAL"), (300, "EARNINGS"), (560, "DEDUCTIONS")],
                            [(20, "BASIC"), (150, "22,000.00"), (260, "BASIC"), (400, "20,000.00"), (520, "PF"), (660, "2,400.00")],
                            [(20, "TOTAL"), (150, "25,000.00"), (260, "TOTAL"), (400, "23,000.00"), (520, "TOTAL"), (660, "2,500.00")],
                            [(20, "NET SALARY PAYABLE:"), (260, "20,500.00")]))
    assert money(slip) == (D("23000.00"), D("2500.00"), D("20500.00")) and slip.adds_up


def test_the_net_pay_may_stand_below_its_heading():
    slip = B.read_slip(page([(20, "Allowance"), (200, "Total Earned"), (380, "Deductions"), (520, "Amount"), (640, "NetPay")],
                            [(20, "Basic"), (200, "18,000.00"), (380, "Provident Fund"), (520, "2,160.00")],
                            [(20, "Total Earnings"), (200, "21,000.00"), (380, "Total Deductions"), (520, "2,300.00"), (640, "18,700.00")]))
    assert money(slip) == (D("21000.00"), D("2300.00"), D("18700.00")) and slip.adds_up


def test_the_net_pay_in_words_settles_a_misread_digit():
    rows = [list(r) for r in SLIP]
    rows[8] = [(20, "Net Pay:"), (200, "41,700.00")]
    rows.append([(20, "Rupees Forty One Thousand Two Hundred Only")])
    slip = B.read_slip(page(*rows))
    assert slip.adds_up is True and slip.money["net"] == D("41200")


@pytest.mark.parametrize("said,value", [("Rupees Forty Four Thousand Six Hundred Forty Six Only", 44646), ("InWordsRupeesTwentyThousandFiveHundredOnly", 20500),
                                        ("Net Salary Payable:ONE LAKH TWO THOUSAND AND FIVE ONLY", 102005), ("Rupees Ten Thausand Only", 10000),
                                        ("Rupees Fxxty Two Only", None), ("This is a computer generated slip only", None)])
def test_in_words(said, value):
    assert B.in_words(said) == value


@pytest.mark.parametrize("text,kind", [("Nane", "name"), ("Emp.No.", "code"), ("Date af Jeinng", "joining"), ("PF-UAN", "uan"), ("GROSS DEDUCTIONS", "deductions"),
                                       ("Total Deduction in Rs.", "deductions"), ("Net Pay(A-B)", "net"), ("Bank Name", "other"), ("Father's Name", "other"),
                                       ("Name and address of Contractor: A FIRM", None), ("ANIL PATIL", None)])
def test_captions(text, kind):
    hit = B.caption(text)
    assert (hit[0] if hit else None) == kind


@pytest.mark.parametrize("kind,value,read", [("uan", "TWENTY THOUSAND", None), ("uan", "1002 0030 0400", "100200300400"), ("code", "RUPEES TEN ONLY", None),
                                             ("joining", "01/Apr/2021 LOP Days 0", "01/Apr/2021"), ("pan", "AB******1C", "AB******1C"), ("pan", "ABCPD1234E", "ABCPD1234E"),
                                             ("name", "AXIS BANK LIMITED", None), ("name", "S. RAMESH KUMAR", "S. RAMESH KUMAR"), ("name", "40217", None)])
def test_a_value_has_its_own_shape(kind, value, read):
    assert B.SHAPE[kind](value) == read


def test_joined_cells_are_cut_between_figure_and_words():
    assert [c.text for c in B.split_cell(B.Cell("38,900.00 PF-Employees", 0, 0, 220, 14))] == ["38,900.00", "PF-Employees"]
    assert [c.text for c in B.split_cell(B.Cell("Total Deduction in Rs. 2,310.00", 0, 0, 310, 14))] == ["Total Deduction in Rs.", "2,310.00"]


def test_two_months_on_one_page_are_two_slips():
    second = [list(r) for r in SLIP]
    second[0] = [(300, "Payslip for the month of JULY 2026")]
    second[8] = [(20, "Net Pay:"), (200, "41,200.00")]
    slips = B.slips_on(page(*SLIP, *second), 0)
    assert [(s.period, s.adds_up, s.fields["name"]) for s in slips] == [("JUNE 2026", True, "ANIL PATIL"), ("JULY 2026", True, "ANIL PATIL")]


def test_an_offer_letters_annexure_is_no_slip():
    letter = page([(20, "Annexure: compensation")], [(20, "Name"), (150, "ANIL PATIL")], [(20, "Date of Joining"), (150, "01-Jul-2026")],
                  [(20, "Basic"), (150, "3,60,000")], [(20, "Gross"), (150, "5,40,000")], [(20, "Deductions"), (150, "PF")], *[[(20, "clause")]] * 6)
    assert not B.read_slip(letter).paid


def test_the_slip_behind_an_id_card_is_found(monkeypatch):
    from app.agents.document_agent import scan_text

    class Text(str):
        tokens = []
    card, slip = Text("card"), Text("slip")
    card.tokens = page([(20, "EXAMPLE PVT LTD")], [(20, "Blood Group: B+")])
    slip.tokens = page(*SLIP)
    read = []

    def pages(path, *, document_type, max_pages=2, pages=None, turn_few=True, worth=None, begun=None):
        read.append(pages[0])
        yield (card, slip, slip)[pages[0]], {"image": None, "rotated": False}
    monkeypatch.setattr(scan_text, "iter_scanned_pages", pages)
    monkeypatch.setattr(B, "_text_pages", lambda path: [None, None, None])
    doc = B.read_document("x.pdf")
    assert doc.best.page == 1 and doc.best.complete and read == [0, 1]                 # and it stops there


def test_a_misread_slip_is_not_accused(monkeypatch):
    """two readings that differ and do not add up say nothing about the slip: a person looks (None), no refusal (False)"""
    from app.agents.document_agent import scan_text

    rows = [list(r) for r in SLIP]
    rows[8] = [(20, "Net Pay:"), (200, "71,200.00")]
    other = [list(r) for r in SLIP]
    other[8] = [(20, "Net Pay:"), (200, "47,200.00")]
    monkeypatch.setattr(scan_text, "_read_tokens", lambda image, *, upright, side=0, recogniser="": page(*other))
    monkeypatch.setattr(scan_text, "level", lambda tokens: tokens)
    from PIL import Image

    big = Image.new("RGB", (1700, 2300))
    assert B._second_look(B.read_slip(page(*rows)), big).adds_up is None
    monkeypatch.setattr(scan_text, "_read_tokens", lambda image, *, upright, side=0, recogniser="": page(*rows))
    assert B._second_look(B.read_slip(page(*rows)), big).adds_up is False              # read twice, the same: it does not add up


@pytest.mark.parametrize("title,month", [("Salary fer the momth ef May-2026", "MAY 2026"), ("PaySlipforthemonthofMlay-2026", "MAY 2026"),
                                         ("Salary for the math af Jee-2026", None), ("Date of Joining May-2026", None)])
def test_a_blurred_title_still_names_its_month(title, month):
    assert B._period([[B.Cell(title, 0, 0, 300, 14)]])[0] == month


FORM = [[(20, "RCPT"), (200, "20,000.00"), (400, "2,400.00")], [(20, "DA"), (200, "2,000.00"), (400, "200.00")],
        [(20, "HR"), (200, "3,000.00"), (400, "150.00")], [(20, "WA"), (200, "500.00")]]


@pytest.mark.parametrize("last,found", [(("25,500.00", "2,750.00", "22,750.00"), True), (("25,900.00", "2,750.00", "23,150.00"), False),
                                        (("25,500.00", "2,750.00", "22,950.00"), False)])
def test_totals_without_labels_must_prove_themselves(last, found):
    slip = B._bare_totals(page(*FORM, [(200, last[0]), (400, last[1]), (600, last[2])]))
    assert bool(slip) is found
    if found:
        assert money(slip) == (D("25500"), D("2750"), D("22750")) and not slip.complete      # no name: never complete


def test_the_same_person_written_twice_is_one_person():
    slips = lambda *names: [B.Slip(page=k, fields={"name": n}, cells=[], text="") for k, n in enumerate(names)]  # noqa: E731
    assert B.people(slips("ANIL PATIL", "PATIL ANIL R", "ANIL PATlL")) == 1
    assert B.people(slips("ANIL PATIL", "SURESH NAIK")) == 2


def test_short_lines_first_reads_the_same_and_can_be_resumed():
    import numpy as np
    from types import SimpleNamespace

    from app.agents.document_agent.ocr import RapidOCREngine

    crops = [np.zeros((10, 20 + 7 * k, 3), np.uint8) for k in range(40)]
    asked = []

    def recognise(imgs, return_word_box=False):
        asked.append(len(imgs))
        return [(f"w{i.shape[1]}", 0.9) for i in imgs], 0.0

    class Library:
        text_rec = staticmethod(recognise)

        def __call__(self, array, use_cls=None):
            got, _ = self.text_rec(crops, False)
            return [[[[0, 0], [9, 0], [9, 9], [0, 9]], t, s] for t, s in got if s >= 0.5], None
    engine = SimpleNamespace(_engine=Library(), _to_tokens=lambda r: [x[1] for x in r])
    want = [f"w{c.shape[1]}" for c in crops]
    assert RapidOCREngine.read_while(engine, None, lambda texts: True) == (want, None)
    asked.clear()
    none, begun = RapidOCREngine.read_while(engine, None, lambda texts: False)
    assert none == [] and sum(asked) < len(crops)
    assert RapidOCREngine.read_while(engine, None, lambda texts: True, begun) == (want, None) and sum(asked) == len(crops)
    assert engine._engine.text_rec is recognise                                             # put back as it was


@pytest.mark.parametrize("name,several,verdict", [("ANIL PATIL", False, "PASS"), (None, False, "REVIEW"), ("ANIL PATIL", True, "REVIEW")])
def test_right_figures_alone_do_not_pass(name, several, verdict):
    import time

    from app.agents.financial import agent
    from app.agents.salary_slip.schemas import SalarySlipResult
    from app.agents.verification.agent import verify_financial_result

    raw = SalarySlipResult(status="SUCCESS" if name else "PARTIAL", employee_name=name, several_people=several, gross_earnings=D("45000"),
                           total_deductions=D("3800"), net_pay=D("41200"), net_pay_reconciles=True)
    assert verify_financial_result(agent._slip_result(raw), "r", time.perf_counter()).status.value == verdict


def test_a_page_larger_than_a4_is_not_drawn_larger_than_asked(tmp_path):
    import pymupdf

    from app.agents.document_agent import scan_text

    for name, size, asked, side in (("big", (1271, 1800), 2400, 2400), ("a4", (595, 842), 2400, 2339), ("big", (1271, 1800), 0, 5000)):
        path = tmp_path / f"{name}{asked}.pdf"
        with pymupdf.open() as doc:
            doc.new_page(width=size[0], height=size[1])
            doc.save(path)
        page = next(iter(scan_text._iter_rasterise(str(path), most_side=asked)))
        assert abs(max(page.size) - side) <= 40, (name, asked, page.size)


def test_a_page_read_on_is_not_drawn_or_searched_again(monkeypatch):
    from app.agents.document_agent import ocr

    class Rapid:
        looked = 0

        def auto_text_det(self, picture):
            Rapid.looked += 1
            return ["boxes"], 0.0

        def text_rec(self, crops, *a):
            return [("SALARY SLIP", 0.99)] * len(crops), 0.0

        def __call__(self, array, use_cls=False):
            self.auto_text_det(array)
            import numpy as np
            read, _ = self.text_rec([np.zeros((20, 40 + i, 3), "uint8") for i in range(30)])
            return [([[0, i * 30], [90, i * 30], [90, i * 30 + 20], [0, i * 30 + 20]], x[0], x[1]) for i, x in enumerate(read)], 0.0

    engine = ocr.RapidOCREngine.__new__(ocr.RapidOCREngine)
    engine._engine = Rapid()
    import numpy as np
    page = np.zeros((300, 200, 3), "uint8")
    tokens, begun = engine.read_while(page, lambda texts: False)
    assert tokens == [] and begun and Rapid.looked == 1
    tokens, left = engine.read_while(page, lambda texts: True, begun)
    assert len(tokens) == 30 and left is None and Rapid.looked == 1


def test_another_recogniser_reads_one_page_only():
    from types import SimpleNamespace

    from app.agents.document_agent import ocr

    engine = SimpleNamespace(_engine=SimpleNamespace(text_rec="usual"), _recognisers={"ppocrv6_small": "other", "gone": None})
    with ocr.reading_with(engine, "ppocrv6_small"):
        assert engine._engine.text_rec == "other"
    assert engine._engine.text_rec == "usual"
    with pytest.raises(RuntimeError), ocr.reading_with(engine, "ppocrv6_small"):
        raise RuntimeError
    assert engine._engine.text_rec == "usual"
    for name in ("", "gone", "never heard of"):                       # switched off, not there, unknown: as before
        with ocr.reading_with(engine, name):
            assert engine._engine.text_rec == "usual"


def test_only_the_salary_slip_uses_the_other_recogniser():
    from app.agents.document_agent import scan_text

    assert scan_text._scan_config("SALARY_SLIP").get("recogniser") == "ppocrv6_small"
    assert not scan_text._scan_config("ITR").get("recogniser")


@pytest.mark.parametrize("sure,second,pages_read,name", [
    (0.94, "ANIL PATIL", 2, "ANIL PATIL"),                            # in doubt, the same person clearer on the next page
    (0.99, "ANIL PATIL", 1, "ANIL PATIK"),                            # sure: no further page is read
    (0.94, "SUNITA VERMA", 2, "ANIL PATIK"),                          # somebody else's name is never taken over
])
def test_a_name_in_doubt_is_looked_for_on_the_next_page(monkeypatch, sure, second, pages_read, name):
    from types import SimpleNamespace

    from app.agents.document_agent import scan_text
    from app.agents.salary_slip import by_place

    seen = []

    def read(path, *, pages, **_):
        n = pages[0]
        seen.append(n)
        who, how = (("ANIL PATIK", sure), (second, 0.99))[n]
        token = SimpleNamespace(text=who, x0=0, y0=0, x1=90, y1=20, confidence=how)
        page = scan_text.PageText([], rows=False)
        page.tokens = [token]
        yield page, {"image": None}

    def slips(cells, n):
        slip = by_place.Slip(page=n, fields={"name": cells[0].text}, adds_up=True)
        slip.money = {"gross": D("45000"), "deductions": D("3800"), "net": D("41200")}
        return [slip]

    monkeypatch.setattr(scan_text, "iter_scanned_pages", read)
    monkeypatch.setattr(by_place, "_text_pages", lambda path: [None, None])
    monkeypatch.setattr(by_place, "is_slip", lambda cells: True)
    monkeypatch.setattr(by_place, "slips_on", slips)
    doc = by_place.read_document("x.pdf")
    assert len(seen) == pages_read and doc.best.fields["name"] == name and doc.best.page == 0


# ------------------------------------------------------------------ the latest month, every person, less time (same day)
@pytest.mark.parametrize("printed,true", [("34S01.06", "34801.06"), ("34S01.06", "34501.06"), ("1O,200.00", "10200.00")])
def test_a_digit_read_as_a_letter_inside_an_amount(printed, true):
    """an S is an 8 or a 5: both are tried, and only the one that adds up is given"""
    assert D(true) in B.amounts(B.digits_again(printed))
    gross = D("61890.00")
    slip = B.read_slip(page([(20, "Gross Earnings"), (200, str(gross))], [(20, "DED. TOTAL: " + printed)], [(20, "Net Pay"), (200, str(gross - D(true)))]))
    assert slip.adds_up is True and slip.money["deductions"] == D(true)


@pytest.mark.parametrize("text", ["EMP 12S45", "S01.06", "AXIS 34S01"])
def test_only_an_amount_is_mended(text):
    assert B.digits_again(text) == text


def test_the_basic_pay_below_its_heading():
    slip = B.read_slip(page([(20, "Basic"), (120, "P.P."), (220, "D.A."), (320, "Gross")], [(20, "20,000.00"), (120, "1.00"), (220, "9,999.00"), (320, "30,000.00")],
                            [(20, "DED. TOTAL"), (320, "2,000.00")], [(20, "NET PAY"), (320, "28,000.00")]))
    assert slip.basic == D("20000.00") and slip.adds_up


def test_an_employer_that_is_no_company():
    rows = page([(100, "Example"), (170, "Medical"), (240, "College")], [(120, "Townsville")], *SLIP)
    assert B.letterhead(rows) == "Example Medical College" and B.letterhead(page(*SLIP)) is None


def test_a_kind_of_leave_or_a_former_name_is_no_employer():
    from app.agents.salary_slip.extract import _find_employer_name

    assert _find_employer_name(["Absent, LLP, Suspension, Lay-off"]) is None
    assert _find_employer_name(["(Formerly known as Old Name Private Limited)", "New Name Private Limited"]) == "New Name Private Limited"


def _file(monkeypatch, *slips, share=0.4):
    """a scanned file of these pages (month, name, net pay); returns the pages read in full, in their order"""
    from app.agents.document_agent import scan_text

    def cells(month, name, net):
        rows = [list(r) for r in SLIP]
        rows[0] = [(300, f"Payslip for the month of {month}")]
        rows[1] = [(20, "Employee ID"), (150, "40217"), (420, "Name"), (560, name)]
        rows[8] = [(20, "Net Pay:"), (200, net)]
        return rows
    read = []

    def text(rows):
        out = scan_text.PageText([], rows=False)
        out.tokens = page(*rows)
        return out

    def full(path, *, pages, **_):
        read.append(pages[0])
        yield text(cells(*slips[pages[0]])), {"image": None}
    monkeypatch.setattr(scan_text, "iter_scanned_pages", full)
    monkeypatch.setattr(scan_text, "glances", lambda path, pages, **_: ((n, text(cells(*slips[n])[:5]), {}) for n in pages))
    monkeypatch.setattr(B, "_text_pages", lambda path: [None] * len(slips))
    return read


GOOD = "41,200.00"


def test_the_latest_month_is_read_and_only_that_page(monkeypatch):
    read = _file(monkeypatch, ("APRIL 2026", "ANIL PATIL", GOOD), ("JUNE 2026", "ANIL PATIL", GOOD), ("MAY 2026", "ANIL PATIL", GOOD))
    doc = B.read_document("x.pdf")
    assert read == [1] and doc.best.period == "JUNE 2026" and doc.best.complete and not doc.unread
    assert sorted(s.period for s in doc.glanced) == ["APRIL 2026", "MAY 2026"] and B.people(doc.slips + doc.glanced) == 1


@pytest.mark.parametrize("slips,ok,several,said", [
    ([("MAY 2026", "ANIL PATIL", GOOD), ("JUNE 2026", "SUNITA VERMA", GOOD)], True, True, "more than one person"),
    ([("MAY 2026", "ANIL PATIL", GOOD), ("JUNE 2026", "ANIL PATIL", "71,200.00")], None, False, "JUNE 2026 (page 2) does not add up"),
    ([("MAY 2026", "ANIL PATIL", GOOD), ("JUNE 2026", "ANIL PATIL", GOOD)], True, False, "other months in the file: MAY 2026"),
])
def test_what_stands_behind_the_first_slip_is_said(monkeypatch, slips, ok, several, said):
    from app.agents.financial.agent import _slip_result
    from app.agents.salary_slip.extract import slip_by_place

    _file(monkeypatch, *slips)
    raw = slip_by_place("x.pdf")
    assert raw.net_pay_reconciles is ok and raw.several_people is several and any(said in w for w in raw.warnings)
    assert _slip_result(raw).verified is (None if several or ok is None else True)


def test_the_top_of_a_page_then_the_rest_reads_each_line_once():
    import numpy as np
    from types import SimpleNamespace

    from app.agents.document_agent.ocr import RapidOCREngine

    crops, asked = [np.zeros((10, 300 - 5 * k, 3), np.uint8) for k in range(50)], []

    def recognise(imgs, return_word_box=False):
        asked.extend(i.shape[1] for i in imgs)
        return [(f"w{i.shape[1]}", 0.9) for i in imgs], 0.0

    class Library:
        text_rec = staticmethod(recognise)

        def __call__(self, array, use_cls=None):
            got, _ = self.text_rec(crops, False)
            return [[[[0, 0], [9, 0], [9, 9], [0, 9]], t, s] for t, s in got if s >= 0.5], None
    engine = SimpleNamespace(_engine=Library(), _to_tokens=lambda r: [x[1] for x in r])
    want = [f"w{c.shape[1]}" for c in crops]
    assert RapidOCREngine.read_while(engine, None, lambda texts: True, None, 0.8)[0] == want[:24]          # enough: it stops there
    asked.clear()
    tokens, begun = RapidOCREngine.read_while(engine, None, None, None, 0.8)
    assert tokens == want[:40]
    assert RapidOCREngine.read_while(engine, None, lambda texts: True, begun) == (want, None) and len(asked) == len(crops)


def test_lines_looked_for_on_a_small_copy_are_placed_on_the_full_one():
    import numpy as np
    from types import SimpleNamespace

    from app.agents.document_agent import ocr

    sizes = []

    def find(picture):
        sizes.append(picture.shape[:2])
        return [np.array([[10.0, 10], [50, 10], [50, 20], [10, 20]])], 0.0
    engine = SimpleNamespace(_engine=SimpleNamespace(text_rec="usual", auto_text_det=find), _recognisers={})
    with ocr.reading_with(engine, "", 800):
        boxes, _ = engine._engine.auto_text_det(np.zeros((1600, 1200, 3), np.uint8))
        assert sizes == [(800, 600)] and boxes[0][2].tolist() == [100.0, 40.0]
    assert engine._engine.auto_text_det is find
