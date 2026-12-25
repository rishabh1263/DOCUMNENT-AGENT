"""An ITR's own values checked (2026-12-04 prod audit + research): impossible values FAIL, doubtful ones go to
REVIEW, a genuine return still PASSes. Before this, an acknowledgement number and a PAN alone made a return verified."""
import time
from datetime import date, timedelta

import pytest

from app.agents.financial import agent
from app.agents.itr.schemas import ITRResult, ITRStatus
from app.agents.verification import verify_financial_result

GOOD = dict(acknowledgement_number="123456789012345", pan="ABCDE1234F", name="A PERSON",
            assessment_year="2025-26", filing_date=date(2025, 7, 20))


def _verdict(monkeypatch, status=ITRStatus.SUCCESS, **changes):
    fields = {**GOOD, **changes}
    monkeypatch.setattr("app.agents.itr.extract_itr",
                        lambda path: ITRResult(status=status, source_kind="DIGITAL", **fields))
    result = agent._from_itr("unused.pdf")
    return result, verify_financial_result(result, "t", time.perf_counter())


def test_a_genuine_return_passes(monkeypatch):
    result, verdict = _verdict(monkeypatch)
    assert result.verified is True and verdict.status.value == "PASS"


@pytest.mark.parametrize("changes", [
    {"assessment_year": "2025-27"},                                    # not consecutive years
    {"assessment_year": "2099-00"},                                    # has not begun
    {"filing_date": date.today() + timedelta(days=10)},                # filed in the future
    {"filing_date": date(2024, 12, 1)},                                # before AY 2025-26 began (1 April 2025)
])
def test_an_impossible_value_fails(monkeypatch, changes):
    result, verdict = _verdict(monkeypatch, **changes)
    assert result.verified is False
    assert verdict.status.value == "FAIL", verdict


@pytest.mark.parametrize("ack", ["12345678901234", "1234567890123456", "123456789"])
def test_an_acknowledgement_that_is_not_15_digits_goes_to_review(monkeypatch, ack):
    result, verdict = _verdict(monkeypatch, acknowledgement_number=ack)
    assert result.verified is None
    assert verdict.status.value == "REVIEW"


def test_figures_that_do_not_reconcile_are_not_passed(monkeypatch):
    result, verdict = _verdict(monkeypatch, status=ITRStatus.PARTIAL)
    assert verdict.status.value != "PASS"


def test_a_return_without_the_holders_name_is_not_passed(monkeypatch):
    result, verdict = _verdict(monkeypatch, name=None)
    assert verdict.status.value != "PASS"


# ---- not an ITR, even when the caller asks for one ------------------------------------------------------------------
_FILLER = " Lorem ipsum dolor sit amet " * 20                           # a real text layer (>= 300 chars)


@pytest.mark.parametrize("text", [
    "COMPUTATION OF INCOME  ASSESSMENT YEAR 2025-26  GROSS TOTAL INCOME" + _FILLER,
    "PROFIT AND LOSS ACCOUNT FOR THE YEAR ENDED 31 MARCH 2025" + _FILLER,
    "FORM NO. 16  PART B  ASSESSMENT YEAR 2025-26" + _FILLER,
])
def test_a_document_without_a_return_title_is_not_an_itr(monkeypatch, text):
    monkeypatch.setattr(agent, "_head_text", lambda path, pages=2: text.upper())
    assert agent._itr_titled("x.pdf") is False


@pytest.mark.parametrize("text", [
    "INDIAN INCOME TAX RETURN ACKNOWLEDGEMENT  ASSESSMENT YEAR 2025-26" + _FILLER,
    "ITR-V  ACKNOWLEDGEMENT NUMBER 123456789012345" + _FILLER,
    "ACKNOWLEDGEMENT NUMBER: 123456789012345  FORM ITR-4" + _FILLER,
])
def test_a_return_title_is_an_itr(monkeypatch, text):
    monkeypatch.setattr(agent, "_head_text", lambda path, pages=2: text.upper())
    assert agent._itr_titled("x.pdf") is True


def test_a_scan_is_not_judged_by_its_missing_text_layer(monkeypatch):
    monkeypatch.setattr(agent, "_head_text", lambda path, pages=2: "")
    assert agent._itr_titled("x.pdf") is True


def test_a_second_pan_in_the_document_goes_to_review(monkeypatch):
    monkeypatch.setattr(agent, "_other_pans", lambda path, holder: {"ZZZPZ9999Z"})
    result, verdict = _verdict(monkeypatch)
    assert result.verified is None and verdict.status.value == "REVIEW"


def test_other_pans_ignores_the_holder_and_scans(monkeypatch):
    from app.agents.itr import extract

    body = " ACKNOWLEDGEMENT " * 30
    monkeypatch.setattr(extract, "_page_texts", lambda path: [f"PAN ABCPE1234F {body}", f"PAN ABCPE1234F {body}"])
    assert agent._other_pans("x.pdf", "ABCPE1234F") == set()
    monkeypatch.setattr(extract, "_page_texts", lambda path: [f"PAN ABCPE1234F {body}", f"PAN XYZPQ9876K {body}"])
    assert agent._other_pans("x.pdf", "ABCPE1234F") == {"XYZPQ9876K"}
    monkeypatch.setattr(extract, "_page_texts", lambda path: ["", ""])
    assert agent._other_pans("x.pdf", "ABCPE1234F") == set()
