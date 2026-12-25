"""A cut PAN is said as a cut PAN (owner 2026-12-22, "cutoff me reason sahi nhi h"): part of a PAN in the PAN slot
-> PAN_CARD_INCOMPLETE, never DOCUMENT_TYPE_MISMATCH; a whole other document keeps its mismatch."""
from app.agents.document_agent.schemas import OCRToken
from app.agents.verification.basic import (DocumentClass, QuickCheck, QuickVerification, _cut_pan_not_a_mismatch,
                                           pan_card_incomplete)


def _unknown():
    return QuickVerification(document_class=DocumentClass.UNKNOWN, status="FAIL",
                             checks=[QuickCheck(name="matches_requested_class", passed=False)],
                             reason_codes=["DOC_CLASS_UNRECOGNISED", "DOC_CLASS_MISMATCH"])


def test_the_lower_half_of_a_pan_is_a_cut_card():
    result = _unknown()
    _cut_pan_not_a_mismatch(result, "VIJAY KADAM | Date of Birth | 01/01/1990 | B&/Signature", "PAN")
    assert result.reason_codes == ["PAN_CARD_INCOMPLETE"] and result.status == "FAIL"


def test_the_right_half_of_a_pan_is_a_cut_card():
    result = _unknown()
    _cut_pan_not_a_mismatch(result, "GOVT.OF INDLA | umber Card | 234F | 01012019 | Signature", "PAN")
    assert "PAN_CARD_INCOMPLETE" in result.reason_codes and "DOC_CLASS_MISMATCH" not in result.reason_codes


def test_an_aadhaar_keeps_its_mismatch():
    result = _unknown()
    _cut_pan_not_a_mismatch(result, "Government of India | Unique Identification Authority | Date of Birth | "
                                     "1234 5678 9012", "PAN")
    assert result.reason_codes == ["DOC_CLASS_UNRECOGNISED", "DOC_CLASS_MISMATCH"]


def test_only_the_pan_slot_is_touched():
    result = _unknown()
    _cut_pan_not_a_mismatch(result, "INCOME TAX DEPARTMENT | Signature | Date of Birth", "DRIVING_LICENCE")
    assert "PAN_CARD_INCOMPLETE" not in result.reason_codes


def _tok(text, y0, x0=40, x1=500, h=27):
    return OCRToken(text=text, confidence=0.95, x0=x0, y0=y0, x1=x1, y1=y0 + h)


def test_a_card_cut_at_the_top_is_incomplete():
    tokens = [_tok("Numiber Card", 11), _tok("ABCPK1234F", 60), _tok("AMIT VIJAY KADAM", 160),
              _tok("Father'sName", 210), _tok("VIJAY KADAM", 250), _tok("Date of Birth", 300), _tok("01/01/1990", 340)]
    assert "top" in (pan_card_incomplete(tokens, (1000, 420)) or "")


def test_a_whole_card_with_its_header_unread_is_not_cut():
    """The header was not read, but the first line read keeps a margin above it: a poor read, not a cut card."""
    tokens = [_tok("Permanent Account Number Card", 110, x1=950), _tok("ABCPK1234F", 160), _tok("AMIT VIJAY KADAM", 260),
              _tok("Father'sName", 310), _tok("VIJAY KADAM", 350), _tok("Date of Birth", 400), _tok("01/01/1990", 440)]
    assert pan_card_incomplete(tokens, (1000, 520)) is None
