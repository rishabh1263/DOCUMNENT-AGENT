"""PAN production rules (2026-12-15, owner: "jo chahiye vo mila to pass, strict mat rakho" + smart negative testing).
Made-up names and numbers only -- no real card."""

from __future__ import annotations

from types import SimpleNamespace

from app.agents.document_agent.pipeline import PAN_SPEC
from app.agents.document_agent.workflow import _pan_repair_corroborated
from app.agents.verification import rules
from app.agents.verification.basic import _card_tokens, _pan_values_missing, pan_card_incomplete


def tok(text, x0, y0, x1, y1, conf=0.95):
    return SimpleNamespace(text=text, x0=x0, y0=y0, x1=x1, y1=y1, confidence=conf)


# a whole card (1024 x 640) whose phone camera burnt "17-06-2026 13:46 Someplace" along the bottom edge
CARD = [
    tok("आयकर विभाग INCOME TAX DEPARTMENT", 40, 20, 420, 50),
    tok("भारत सरकार GOVT. OF INDIA", 640, 20, 980, 50),
    tok("Permanent Account Number Card", 300, 90, 700, 115),
    tok("ABCPS1234F", 340, 125, 620, 160),
    tok("नाम / Name", 40, 200, 200, 225),
    tok("RAHUL SHARMA", 40, 230, 330, 262),
    tok("पिता का नाम / Father's Name", 40, 290, 360, 315),
    tok("SURESH SHARMA", 40, 320, 340, 352),
]
STAMP = [tok("17-06-2026 13:46", 10, 600, 200, 620), tok("Someplace", 10, 622, 140, 639)]


def test_a_camera_stamp_band_is_not_the_card():
    kept = _card_tokens(CARD + STAMP)
    assert [t.text for t in kept] == [t.text for t in CARD]


def test_a_whole_card_with_a_stamp_and_an_unreadable_date_is_not_cut():
    # no date of birth read (glare), a camera stamp touching the bottom edge: the card is whole
    assert pan_card_incomplete(CARD + STAMP, (1024, 640)) is None
    assert _pan_values_missing(CARD + STAMP, (1024, 640)) is None


def test_a_card_cut_below_its_name_is_still_flagged():
    # the image ends right under the father's name: the text runs into the bottom edge, no date -> cut
    assert _pan_values_missing(CARD, (1024, 356)) is not None


def test_a_pan_read_with_one_for_i_still_counts_as_a_pan():
    # "ABCPS1234F" read as "ABCP51234F" (S -> 5) on a whole card with a stamp at the edge: not "PAN missing / cut"
    misread = [tok("ABCP51234F", 340, 125, 620, 160) if t.text == "ABCPS1234F" else t for t in CARD]
    assert pan_card_incomplete(misread + STAMP, (1024, 640)) is None


def test_owner_mandatory_elements():
    # owner's PAN element table: number, name, DOB mandatory; father's name and QR are not
    assert PAN_SPEC["date_of_birth"][1] is True
    assert PAN_SPEC["pan_number"][1] is True and PAN_SPEC["name"][1] is True
    assert PAN_SPEC["father_name"][1] is False
    assert rules._required_fields("PAN") == ["pan_number", "name", "date_of_birth"]


def test_signature_is_required_on_a_pan_card():
    from app.agents.signature import config as sig

    assert "PAN" in sig.card_signature_required()
    assert sig.card_not_judged("Instant e-PAN e-Permanent Account Number")       # an e-PAN carries none


def test_no_face_on_a_typed_page_and_photo_check_skips_a_minor():
    from PIL import Image

    from app.agents.document_agent.face_presence import face_present
    from app.agents.verification.basic import _pan_photo_missing

    blank = Image.new("RGB", (900, 560), "white")
    assert face_present(blank) is False
    assert _pan_photo_missing(blank, "INCOME TAX DEPARTMENT ABCPS1234F 01/01/1990") is True
    assert _pan_photo_missing(blank, "INCOME TAX DEPARTMENT ABCPS1234F 01/01/2015") is None     # a minor's card
    assert _pan_photo_missing(blank, "INCOME TAX DEPARTMENT ABCCS1234F 01/01/1990") is None     # a company PAN
    assert _pan_photo_missing(None, "INCOME TAX DEPARTMENT") is None


def test_caption_leftovers_are_not_names():
    for junk in ("AME", "DATE", "NAME", "FATHERS NAME", "INDIA"):
        assert rules.caption_like("PAN", junk), junk
    for real in ("RAHUL SHARMA", "SUNITA", "RAM", "SURESH PAL", "RAMESHWAR"):
        assert not rules.caption_like("PAN", real), real


def test_low_confidence_noise_under_a_printed_caption_is_blank():
    noise = SimpleNamespace(value="ADE TR", ocr_confidence=0.61)
    real = SimpleNamespace(value="SURESH SHARMA", ocr_confidence=0.93)
    assert rules.captioned_but_blank("PAN", CARD, {"father_name": noise}) == ["father_name"]
    assert rules.captioned_but_blank("PAN", CARD, {"father_name": real}) == []


def test_name_initial_counts_the_fathers_name():
    # a married woman: her PAN keeps the surname she was issued it under (her father's)
    married = {"pan_number": "ABCPS1234F", "name": "PRIYA VERMA", "father_name": "MOHAN SHARMA"}
    assert not [f for f in rules._check_pan(married) if f[1] == "PAN_NAME_INITIAL_MISMATCH"]
    junk = {"pan_number": "ABCPS1234F", "name": "PANAOA", "father_name": "MOHAN GUPTA"}
    found = [f for f in rules._check_pan(junk) if f[1] == "PAN_NAME_INITIAL_MISMATCH"]
    assert found and found[0][0] == "ADVISORY"        # advisory: a genuine B&W card read without its surname
    merged = {"pan_number": "ABCPV1234K", "name": "RAHULVERMA", "father_name": "SURESHKUMAR"}
    assert not [f for f in rules._check_pan(merged) if f[1] == "PAN_NAME_INITIAL_MISMATCH"]   # one-word read


def _result(pan, name):
    return SimpleNamespace(fields={"pan_number": SimpleNamespace(value=pan), "name": SimpleNamespace(value=name)})


def test_a_repaired_pan_confirmed_by_its_own_name_initial_is_not_sent_to_review():
    assert _pan_repair_corroborated(_result("ABCPS1234F", "RAHUL SHARMA"))
    assert not _pan_repair_corroborated(_result("ABCPS1234F", "RAHUL VERMA"))     # fifth char confirms nothing
    assert not _pan_repair_corroborated(_result("ABCXS1234F", "RAHUL SHARMA"))    # X is no holder type
