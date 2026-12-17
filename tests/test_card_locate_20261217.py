"""2026-12-17: a small card in a big photo (card_locate + the second-try wrapper) (the second read kept only when it passes).

No OCR model is loaded: the text detector is faked, the workflow's single read is monkeypatched.
"""
from __future__ import annotations

import asyncio
import io

import numpy as np
import pytest
from PIL import Image

from app.agents.document_agent import card_locate
from app.agents.document_agent import workflow


class _FakeRapid:
    def __init__(self, quads):
        self._quads = quads

    def text_det(self, _array):
        return self._quads, 0.0


class _FakeEngine:
    def __init__(self, quads):
        self._engine = _FakeRapid(quads)


def _lines(x0, y0, n, width=300, height=20, gap=14):
    """n text lines as quads, in the detector's (downscaled) pixels."""
    out = []
    for i in range(n):
        y = y0 + i * (height + gap)
        out.append(np.array([[x0, y], [x0 + width, y], [x0 + width, y + height], [x0, y + height]], dtype=float))
    return out


def _photo(w=3000, h=4000):
    return Image.new("RGB", (w, h), (200, 200, 200))


# ---------------------------------------------------------------- card_locate.locate
def test_small_card_in_big_photo_is_located_in_full_resolution_pixels(monkeypatch):
    monkeypatch.delenv("DOCUMENT_CARD_LOCATE", raising=False)
    photo = _photo()                                   # 3000 x 4000 -> detector copy 1500 x 2000 (scale 0.5)
    box = card_locate.locate(photo, _FakeEngine(_lines(400, 600, 6)))
    assert box is not None
    x0, y0, x1, y1 = box
    # the card's lines sit at x 400..700, y 600..~790 in the copy = 800..1400, 1200..~1580 in the photo, plus margin
    assert x0 < 800 < 1400 < x1 and y0 < 1200 and y1 > 1560
    assert (x1 - x0) < photo.width * 0.6 and (y1 - y0) < photo.height * 0.4


def test_switched_off_reads_the_whole_photo(monkeypatch):
    monkeypatch.setenv("DOCUMENT_CARD_LOCATE", "false")
    assert card_locate.locate(_photo(), _FakeEngine(_lines(400, 600, 6))) is None


def test_too_few_lines_is_not_a_card(monkeypatch):
    monkeypatch.delenv("DOCUMENT_CARD_LOCATE", raising=False)
    assert card_locate.locate(_photo(), _FakeEngine(_lines(400, 600, 3))) is None


def test_two_documents_are_never_cropped_to_one(monkeypatch):
    monkeypatch.delenv("DOCUMENT_CARD_LOCATE", raising=False)
    quads = _lines(100, 100, 6) + _lines(100, 1300, 6)          # two blocks of the same size, far apart
    assert card_locate.locate(_photo(), _FakeEngine(quads)) is None


def test_a_card_that_already_fills_the_photo_is_left_alone(monkeypatch):
    monkeypatch.delenv("DOCUMENT_CARD_LOCATE", raising=False)
    quads = _lines(20, 20, 50, width=1450, height=26, gap=12)   # text over the whole frame
    assert card_locate.locate(_photo(), _FakeEngine(quads)) is None


def test_an_engine_without_a_detector_never_fails_the_document(monkeypatch):
    monkeypatch.delenv("DOCUMENT_CARD_LOCATE", raising=False)
    assert card_locate.locate(_photo(), object()) is None


# ---------------------------------------------------------------- the second-try wrapper
def _png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (210, 210, 210)).save(buf, "PNG")
    return buf.getvalue()


def _answer(status, codes=()):
    return {"status": status, "verification": {"reason_codes": list(codes)}, "processing": {}}


def _run(monkeypatch, first, second, box=(10, 10, 900, 600), data=None, requested="PAN"):
    calls = []

    async def fake_once(**kwargs):
        calls.append(kwargs)
        return first if len(calls) == 1 else second

    monkeypatch.setattr(workflow, "_process_document_once", fake_once)
    monkeypatch.setattr(card_locate, "locate", lambda image, engine: box)
    monkeypatch.setattr("app.agents.document_agent.ocr.get_engine", lambda: object())
    out = asyncio.run(workflow.process_document(file_bytes=data or _png(2400, 3200), filename="pan.jpg",
                                                operation="EXTRACT", requested_class=requested, request_id="t"))
    return out, calls


def test_second_read_kept_only_when_it_passes(monkeypatch):
    out, calls = _run(monkeypatch, _answer("REVIEW", ["REQUIRED_FIELD_MISSING"]), _answer("SUCCESS"))
    assert len(calls) == 2 and out["status"] == "SUCCESS"
    assert out["processing"].get("card_located") is True
    assert calls[1]["filename"].endswith(".png")


def test_second_read_that_does_not_pass_keeps_the_first_answer(monkeypatch):
    first = _answer("REVIEW", ["REQUIRED_FIELD_MISSING"])
    out, calls = _run(monkeypatch, first, _answer("REJECTED", ["DOC_ILLEGIBLE"]))
    assert len(calls) == 2 and out is first


def test_a_passing_first_read_is_never_read_again(monkeypatch):
    out, calls = _run(monkeypatch, _answer("SUCCESS"), _answer("REJECTED"))
    assert len(calls) == 1 and out["status"] == "SUCCESS"


@pytest.mark.parametrize("code", sorted(workflow._PDF_RETRY_NEVER))
def test_two_documents_or_the_wrong_document_are_not_retried(monkeypatch, code):
    out, calls = _run(monkeypatch, _answer("REJECTED", [code]), _answer("SUCCESS"))
    assert len(calls) == 1 and out["status"] == "REJECTED"


def test_a_small_photo_is_not_retried(monkeypatch):
    out, calls = _run(monkeypatch, _answer("REJECTED", ["DOC_CLASS_UNRECOGNISED"]), _answer("SUCCESS"),
                      data=_png(295, 424))
    assert len(calls) == 1


def test_a_financial_slot_is_not_retried(monkeypatch):
    out, calls = _run(monkeypatch, _answer("REVIEW"), _answer("SUCCESS"), requested="BANK_STATEMENT")
    assert len(calls) == 1
