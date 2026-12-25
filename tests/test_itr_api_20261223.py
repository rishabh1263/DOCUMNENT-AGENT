"""POST /api/v1/itr/verify-extract (2026-12-23). The ITR reader is replaced by a stand-in: these tests are about the
route -- the verdict gates the fields, every reason has a code, the flags, the token, busy / timeout / bad files."""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.agents.financial.schemas import FinancialDocumentType as T, FinancialResult, FinancialStatus as S
from app.api.routes import itr_api

URL = "/api/v1/itr/verify-extract"
PAN, NAME, ACK = "ABCPK1234F", "TEST PERSON", "123456789012345"
DETAIL = {"acknowledgement_number": ACK, "assessment_year": "2025-26", "form_number": "ITR-1", "filing_date": "2025-07-20",
          "total_income": "550000", "taxes_paid": "23400", "tax_payable_or_refundable": "0",
          "reconciliation": "RECONCILED", "source_kind": "DIGITAL"}


def _result(verified=True, status=S.SUCCESS, note=None, pan=PAN, name=NAME, kind=T.ITR, **detail):
    return FinancialResult(document_type=kind, status=status, pan=pan, name=name, verified=verified,
                           verification_note=note, detail={**DETAIL, **detail})


def _pdf(pages=1, password=None) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page().insert_text((50, 50), "page")
    if password:
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw="owner")
    return doc.tobytes()


@pytest.fixture
def client(monkeypatch):
    for name in ("VERIFY", "EXTRACT", "MAX_CONCURRENT", "TIMEOUT_S", "RATE_PER_MIN"):
        monkeypatch.delenv(f"ITR_API_{name}", raising=False)
    monkeypatch.setenv("ITR_API_AUTH", "false")
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setattr(itr_api, "_CACHE_SECONDS", 0.0)
    monkeypatch.setattr(itr_api, "_QUEUE_WAIT_S", 0.5)
    for table in (itr_api._RATE, itr_api._CACHE, itr_api._SLOTS):
        table.clear()
    app = FastAPI()
    app.include_router(itr_api.router, prefix="/api/v1")
    with TestClient(app) as c:                       # one event loop for the whole test (the slots live in it)
        yield c


def _reader(monkeypatch, result, shows_itr=True, delay=0.0, calls=None):
    def fake(data, suffix):
        if calls is not None:
            calls.append(suffix)
        time.sleep(delay)
        if isinstance(result, Exception):
            raise result
        return result, shows_itr
    monkeypatch.setattr(itr_api, "_read_itr", fake)


def _post(client, data=None, name="itr.pdf", **form):
    return client.post(URL, files={"file": (name, _pdf() if data is None else data)}, data=form)


def test_verified_returns_the_fields(client, monkeypatch):
    _reader(monkeypatch, _result())
    r = _post(client); body = r.json()
    assert r.status_code == 200 and body["status"] == "VERIFIED" and body["reason_codes"] == []
    assert body["fields"]["pan_number"] == PAN and body["fields"]["total_income"] == "550000"
    assert body["fields"]["acknowledgement_number"] == ACK and set(body["checks"].values()) == {"PASS"}
    assert r.headers["X-Request-ID"] == body["request_id"]


@pytest.mark.parametrize("result, status, code", [
    (_result(None, S.PARTIAL, acknowledgement_number=None), "REVIEW", "ACKNOWLEDGEMENT_NUMBER_NOT_FOUND"),
    (_result(None, S.PARTIAL, pan=None), "REVIEW", "PAN_NOT_FOUND"),
    (_result(None, S.PARTIAL, name=None), "REVIEW", "NAME_NOT_FOUND"),
    (_result(None, S.PARTIAL, total_income=None), "REVIEW", "TOTAL_INCOME_NOT_FOUND"),
    (_result(None, S.PARTIAL, reconciliation="MISMATCH"), "REVIEW", "TAX_FIGURES_MISMATCH"),
    (_result(None, S.PARTIAL, reconciliation="INCOMPLETE"), "REVIEW", "TAX_FIGURES_NOT_READ"),
    (_result(None, acknowledgement_number="12345678901234"), "REVIEW", "ACKNOWLEDGEMENT_NUMBER_NOT_15_DIGITS"),
    (_result(None, note="1 other PAN(s) in the document besides the holder's"), "REVIEW", "ANOTHER_PAN_IN_DOCUMENT"),
    (_result(False, assessment_year="2098-99"), "REJECTED", "ASSESSMENT_YEAR_IN_FUTURE"),
    (_result(False, assessment_year="2025-29"), "REJECTED", "ASSESSMENT_YEAR_INVALID"),
    (_result(False, filing_date="2098-01-01"), "REJECTED", "FILING_DATE_IN_FUTURE"),
    (_result(False, filing_date="2024-05-01"), "REJECTED", "FILING_DATE_BEFORE_ASSESSMENT_YEAR"),
])
def test_anything_short_of_verified_names_its_reason_and_withholds_the_fields(client, monkeypatch, result, status, code):
    _reader(monkeypatch, result)
    r = _post(client); body = r.json()
    assert body["status"] == status and code in body["reason_codes"] and body["fields"] is None
    assert PAN not in r.text and NAME not in r.text and "550000" not in r.text


def test_the_readers_own_finding_texts_still_have_a_code():
    """The codes are matched on the reader's sentences: a reworded sentence there must fail here, not go silent."""
    from datetime import date
    from types import SimpleNamespace

    from app.agents.financial.agent import _itr_sanity

    said = []
    for ay, filed, ack in (("2025-29", None, None), ("2098-99", None, None), ("2025-26", date(2098, 1, 1), None),
                           ("2025-26", date(2024, 5, 1), None), ("2025-26", None, "123")):
        said += sum(_itr_sanity(SimpleNamespace(assessment_year=ay, filing_date=filed, acknowledgement_number=ack)), [])
    assert len(said) == 5 and all(any(text in s for text, _ in itr_api._FINDINGS) for s in said), said


def test_another_document_and_an_unreadable_one_are_told_apart(client, monkeypatch):
    _reader(monkeypatch, _result(None, S.UNSUPPORTED, kind=T.UNKNOWN), shows_itr=False)
    body = _post(client).json()
    assert body["status"] == "REJECTED" and body["reason_codes"] == ["NOT_AN_ITR"] and body["document_type"] == "UNKNOWN"
    _reader(monkeypatch, _result(None, S.FAILED))
    body = _post(client).json()
    assert body["status"] == "REJECTED" and body["reason_codes"][0] == "DOCUMENT_UNREADABLE" and body["fields"] is None


def test_flags_and_options(client, monkeypatch):
    _reader(monkeypatch, _result(None, S.PARTIAL, reconciliation="MISMATCH"))
    monkeypatch.setenv("ITR_API_VERIFY", "false")
    body = _post(client).json()
    assert body["status"] == "NOT_VERIFIED" and body["fields"]["pan_number"] == PAN and body["checks"] == {}
    monkeypatch.setenv("ITR_API_VERIFY", "true")
    _reader(monkeypatch, _result())
    assert _post(client, extract="false").json()["fields"] is None
    assert _post(client, include_checks="false").json()["checks"] == {}
    masked = _post(client, mask="true")
    assert masked.json()["status"] == "VERIFIED" and PAN not in masked.text and NAME not in masked.text
    monkeypatch.setenv("ITR_API_EXTRACT", "false")
    assert _post(client).json()["fields"] is None


def test_the_token_is_asked_and_cannot_be_switched_off_in_production(client, monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    _reader(monkeypatch, _result())
    monkeypatch.setenv("ITR_API_AUTH", "true")
    assert _post(client).status_code == 401
    monkeypatch.setenv("ITR_API_AUTH", "false")
    monkeypatch.setenv("ENVIRONMENT", "production")
    assert _post(client).status_code == 401


def test_bad_files_are_refused_with_a_code_and_never_read(client, monkeypatch):
    calls = []
    _reader(monkeypatch, _result(), calls=calls)
    for data, name, http, code in [
        (b"", "a.pdf", 400, "EMPTY_FILE"), (b"MZ\x90\x00" + b"\0" * 900, "a.pdf", 422, "MALICIOUS_CONTENT"),
        (b"just some text " * 40, "a.txt", 415, "UNSUPPORTED_FILE_TYPE"),
        (b"%PDF-1.4\n" + b"broken" * 400, "a.pdf", 422, "UNREADABLE_FILE"),
        (b"\xff\xd8\xff\xe0" + b"0" * 2000, "a.jpg", 422, None), (_pdf(61), "a.pdf", 422, "TOO_MANY_PAGES"),
        (_pdf(password="abcpk1234f01011990"), "a.pdf", 422, "PDF_PASSWORD_REQUIRED"),
    ]:
        r = _post(client, data, name)
        assert r.status_code == http, (name, r.status_code, r.text[:200])
        assert (code is None or r.json()["detail"]["code"] == code) and r.json()["detail"]["request_id"].startswith("itr_")
        assert "Traceback" not in r.text
    assert calls == []
    locked = _pdf(password="abcpk1234f01011990")
    assert _post(client, locked, password="wrong").json()["detail"]["code"] == "PDF_PASSWORD_WRONG"
    assert _post(client, locked, password="abcpk1234f01011990").json()["status"] == "VERIFIED"


def test_a_photo_is_read_by_its_content_not_its_name(client, monkeypatch):
    import io

    from PIL import Image

    calls, out = [], io.BytesIO()
    Image.effect_noise((900, 1200), 60).convert("RGB").save(out, "JPEG")
    _reader(monkeypatch, _result(), calls=calls)
    assert _post(client, out.getvalue(), "itr.jpg").status_code == 200
    assert _post(client, out.getvalue(), "itr.pdf").status_code == 200
    assert calls == [".jpg", ".jpg"]


def test_a_timeout_keeps_the_slot_until_the_read_ends(client, monkeypatch):
    monkeypatch.setenv("ITR_API_TIMEOUT_S", "1")
    monkeypatch.setenv("ITR_API_MAX_CONCURRENT", "1")
    _reader(monkeypatch, _result(), delay=2.5)
    r = _post(client)
    assert r.status_code == 504 and r.json()["detail"]["code"] == "TIMEOUT"
    r = _post(client)                                          # the first read still runs: no second one beside it
    assert r.status_code == 503 and r.json()["detail"]["code"] == "BUSY" and r.headers["Retry-After"]
    time.sleep(1.8)
    _reader(monkeypatch, _result())
    assert _post(client).status_code == 200


def test_rate_limit_cache_and_client_request_id(client, monkeypatch):
    calls = []
    _reader(monkeypatch, _result(), calls=calls)
    monkeypatch.setattr(itr_api, "_CACHE_SECONDS", 60.0)
    monkeypatch.setenv("ITR_API_RATE_PER_MIN", "2")
    data = _pdf()
    first = client.post(URL, files={"file": ("a.pdf", data)}, headers={"X-Request-ID": "app-1"}).json()
    again = _post(client, data).json()
    assert first["client_request_id"] == "app-1" and first["cached"] is False and again["cached"] is True
    assert "client_request_id" not in again and again["request_id"] != first["request_id"] and len(calls) == 1
    r = _post(client, data)
    assert r.status_code == 429 and r.json()["detail"]["code"] == "RATE_LIMITED" and r.headers["Retry-After"] == "60"


def test_a_crash_says_nothing_internal_and_the_log_has_no_personal_data(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    _reader(monkeypatch, _result())
    _post(client)
    assert PAN not in caplog.text and NAME not in caplog.text and "status=VERIFIED" in caplog.text
    _reader(monkeypatch, RuntimeError("engine died at C:\\models\\det.onnx"))
    r = _post(client)
    assert r.status_code == 500 and r.json()["detail"]["code"] == "INTERNAL_ERROR" and "onnx" not in r.text


def test_the_temporary_copy_is_deleted_even_when_the_reader_fails(monkeypatch):
    import app.agents.financial as F

    seen = []

    def boom(path, hint):
        seen.append(path)
        raise RuntimeError("x")
    monkeypatch.setattr(F, "process_financial_document", boom)
    with pytest.raises(RuntimeError):
        itr_api._read_itr(_pdf(), ".pdf")
    assert seen and not Path(seen[0]).exists()


def test_health_has_no_document_data(client):
    body = client.get("/api/v1/itr/health").json()
    assert body["status"] in ("ok", "degraded") and body["flags"]["timeout_s"] == 120


def test_the_app_serves_the_route_with_its_own_token_check(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    from main import app

    paths = app.openapi()["paths"]
    assert "post" in paths[URL] and "get" in paths["/api/v1/itr/health"]
    assert TestClient(app).post(URL, files={"file": ("a.pdf", _pdf())}).status_code == 401


# --------------------------------------------------------------------- the reader: a dropped "0", a misread caption

def _scan(payable="4 1,200", paid="5 1,200", net="6", caption="Total taxnterestandFeepayable"):
    from app.agents.itr import extract as X

    return X._parse([f"Total Income 1A 5,00,000\nNet tax payable 2 1,200\nInterest and Fee Payable 3 0\n"
                     f"{caption} {payable}\nTaxes Paid {paid}\n(+)Tax Payable /(-)Refundable(4-5) {net}\n"],
                    "SCANNED", 1)


def test_a_dropped_zero_is_taken_only_when_the_returns_own_arithmetic_proves_it():
    good = _scan()
    assert good.tax_payable_or_refundable == 0 and good.reconciliation == "RECONCILED"
    assert "arithmetic" in good.evidence["tax_payable_or_refundable"]["read_as"]
    lost_amount = _scan(paid="5 700")                               # 500 is still due: the lost figure was not 0
    assert lost_amount.tax_payable_or_refundable is None and lost_amount.reconciliation == "INCOMPLETE"
    two_lost = _scan(payable="4", paid="5 0")                       # nothing proves two lost figures
    assert two_lost.total_tax_and_interest_payable is None and two_lost.reconciliation == "INCOMPLETE"
    no_label = _scan(net="")                                        # not even the row number: the row was not read
    assert no_label.tax_payable_or_refundable is None and no_label.reconciliation == "INCOMPLETE"


def test_a_misread_long_caption_is_found_and_its_neighbours_are_not():
    from app.agents.itr import figures as FG

    rule = FG._rules()["total_tax_and_interest_payable"]
    for line in ("Total taxnterestandFeepayable", "Total taxintrestandFe payable"):
        assert FG._matches_near(FG._norm(line), rule) > 0, line
    for line in ("Interest and Fee Payable", "Additional Tax and interest payable", "Net tax payable",
                 "Interest payable u/s 115TE", "Tax and interest paid",
                 "Tota taxnterest ndee payable"):          # too many letters lost: a person reads it
        assert FG._matches_near(FG._norm(line), rule) < 0, line
