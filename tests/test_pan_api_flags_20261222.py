"""PAN API server flags and load control (2026-12-22). The document engine is replaced by a stand-in -- these tests are
about the route: verify gates the fields, PAN_API_VERIFY / PAN_API_EXTRACT / PAN_API_AUTH, busy and timeout."""
from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes import pan_api

FIELDS = {"pan_number": "ABCPK1234F", "name": "RAVI KUMAR", "father_name": "RAM KUMAR", "date_of_birth": "1990-01-01"}


def _out(status: str, reasons=None, checks=None, doc_type="PAN"):
    return {"status": status, "document": {"type": doc_type},
            "verification": {"status": "PASS" if status == "SUCCESS" else "REVIEW", "reason_codes": reasons or [],
                             "checks": checks or {"document_class_identified": "PASS"}},
            "extraction": {"fields": dict(FIELDS)}, "processing": {"total_ms": 12.0}, "errors": []}


@pytest.fixture
def client(monkeypatch):
    for name in ("PAN_API_VERIFY", "PAN_API_EXTRACT", "PAN_API_AUTH", "PAN_API_MAX_CONCURRENT",
                 "PAN_API_TIMEOUT_S", "PAN_API_RATE_PER_MIN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pan_api, "_CACHE_SECONDS", 0.0)   # each test reads; the cache test switches it on
    monkeypatch.setattr(pan_api, "_QUEUE_WAIT_S", 1.0)
    pan_api._RATE.clear()
    pan_api._CACHE.clear()
    monkeypatch.setenv("PAN_API_AUTH", "false")          # the route under test, not the token check
    monkeypatch.setenv("ENVIRONMENT", "development")
    pan_api._SLOTS.clear()
    app = FastAPI()
    app.include_router(pan_api.router, prefix="/api/v1")
    return TestClient(app)


def _engine(monkeypatch, out, delay: float = 0.0):
    from app.agents.document_agent import workflow

    async def fake(**_kwargs):
        if delay:
            await asyncio.sleep(delay)
        return out
    monkeypatch.setattr(workflow, "process_document", fake)


def _post(client):
    return client.post("/api/v1/pan/verify-extract", files={"file": ("pan.jpg", b"\xff\xd8\xff" + b"0" * 2000)})


def test_verified_returns_fields(client, monkeypatch):
    _engine(monkeypatch, _out("SUCCESS"))
    body = _post(client).json()
    assert body["status"] == "VERIFIED" and body["fields"]["pan_number"] == "ABCPK1234F"
    assert body["options"]["verify"] is True and body["options"]["extract"] is True


def test_a_failed_verification_returns_no_fields(client, monkeypatch):
    _engine(monkeypatch, _out("REVIEW", reasons=["PAN_PHOTO_MISSING"]))
    body = _post(client).json()
    assert body["status"] == "REVIEW" and body["fields"] is None and body["reason_codes"] == ["PAN_PHOTO_MISSING"]


def test_verify_off_returns_fields_as_read(client, monkeypatch):
    monkeypatch.setenv("PAN_API_VERIFY", "false")
    _engine(monkeypatch, _out("REVIEW", reasons=["PAN_PHOTO_MISSING"]))
    body = _post(client).json()
    assert body["status"] == "NOT_VERIFIED" and body["fields"]["name"] == "RAVI KUMAR"
    assert body["checks"] == {} and body["reason_codes"] == []


def test_verify_off_never_returns_fields_of_another_document(client, monkeypatch):
    monkeypatch.setenv("PAN_API_VERIFY", "false")
    _engine(monkeypatch, _out("REJECTED", reasons=["DOCUMENT_TYPE_MISMATCH"], doc_type="AADHAAR"))
    body = _post(client).json()
    assert body["status"] == "REJECTED" and body["fields"] is None


def test_extract_off_is_a_verdict_only(client, monkeypatch):
    monkeypatch.setenv("PAN_API_EXTRACT", "false")
    _engine(monkeypatch, _out("SUCCESS"))
    body = _post(client).json()
    assert body["status"] == "VERIFIED" and body["fields"] is None and body["options"]["extract"] is False


def test_auth_off_is_refused_in_production(monkeypatch):
    monkeypatch.setenv("PAN_API_AUTH", "false")
    monkeypatch.setenv("ENVIRONMENT", "production")
    assert pan_api.auth_required() is True
    monkeypatch.setenv("ENVIRONMENT", "development")
    assert pan_api.auth_required() is False
    monkeypatch.setenv("PAN_API_AUTH", "true")
    assert pan_api.auth_required() is True


def test_auth_on_asks_for_a_token(client, monkeypatch):
    monkeypatch.setenv("PAN_API_AUTH", "true")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    _engine(monkeypatch, _out("SUCCESS"))
    assert _post(client).status_code in (401, 403)


def test_a_read_over_the_time_limit_is_504(client, monkeypatch):
    monkeypatch.setenv("PAN_API_TIMEOUT_S", "1")
    _engine(monkeypatch, _out("SUCCESS"), delay=2.0)
    r = _post(client)
    assert r.status_code == 504 and r.json()["detail"]["code"] == "TIMEOUT"


def test_busy_when_every_slot_is_taken_is_503(client, monkeypatch):
    monkeypatch.setenv("PAN_API_MAX_CONCURRENT", "1")
    _engine(monkeypatch, _out("SUCCESS"), delay=2.5)
    results = []
    first = threading.Thread(target=lambda: results.append(_post(client).status_code))
    first.start()
    import time

    time.sleep(0.5)
    second = _post(client)
    first.join()
    assert second.status_code == 503 and second.headers.get("Retry-After") == "5"
    assert results == [200]


def test_a_caller_over_the_rate_limit_is_429(client, monkeypatch):
    monkeypatch.setenv("PAN_API_RATE_PER_MIN", "2")
    _engine(monkeypatch, _out("SUCCESS"))
    codes = [_post(client).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_the_same_file_again_is_answered_from_the_cache(client, monkeypatch):
    monkeypatch.setattr(pan_api, "_CACHE_SECONDS", 300.0)
    calls = {"n": 0}
    from app.agents.document_agent import workflow

    async def fake(**_kwargs):
        calls["n"] += 1
        return _out("SUCCESS")
    monkeypatch.setattr(workflow, "process_document", fake)
    first, second = _post(client).json(), _post(client).json()
    assert calls["n"] == 1 and first["cached"] is False and second["cached"] is True
    assert second["fields"] == first["fields"] and second["request_id"] != first["request_id"]


def test_an_unexpected_failure_is_a_clean_500(client, monkeypatch):
    from app.agents.document_agent import workflow

    async def broken(**_kwargs):
        raise RuntimeError("C:/internal/path secret detail")
    monkeypatch.setattr(workflow, "process_document", broken)
    r = _post(client)
    assert r.status_code == 500 and r.json()["detail"]["code"] == "INTERNAL_ERROR"
    assert "internal/path" not in r.text and "secret" not in r.text


def test_health_needs_no_token_and_shows_no_document_data(client, monkeypatch):
    monkeypatch.setenv("PAN_API_AUTH", "true")
    body = client.get("/api/v1/pan/health").json()
    assert body["status"] in ("ok", "degraded") and body["flags"]["auth"] is True and "fields" not in body


def test_the_callers_request_id_is_echoed(client, monkeypatch):
    _engine(monkeypatch, _out("SUCCESS"))
    r = client.post("/api/v1/pan/verify-extract", files={"file": ("pan.jpg", b"\xff\xd8\xff" + b"0" * 2000)},
                    headers={"X-Request-ID": "partner-42"})
    assert r.json()["client_request_id"] == "partner-42" and r.headers["X-Client-Request-ID"] == "partner-42"


def _pdf(pages: int, password: str | None = None) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page(width=300, height=200).insert_text((20, 40), f"page {i + 1}", fontsize=12)
    if password:
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw="owner-" + password)
    return doc.tobytes()


def test_a_protected_pdf_asks_for_its_password(client, monkeypatch):
    _engine(monkeypatch, _out("SUCCESS"))
    locked = _pdf(1, password="01011990")
    r = client.post("/api/v1/pan/verify-extract", files={"file": ("e-pan.pdf", locked)})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "PDF_PASSWORD_REQUIRED"
    r = client.post("/api/v1/pan/verify-extract", files={"file": ("e-pan.pdf", locked)}, data={"password": "01011999"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "PDF_PASSWORD_WRONG"


def test_the_right_password_reads_an_unprotected_copy(client, monkeypatch):
    import pymupdf

    from app.agents.document_agent import workflow

    seen = {}

    async def fake(**kwargs):
        with pymupdf.open(stream=kwargs["file_bytes"], filetype="pdf") as doc:
            seen["locked"] = doc.needs_pass
        return _out("SUCCESS")
    monkeypatch.setattr(workflow, "process_document", fake)
    r = client.post("/api/v1/pan/verify-extract", files={"file": ("e-pan.pdf", _pdf(1, password="01011990"))},
                    data={"password": "01011990"})
    assert r.status_code == 200 and r.json()["status"] == "VERIFIED" and not seen["locked"]


def test_a_multi_page_pdf_is_searched_for_the_card(client, monkeypatch):
    from app.agents.document_agent import workflow

    calls = []

    async def fake(**kwargs):
        calls.append(kwargs["filename"])
        # the whole file and page 2 are a covering letter / blank scan (nothing recognised); page 3 is the PAN
        return _out("SUCCESS") if len(calls) == 3 else _out("REJECTED", reasons=["DOC_CLASS_UNRECOGNISED"],
                                                             doc_type="UNKNOWN")
    monkeypatch.setattr(workflow, "process_document", fake)
    body = client.post("/api/v1/pan/verify-extract", files={"file": ("bundle.pdf", _pdf(4))}).json()
    assert body["status"] == "VERIFIED" and body["fields"]["pan_number"] == "ABCPK1234F" and len(calls) == 3


def test_another_document_before_the_pan_is_two_documents(client, monkeypatch):
    """Aadhaar on page 1, PAN on page 2 (owner 2026-12-23): two documents in one slot -> REVIEW, nothing extracted."""
    from app.agents.document_agent import workflow

    calls = []

    async def fake(**kwargs):
        calls.append(1)
        return _out("SUCCESS") if len(calls) == 3 else _out("REJECTED", reasons=["DOCUMENT_TYPE_MISMATCH"],
                                                             doc_type="UNKNOWN")
    monkeypatch.setattr(workflow, "process_document", fake)
    body = client.post("/api/v1/pan/verify-extract", files={"file": ("bundle.pdf", _pdf(3))}).json()
    assert body["status"] == "REVIEW" and body["reason_codes"] == ["MULTIPLE_DOCUMENTS_IN_IMAGE"]
    assert body["fields"] is None


def test_a_one_page_pdf_is_read_once(client, monkeypatch):
    from app.agents.document_agent import workflow

    calls = []

    async def fake(**kwargs):
        calls.append(1)
        return _out("REJECTED", reasons=["DOCUMENT_TYPE_MISMATCH"], doc_type="UNKNOWN")
    monkeypatch.setattr(workflow, "process_document", fake)
    client.post("/api/v1/pan/verify-extract", files={"file": ("one.pdf", _pdf(1))})
    assert calls == [1]


def test_a_cut_card_reports_one_code_and_says_so(client, monkeypatch):
    """Owner 2026-12-22: a cut card -> PAN_CARD_INCOMPLETE alone, with a message to upload the whole card."""
    _engine(monkeypatch, _out("REJECTED", reasons=["PAN_CARD_INCOMPLETE", "PAN_DOCUMENT_IDENTITY_NOT_ESTABLISHED",
                                                   "IDENTIFIER_NOT_FOUND"]))
    body = client.post("/api/v1/pan/verify-extract", files={"file": ("pan.jpg", b"\xff\xd8\xff" + b"0" * 2000)}).json()
    assert body["status"] == "REJECTED" and body["reason_codes"] == ["PAN_CARD_INCOMPLETE"]
    assert "whole card" in body["message"] and body["fields"] is None
