"""API contract tests. No real documents are kept in this repository: every input is generated here."""
from __future__ import annotations

import io
import os

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault("AUTH_ENABLED", "false")
os.environ.setdefault("AUTH_LOCAL_SCOPES", "documents:write")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)
URL = "/api/v1/document-agent"


def _png(text: str = "", size=(900, 560)) -> bytes:
    img = Image.new("RGB", size, "white")
    if text:
        ImageDraw.Draw(img).text((40, 40), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _post(data: bytes, name: str = "doc.png", **form):
    return client.post(URL, files={"file": (name, data, "image/png")}, data=form)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_the_operation_must_be_verify_or_extract():
    assert _post(_png(), operation="DELETE").status_code == 422


def test_an_empty_file_is_refused():
    assert _post(b"").status_code == 400


def test_a_renamed_executable_is_refused_by_the_upload_gate():
    r = client.post(URL, files={"file": ("pan.png", b"MZ\x90\x00" + b"\x00" * 200, "image/png")},
                    data={"operation": "VERIFY"})
    assert r.status_code in (400, 415, 422)


@pytest.mark.parametrize("operation", ["VERIFY", "EXTRACT"])
@pytest.mark.parametrize("expected", ["PAN", "DRIVING_LICENCE", "VOTER_ID", "PASSPORT"])
def test_a_blank_image_is_never_a_verified_document(operation, expected):
    r = _post(_png(), operation=operation, expected_type=expected)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] != "SUCCESS"
    assert {"status", "document", "verification", "processing"} <= set(body)


def test_the_response_echoes_the_options():
    body = _post(_png("hello"), operation="EXTRACT", expected_type="AUTO", mask="true").json()
    assert body["options"]["operation"] == "EXTRACT" and body["options"]["mask"] is True
