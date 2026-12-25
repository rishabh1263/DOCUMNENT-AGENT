"""
Document Agent API — one endpoint that VERIFIES and EXTRACTS Indian KYC and financial documents.

    uvicorn main:app --host 0.0.0.0 --port 8000

POST /api/v1/document-agent   (multipart: file, operation=VERIFY|EXTRACT, expected_type, include_checks,
                               include_signals, mask)
Documents: PAN, DRIVING_LICENCE, VOTER_ID, PASSPORT, BANK_STATEMENT, SALARY_SLIP, ITR, SALE_DEED (or AUTO).
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI  # noqa: E402

from app.api.routes.document_agent_api import router as document_agent_router  # noqa: E402
from app.api.routes.itr_api import router as itr_router  # noqa: E402
from app.api.routes.pan_api import router as pan_router  # noqa: E402
from app.security.auth import validate_auth_mode  # noqa: E402

validate_auth_mode()          # AUTH_ENABLED=false is refused outside ENVIRONMENT=development / local / test

app = FastAPI(
    title="Document Agent",
    version="1.0.0",
    description="Verify and extract PAN, Driving Licence, Voter ID, Passport, Bank Statement, Salary Slip, ITR and "
                "Sale Deed documents in one call.",
)
app.include_router(document_agent_router, prefix="/api/v1")
app.include_router(pan_router, prefix="/api/v1")
app.include_router(itr_router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
def health() -> dict:
    return {"status": "ok", "service": "document-agent"}
