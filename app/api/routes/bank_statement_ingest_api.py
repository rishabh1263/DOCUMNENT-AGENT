from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app.agents.bank_statement.ingest import ingest
from app.agents.document_agent.ocr import run_document
from app.security import upload_gate
from app.security.access import require_any_scope

router = APIRouter(prefix="/bank-statement", tags=["Bank Statement"])


@router.post("/ingest", dependencies=[Depends(require_any_scope('documents:write', 'upload_document', write=True))])
async def ingest_document(file: UploadFile = File(...), preprocess: bool = Form(True),
                          ocr: bool = Form(True),
                          classify: bool = Form(True),
                          extract_fields: bool = Form(True),
                          mask_value: bool = Form(True),
                          extract_transactions: bool = Form(True)):
    data = await file.read(upload_gate.max_bytes() + 1)   # one byte over the limit is enough for the gate to refuse
    # off the event loop: preprocessing and OCR take seconds a page and must not stall other requests
    return await run_document(ingest, data, file.filename or "", preprocess, ocr, classify, extract_fields, mask_value, extract_transactions)
