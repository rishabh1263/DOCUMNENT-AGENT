# Document Agent

One API that **verifies** and **extracts** Indian KYC and financial documents:

| Document | `expected_type` | Reads |
|---|---|---|
| PAN card | `PAN` | name, father's name, PAN, date of birth |
| Driving Licence | `DRIVING_LICENCE` | DL number, name, relation, dates, address, validity |
| Voter ID (EPIC) | `VOTER_ID` | EPIC number, name, relation, gender, address |
| Passport | `PASSPORT` | MRZ and printed fields, check digits |
| Bank statement | `BANK_STATEMENT` | holder, account (masked), bank, period, every transaction, balance reconciliation, income signals |
| Salary slip | `SALARY_SLIP` | employer, employee, period, gross, deductions, net pay (arithmetic checked) |
| ITR acknowledgement | `ITR` | acknowledgement no., assessment year, form, filing date, PAN, total income, tax figures (reconciled) |
| Sale deed (e-Stamp page) | `SALE_DEED` | e-Stamp certificate details |

`expected_type=AUTO` (or empty) detects the document. PDFs and images (JPG / PNG) are accepted, both digital and scanned or photographed.

## API

`POST /api/v1/document-agent` (multipart form)

| Field | Default | Meaning |
|---|---|---|
| `file` | — | the document (max 25 MB) |
| `operation` | `VERIFY` | `VERIFY` = verdict only · `EXTRACT` = verdict + fields |
| `expected_type` | AUTO | the slot the file was uploaded to (a different document in the slot is rejected) |
| `include_checks` | `true` | per-check detail |
| `include_signals` | `true` | quality / OCR signals |
| `mask` | `false` | mask ID numbers, names, address and DOB in the fields |

```bash
curl -F file=@pan.jpg -F operation=EXTRACT -F expected_type=PAN http://localhost:8000/api/v1/document-agent
```

**Response (abridged):**

```json
{
  "status": "SUCCESS | REVIEW | REJECTED | FAILED",
  "document": {"type": "PAN", "category": "IDENTITY", "supported": true},
  "extraction": {"fields": {"name": "...", "pan_number": "..."}},
  "verification": {"status": "PASS", "checks": {}, "reason_codes": [], "reasons": []},
  "processing": {"ocr": {}, "classification": {}, "total_ms": 900},
  "errors": [],
  "options": {"operation": "EXTRACT"}
}
```

**Statuses:**

| Status | Meaning |
|---|---|
| `SUCCESS` | the document is what the slot expects, and its fields read cleanly |
| `REVIEW` | a person should look (e.g. a required field could not be read, figures do not reconcile, two documents in one file) |
| `REJECTED` | a different document, or an unusable photo |
| `FAILED` | the file could not be processed |

### PAN only and ITR only

| Endpoint | Reads |
|---|---|
| `POST /api/v1/pan/verify-extract` | a PAN card (image or PDF) |
| `POST /api/v1/itr/verify-extract` | an ITR acknowledgement (image or PDF) |

Both verify first and return the fields only when the document passes. `status` is `VERIFIED`, `REVIEW` or `REJECTED`. Send `password` for a protected PDF. `GET /api/v1/pan/health` and `GET /api/v1/itr/health` say whether the reader is ready. The switches (`PAN_API_*`, `ITR_API_*`) are in `.env.example`.

### Salary slips

- Send `expected_type=SALARY_SLIP`, above all when an ITR or an ID card stands first in the file.
- The latest month in the file is read. Slips of two different people in one file, a slip without a readable name, or figures that do not add up go to `REVIEW`.

`GET /health` → `{"status": "ok"}`. Interactive docs: `/docs`.

## Run

**Needs** Python 3.12, plus [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (with the `eng` and `hin` languages) and [Poppler](https://poppler.freedesktop.org/) on the PATH, or set `TESSERACT_CMD` / `POPPLER_PATH` in `.env`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS: cp .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Authentication

- `.env.example` runs without a token (`AUTH_ENABLED=false`). This is allowed only when `ENVIRONMENT` is `development`, `local` or `test`.
- For anything shared, set `AUTH_ENABLED=true` and the `JWT_*` settings. Callers then need a JWT with the `documents:write` (or `upload_document`) scope.

## Tests

```bash
pytest -q
```

No real documents are stored in this repository. The tests generate their own images.

## Layout

| Path | What |
|---|---|
| `main.py` | the FastAPI app |
| `app/api/routes/document_agent_api.py` | the endpoint for every document |
| `app/api/routes/pan_api.py`, `itr_api.py` | the PAN-only and ITR-only endpoints |
| `app/agents/document_agent/` | classification, OCR pipeline, ID-card fields, the verify/extract workflow |
| `app/agents/verification/` | the verdict rules |
| `app/agents/financial/`, `bank_statement/`, `salary_slip/`, `itr/`, `sale_deed/` | the financial readers |
| `app/config/*.yaml` | document rules, field formats, OCR settings |
| `app/data/ifsc/ifsc.sqlite` | RBI IFSC master (public data), used to name a statement's bank from its IFSC |
| `app/security/` | auth and the upload gate (file type, PDF scripts, renamed executables) |

## Batch tester (Streamlit)

`tester/`: point it at a folder of PAN / DL / Voter ID / Passport files. Every file goes through this API, and you get an Excel report of what is right, what is wrong, whose problem it is and what needs a fix. Run `tester\run_ui.bat` and open http://localhost:8501. See `tester/README.md`.

## Known limits

- **Sale deeds:** only the e-Stamp certificate page is read, not the deed body. The four sale-deed samples tested at build time were not recognised (also in the source system).
- **Scanned bank statements:** returned as `REVIEW` (the full OCR read runs in the source system's background queue, which is not part of this service).
- **Speed:** a scanned ITR or salary slip takes about 5–40 s on a CPU (OCR); digital PDFs take about 1 s.
