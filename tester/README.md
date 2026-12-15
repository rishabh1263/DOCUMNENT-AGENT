# Document API Tester

Folder of documents → the document API → an Excel report in plain words: what is right, what is wrong, whose problem it is, and what needs a fix.

## UI (Streamlit)

Double-click **`run_ui.bat`**. The first run sets everything up; after that, the browser opens at http://localhost:8501.

1. Set the API URL. The default is `http://127.0.0.1:8020/api/v1/document-agent`. Click **Check API** to see that it answers.
2. Pick the document type: PAN / Driving Licence / Voter ID / Passport / Auto-detect.
3. Give a folder path, or upload files.
4. Optional: an expected-answers file (see below), so every row is checked exactly.
5. Click **Run test**. You see live progress and a results table. The Excel is saved in the same folder and can also be downloaded.

## Command line

```
.venv\Scripts\python tester.py --folder D:\tests\pan --type PAN
.venv\Scripts\python tester.py --folder D:\tests\dl --type DRIVING_LICENCE --expected D:\tests\dl\expected.xlsx --workers 2
```

## The Excel

| Sheet | What |
|---|---|
| **Summary** | totals (OK / PROBLEM / CHECK, SUCCESS / REVIEW / REJECTED), average and slowest time, the most common problems |
| **Results** | one row per file: Verdict, API result, document detected, time, fields read, what is right, what is wrong, whose problem, fix needed |
| **Field details** | one row per field: value read, expected value, OK? |

**Verdict:**

| Verdict | Meaning |
|---|---|
| `OK` | the API did the right thing (or matched the expected answer) |
| `PROBLEM` | the API needs a fix: SUCCESS with fields missing or wrongly read, an error, or a mismatch with the expected answer |
| `CHECK` | the API refused or asked for review; look at the file to decide. `CHECK (document issue)` means the API says the file itself is the problem (blurry, expired, wrong slot …) |

## Expected answers (optional, recommended)

A CSV or Excel file:

| Column | Required? | What |
|---|---|---|
| `file` | yes | the file name |
| `expected_result` | no | SUCCESS / REVIEW / REJECTED |
| field columns | no | e.g. `pan_number`, `name`, `father_name`, `date_of_birth`, `dl_number`, `epic_number`, `passport_number`, `date_of_expiry` |

Names and numbers are compared without spaces or punctuation. Dates are compared by their digits, so `01/02/1990` matches `1990-02-01`.

## Rules

`rules.yaml` holds the required fields and number formats per document, and the plain-language meaning, owner and fix for each reason code the API returns. Edit it without touching code.
