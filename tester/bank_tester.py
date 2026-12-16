"""
Send every bank statement in a folder to the document API and sort them into passed / failed, with one Excel report.

    python bank_tester.py --folder D:\\statements [--route document|ingest] [--url ...] [--token JWT] [--workers 2]

--route document (default)  the document API   /api/v1/document-agent
--route ingest              the bank-statement route  /api/v1/bank-statement/ingest  (OCR for scans, classification PASS/REVIEW/FAIL,
                            account fields, transactions). PASSED = processing SUCCESS and classification PASS.

Makes  <folder>\\bank_results_<date_time>\\passed\\   copies of statements the API passed
                                          \\failed\\   copies of the rest, with the reason in the Excel
                                          \\bank_statement_report.xlsx
Originals are never moved or changed.  PASSED = the API answered SUCCESS and its verification is PASS. Anything else
(REVIEW, REJECTED, FAILED, API error) is FAILED, with the API's reasons in plain words.
"""
from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from tester import DEFAULT_URL, call_api, files_in, page_count, rules

COLUMNS = [  # (header, path into the API answer)
    ("Bank", "extraction.fields.detail.bank"), ("Account number", "extraction.fields.account_number_masked"),
    ("Account holder", "extraction.fields.detail.account_holder"), ("Period start", "extraction.fields.period_start"),
    ("Period end", "extraction.fields.period_end"), ("Opening balance", "extraction.fields.detail.opening_balance"),
    ("Closing balance", "extraction.fields.closing_balance"), ("Total credits", "extraction.fields.signals.total_credits"),
    ("Total debits", "extraction.fields.signals.total_debits"), ("Transactions", "extraction.fields.evidence.transaction_count"),
    ("Credit count", "extraction.fields.evidence.credit_count"), ("Debit count", "extraction.fields.evidence.debit_count"),
    ("Min balance", "extraction.fields.evidence.minimum_balance"), ("Max balance", "extraction.fields.evidence.maximum_balance"),
    ("Largest credit", "extraction.fields.evidence.largest_credit"), ("Largest debit", "extraction.fields.evidence.largest_debit"),
    ("Months covered", "extraction.fields.signals.months_covered"), ("Avg monthly credit", "extraction.fields.signals.average_monthly_credit"),
    ("Monthly net salary", "extraction.fields.signals.monthly_net_salary"), ("Reconciliation", "extraction.fields.detail.reconciliation"),
    ("Balance reconciles", "extraction.fields.detail.balance_reconciles"), ("Rows missing amount", "extraction.fields.detail.rows_missing_amount"),
    ("Rows not read", "extraction.fields.detail.rows_not_read"), ("Pages unread", "extraction.fields.detail.pages_unread"),
    ("Source kind", "extraction.fields.detail.source_kind"), ("OCR status", "processing.ocr.status"), ("OCR confidence", "processing.ocr.confidence"),
    ("Verification score", "verification.verification_score"), ("Detected type", "document.type"),
]


COLUMNS_INGEST = [
    ("Bank", "bank_account_info.bank_name.extracted_value"), ("Account number", "bank_account_info.account_number.extracted_value"),
    ("IFSC", "bank_account_info.ifsc.extracted_value"), ("Branch", "bank_account_info.branch_name.extracted_value"),
    ("Classification", "document_classification.classification"), ("Score", "document_classification.total_score"),
    ("Confidence", "document_classification.classification_confidence"), ("Transactions", "transaction_summary.total_transactions"),
    ("Need review", "transaction_summary.transactions_needing_review"), ("Total debits", "transaction_summary.total_debits"),
    ("Total credits", "transaction_summary.total_credits"), ("First date", "transaction_summary.first_transaction_date"),
    ("Last date", "transaction_summary.last_transaction_date"), ("PDF type", "pdf_type"), ("Pages total", "total_pages"),
    ("Pages OCR ok", "extraction_summary.pages_ocr_success"), ("Pages skipped", "extraction_summary.pages_skipped"),
    ("Pages failed", "extraction_summary.pages_failed"), ("OCR confidence", "extraction_summary.average_confidence"),
]


def call_ingest(path: Path, url: str, token: str, timeout: int = 1800) -> tuple:
    import time
    import requests
    t = time.perf_counter()
    try:
        with path.open("rb") as fh:
            r = requests.post(url, files={"file": (path.name, fh)}, data={"mask_value": "true"},
                              headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=timeout)
        try:
            return r.status_code, r.json(), time.perf_counter() - t, ""
        except ValueError:
            return r.status_code, {}, time.perf_counter() - t, f"not JSON: {r.text[:200]}"
    except requests.RequestException as exc:
        return None, {}, time.perf_counter() - t, f"{type(exc).__name__}: {exc}"


def judge_ingest(http, body: dict, error: str) -> tuple:
    """-> (PASSED | FAILED, reasons, fixes): PASSED iff processing SUCCESS and classification PASS."""
    if error or http != 200:
        return "FAILED", [error or f"HTTP {http}: {str(body.get('detail') or body)[:300]}"], ["Check the URL, the server and the token."]
    cls = body.get("document_classification") or {}
    verdict, status = cls.get("classification"), body.get("processing_status")
    reasons = list(cls.get("reasons") or []) + [f"Missing: {m}" for m in cls.get("missing_indicators") or []] \
        + [f"Conflict: {c}" for c in cls.get("conflicting_indicators") or []] + list(body.get("warnings") or []) + [str(e) for e in body.get("errors") or []]
    if status == "SUCCESS" and verdict == "PASS":
        return "PASSED", reasons, []
    if not reasons:
        reasons.append(f"processing {status}, classification {verdict}")
    return "FAILED", reasons, [cls["recommended_action"]] if cls.get("recommended_action") else []


def get(d, path: str):
    for k in path.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


def flatten(d, prefix=""):
    """Every scalar in the answer as (path, value). Lists of records (transactions) have their own sheet."""
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from flatten(v, p + ".")
        elif isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                yield p, f"{len(v)} record(s)"
            else:
                yield p, "; ".join(str(x) for x in v)
        else:
            yield p, v


def judge(http, body: dict, error: str, meanings: dict) -> tuple:
    """-> (PASSED | FAILED, reasons, fixes)"""
    ver = body.get("verification") or {}
    status, vstatus = str(body.get("status") or ""), str(ver.get("status") or "").upper()
    reasons, fixes = [], []
    if error or http != 200:
        said = "; ".join(f"{e.get('code')}: {e.get('message')}" for e in body.get("errors") or [] if isinstance(e, dict)) or (lambda d: f"{d.get('error')}: {d.get('message')}" if isinstance(d, dict) else str(d or ""))(body.get("detail"))
        return "FAILED", [error or f"HTTP {http}" + (f" - {said[:300]}" if said else "")], [
            "The API refused or did not answer this file: see the message; if no message, check the URL, the server and the token."]
    codes = list(ver.get("reason_codes") or []) + [e.get("code") for e in body.get("errors") or [] if isinstance(e, dict)]
    for c in dict.fromkeys(x for x in codes if x):
        m = meanings.get(c)
        reasons.append(m["meaning"] if m else c.replace("_", " ").capitalize())
        fixes.append(m["fix"] if m else "")
    for r in ver.get("reasons") or []:
        if r and r not in reasons:
            reasons.append(str(r))
    for k, v in (ver.get("checks") or {}).items():
        if str(v).upper() != "PASS":
            reasons.append(f"Check '{k.replace('_', ' ')}': {v}")
    detail = get(body, "extraction.fields.detail") or {}
    reasons += [str(w) for w in (detail.get("errors") or []) + (detail.get("warnings") or [])]
    if status == "SUCCESS" and vstatus in ("PASS", ""):
        return "PASSED", reasons, fixes
    if not reasons:
        reasons.append(f"API status {status or 'unknown'}, verification {vstatus or 'unknown'}")
    return "FAILED", reasons, [f for f in fixes if f]


def sheet(wb, title: str, rows: list):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    ws = wb.create_sheet(title[:31])
    if not rows:
        ws.append(["(none)"])
        return
    heads = list(dict.fromkeys(h for r in rows for h in r))
    ws.append(heads)
    for r in rows:
        ws.append([r.get(h) if not isinstance(r.get(h), (dict, list)) else str(r.get(h)) for h in heads])
    for c in ws[1]:
        c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E78")
    for i, h in enumerate(heads, 1):
        w = max(len(str(h)), *(len(str(r.get(h) or "")) for r in rows[:200]))
        ws.column_dimensions[get_column_letter(i)].width = min(max(w + 2, 10), 60)
        if w > 60:
            for cell in ws[get_column_letter(i)][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    if "Result" in heads:
        col = heads.index("Result") + 1
        for r in range(2, len(rows) + 2):
            cell = ws.cell(r, col)
            cell.fill = PatternFill("solid", fgColor="C6EFCE" if cell.value == "PASSED" else "FFC7CE")
    ws.freeze_panes, ws.auto_filter.ref = "C2" if "Result" in heads else "B2", ws.dimensions


def run(files: list, folder: Path, route: str, url: str, token: str = "", workers: int = 1, progress=print) -> tuple:
    """Test files on the chosen route; copy them to passed/failed and write the Excel. -> (summary rows, results folder, report path)"""
    ingest = route == "ingest"
    url = url or (DEFAULT_URL.replace("/document-agent", "/bank-statement/ingest") if ingest else DEFAULT_URL)
    cols = COLUMNS_INGEST if ingest else COLUMNS
    out = folder / f"bank_results_{datetime.now():%Y%m%d_%H%M}"
    for sub in ("passed", "failed"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    meanings = rules().get("reasons") or {}

    def one(p: Path):
        http, body, secs, err = call_ingest(p, url, token) if ingest else call_api(p, "BANK_STATEMENT", url, token)
        return p, http, body, secs, err

    summary, flat, txns = [], [], []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for n, (p, http, body, secs, err) in enumerate(pool.map(one, files), 1):
            result, reasons, fixes = judge_ingest(http, body, err) if ingest else judge(http, body, err, meanings)
            row = {"File": p.name, "Result": result, "API status": body.get("processing_status" if ingest else "status"),
                   "Verification": get(body, "document_classification.classification" if ingest else "verification.status"),
                   "Why failed / notes": " | ".join(reasons) or ("" if result == "PASSED" else "-"),
                   "Fix needed": " | ".join(dict.fromkeys(fixes)), **{h: get(body, path) for h, path in cols},
                   "Pages": page_count(p), "Seconds": round(secs, 1), "Summary": body.get("summary"), "Path": str(p)}
            summary.append(row)
            dest = out / ("passed" if result == "PASSED" else "failed") / p.name
            i = 1
            while dest.exists():
                dest, i = dest.with_name(f"{p.stem}_{i}{p.suffix}"), i + 1
            shutil.copy2(p, dest)
            flat += [{"File": p.name, "Result": result, "Field": k, "Value": v} for k, v in flatten(body)]
            for t in (body.get("transactions") if ingest else get(body, "extraction.fields.detail.transactions")) or []:
                txns.append({"File": p.name, "Result": result, **t})
            progress(f"[{n}/{len(files)}] {result:6} {p.name}  ({secs:.1f}s)  {reasons[0][:90] if reasons else ''}")

    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    passed, failed = [r for r in summary if r["Result"] == "PASSED"], [r for r in summary if r["Result"] != "PASSED"]
    top: dict = {}
    for r in failed:
        for w in (r["Why failed / notes"] or "").split(" | "):
            top[w] = top.get(w, 0) + 1
    sheet(wb, "Summary", [{"Item": "Files tested", "Value": len(summary)}, {"Item": "Passed", "Value": len(passed)}, {"Item": "Failed", "Value": len(failed)},
                          {"Item": "API", "Value": f"{route}: {url}"}, {"Item": "Results folder", "Value": str(out)}, {"Item": "", "Value": ""},
                          {"Item": "Most common failure reasons", "Value": ""}, *[{"Item": w, "Value": c} for w, c in sorted(top.items(), key=lambda x: -x[1])[:10]]])
    sheet(wb, "Passed", passed)
    sheet(wb, "Failed", failed)
    sheet(wb, "Txns - Passed", [t for t in txns if t["Result"] == "PASSED"])
    sheet(wb, "Txns - Failed", [t for t in txns if t["Result"] != "PASSED"])
    sheet(wb, "All data", flat)
    report = out / "bank_statement_report.xlsx"
    wb.save(report)
    return summary, out, report


def main() -> None:
    ap = argparse.ArgumentParser(description="Test the document API on a folder of bank statements.")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--route", choices=("document", "ingest"), default="document")
    ap.add_argument("--url", default="")
    ap.add_argument("--token", default="")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    folder = Path(a.folder).resolve()
    files = [p for p in files_in(folder) if not any(x.name.startswith("bank_results_") for x in p.parents)]
    if not files:
        raise SystemExit(f"No documents found in {folder}")
    summary, out, report = run(files, folder, a.route, a.url, a.token, a.workers)
    print(f"\nPassed {sum(r['Result'] == 'PASSED' for r in summary)}  Failed {sum(r['Result'] != 'PASSED' for r in summary)}\nFolder: {out}\nExcel:  {report}")


if __name__ == "__main__":
    main()
