"""
Document API tester: send every file in a folder to the document API and write a plain-language Excel report.

    python tester.py --folder D:\\tests\\pan --type PAN [--url http://127.0.0.1:8000/api/v1/document-agent]
                     [--expected expected.xlsx] [--out report.xlsx] [--token JWT] [--workers 2]

Expected answers (optional): a CSV or Excel with a `file` column, an optional `expected_result` column
(SUCCESS / REVIEW / REJECTED) and any field columns (pan_number, name, date_of_birth, ...). With it, every row says
whether the API matched. Without it, the report judges from the API's own checks and the field formats (rules.yaml).
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests
import yaml

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"          # every Excel report is saved here
FILE_TYPES = {".jpg", ".jpeg", ".png", ".pdf", ".webp", ".tif", ".tiff", ".bmp"}
DEFAULT_URL = "http://127.0.0.1:8020/api/v1/document-agent"


def rules() -> dict:
    return yaml.safe_load((HERE / "rules.yaml").read_text(encoding="utf-8")) or {}


@dataclass
class Row:
    file: str
    slot: str
    path: str = ""
    http: int | None = None
    result: str = ""
    detected: str = ""
    seconds: float = 0.0
    fields: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    format_problems: list = field(default_factory=list)
    right: list = field(default_factory=list)
    wrong: list = field(default_factory=list)
    whose: str = ""
    fixes: list = field(default_factory=list)
    verdict: str = ""
    expected_result: str = ""
    mismatches: list = field(default_factory=list)
    error: str = ""
    # for the developer: what the API itself said
    request_id: str = ""
    codes: list = field(default_factory=list)
    failed_checks: list = field(default_factory=list)
    areas: list = field(default_factory=list)
    classification: str = ""
    ocr: str = ""
    stage_ms: dict = field(default_factory=dict)
    raw: str = ""


# ---------------------------------------------------------------------------------------------------- calling ------
def call_api(path: Path, slot: str, url: str, token: str = "", operation: str = "EXTRACT",
             timeout: int = 300) -> tuple[int | None, dict, float, str]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = {"operation": operation, "include_checks": "true", "include_signals": "false"}
    if slot and slot != "AUTO":
        data["expected_type"] = slot
    t = time.perf_counter()
    try:
        with path.open("rb") as fh:
            r = requests.post(url, files={"file": (path.name, fh)}, data=data, headers=headers, timeout=timeout)
        secs = time.perf_counter() - t
        try:
            body = r.json()
            detail = body.get("detail") if isinstance(body, dict) else None
            # a refused file (corrupt, encrypted, empty ...) says why in detail.message: show it, don't just print "HTTP 422"
            errs = body.get("errors") if isinstance(body, dict) else None
            msg = ((detail.get("message", "") if isinstance(detail, dict) else "")
                   or (errs[0].get("message", "") if errs and isinstance(errs[0], dict) else "")) if r.status_code >= 400 else ""
            return r.status_code, body, secs, msg
        except ValueError:
            return r.status_code, {}, secs, f"not JSON: {r.text[:200]}"
    except requests.RequestException as exc:
        return None, {}, time.perf_counter() - t, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------------------------------- judging -------
def _norm(v: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v or "").upper())


def _date_digits(v: Any) -> str:
    d = re.findall(r"\d+", str(v or ""))
    if len(d) == 3 and len(d[0]) == 4:          # yyyy-mm-dd -> ddmmyyyy
        d = [d[2], d[1], d[0]]
    return "".join(x.zfill(2) if len(x) < 3 else x for x in d)


def judge(row: Row, body: dict, cfg: dict, expected: dict | None) -> None:
    doc_cfg = (cfg.get("documents") or {}).get(row.slot) or {}
    reasons = cfg.get("reasons") or {}
    checks_words = cfg.get("checks") or {}
    ver = body.get("verification") or {}
    row.result = str(body.get("status") or ("HTTP " + str(row.http)))
    row.detected = str((body.get("document") or {}).get("type") or "")
    row.fields = {k: v for k, v in ((body.get("extraction") or {}).get("fields") or {}).items()
                  if v not in (None, "", [], {}) and not isinstance(v, (dict, list))}
    import json as _json

    proc = body.get("processing") or {}
    row.request_id = str(body.get("request_id") or "")
    cls, ocr = proc.get("classification") or {}, proc.get("ocr") or {}
    row.classification = f"{cls.get('status', '-')} (confidence {cls.get('confidence', '-')})" if cls else ""
    row.ocr = f"{ocr.get('status', '-')} (confidence {ocr.get('confidence', '-')})" if ocr else ""
    row.stage_ms = {k: v for k, v in proc.items() if k.endswith("_ms")}
    row.failed_checks = [k for k, v in (ver.get("checks") or {}).items() if str(v).upper() != "PASS"]
    row.raw = _json.dumps(body, ensure_ascii=False, indent=1)[:32000] if body else ""

    for name, status in (ver.get("checks") or {}).items():
        words = checks_words.get(name, name.replace("_", " ").capitalize())
        (row.right if str(status).upper() == "PASS" else row.wrong).append(
            words if str(status).upper() == "PASS" else f"{words}: FAILED")

    # "Image quality OK" beside an unreadable photo is misleading: the quality line only counts when the text read
    if str((ver.get("checks") or {}).get("document_legible", "PASS")).upper() == "FAIL" \
            or (body.get("capture") or {}).get("retake_recommended"):
        row.right = [r for r in row.right if r != checks_words.get("scan_quality", "scan quality")]

    owners = set()
    codes = list(ver.get("reason_codes") or [])
    for e in body.get("errors") or []:
        if not (isinstance(e, dict) and e.get("code")):
            continue
        code = e["code"]
        # the API sends "Required fields missing: [...]" under DOCUMENT_PROCESSING_ERROR: that is a field the card
        # did not show / OCR did not read, not a crash (2026-12-15: the report said "The API failed while processing")
        if code == "DOCUMENT_PROCESSING_ERROR" and "required field" in str(e.get("message") or "").lower():
            code = "REQUIRED_FIELD_MISSING"
        codes.append(code)
    row.codes = list(dict.fromkeys(codes))
    areas = cfg.get("check_areas") or {}
    row.areas = [areas[c] for c in row.failed_checks if c in areas]
    for code in dict.fromkeys(codes):
        info = reasons.get(code)
        if code == "DOCUMENT_PROCESSING_ERROR":     # the API's own message says what stopped it (e.g. a field not read)
            said = next((e.get("message") for e in body.get("errors") or [] if isinstance(e, dict) and e.get("code") == code), "")
            if said.startswith("Required fields missing"):
                continue                              # already reported by REQUIRED_FIELD_MISSING, in plainer words
        if info:
            row.wrong.append(info["meaning"])
            row.fixes.append(info["fix"])
            owners.add(info.get("whose", "either"))
        else:
            row.wrong.append(code.replace("_", " ").capitalize())
            row.fixes.append(f"Unknown reason '{code}': ask the developer what it means.")
            owners.add("either")
    for s in ver.get("reasons") or []:
        if s and s not in row.wrong:
            row.wrong.append(str(s))

    if row.result == "SUCCESS":
        row.missing = [f for f in doc_cfg.get("required") or [] if f not in row.fields]
        for f, pat in (doc_cfg.get("formats") or {}).items():
            if f in row.fields and not re.search(pat, _norm(row.fields[f]) if f.endswith("number") else
                                                 str(row.fields[f]).strip().upper()):
                row.format_problems.append(f"{f} = '{row.fields[f]}' does not look like a valid {f}")
        dpat = [re.compile(p) for p in cfg.get("date_formats") or []]
        for f in cfg.get("date_fields") or []:
            if f in row.fields and dpat and not any(p.search(str(row.fields[f]).strip()) for p in dpat):
                row.format_problems.append(f"{f} = '{row.fields[f]}' is not a date")
        if row.missing or row.format_problems:
            row.areas.append(f"field extraction: app/agents/document_agent/fields/ ({row.slot.lower()})")
        if row.missing:
            row.wrong.append("Fields not read: " + ", ".join(row.missing))
            row.fixes.append("SUCCESS but required fields missing: field extraction needs a fix for this layout.")
            owners.add("system")
        if row.format_problems:
            row.wrong += row.format_problems
            row.fixes.append("A field was read wrongly: check it against the card; OCR / field rules need a fix.")
            owners.add("system")
        if row.fields:
            row.right.append(f"{len(row.fields)} field(s) read")

    if expected is not None:
        want = str(expected.get("expected_result") or "").strip().upper()
        row.expected_result = want
        if want and want != row.result:
            row.mismatches.append(f"result: expected {want}, got {row.result}")
        for k, v in expected.items():
            if k in ("file", "expected_result") or v in (None, ""):
                continue
            got = row.fields.get(k)
            same = (_date_digits(got) == _date_digits(v)) if k in (cfg.get("date_fields") or []) else \
                (_norm(got) == _norm(v))
            if not same:
                row.mismatches.append(f"{k}: expected '{v}', got '{got if got is not None else '(not read)'}'")
        if row.mismatches:
            row.wrong = row.mismatches + row.wrong
            row.fixes.insert(0, "Does not match the expected answer: the API needs a fix for this file.")
            owners.add("system")

    if row.error and row.http and 400 <= row.http < 500:
        row.wrong.insert(0, row.error)                  # the API answered and refused the file, with its reason
        row.fixes.insert(0, "Upload a good copy of the file.")
        owners.add("document")
    elif row.error:
        row.wrong.insert(0, row.error)
        row.fixes.insert(0, "The API did not answer: check the URL / that the server is running / the token.")
        owners.add("system")

    row.whose = ("System (API)" if "system" in owners else
                 "Document" if owners == {"document"} else
                 "Check the file" if owners else "")
    if expected is not None and not row.error:
        row.verdict = "OK" if not row.mismatches else "PROBLEM"
    elif row.error or row.result in ("FAILED",) or row.result.startswith("HTTP"):
        row.verdict = "PROBLEM"
    elif row.result == "SUCCESS":
        row.verdict = "OK" if not (row.missing or row.format_problems) else "PROBLEM"
    elif owners == {"document"}:
        row.verdict = "CHECK (document issue)"
    else:
        row.verdict = "CHECK"
    if row.verdict == "OK" and not row.fixes:
        row.fixes = ["-"]
    row.areas = list(dict.fromkeys(row.areas))


# ---------------------------------------------------------------------------------------------------- running ------
def load_expected(path: Path | None) -> dict[str, dict]:
    if not path:
        return {}
    rows: list[dict] = []
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        ws = load_workbook(path, read_only=True, data_only=True).active
        it = ws.iter_rows(values_only=True)
        head = [str(h or "").strip().lower() for h in next(it)]
        rows = [dict(zip(head, r)) for r in it if any(c not in (None, "") for c in r)]
    else:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            rows = [{str(k).strip().lower(): v for k, v in r.items()} for r in csv.DictReader(fh)]
    return {Path(str(r.get("file") or "")).name.lower(): r for r in rows if r.get("file")}


def files_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in FILE_TYPES)


def run(files: list[Path], slot: str, url: str = DEFAULT_URL, token: str = "", expected: dict[str, dict] | None = None,
        workers: int = 1, progress: Callable[[int, int, Row], None] | None = None) -> list[Row]:
    cfg = rules()
    expected = expected or {}
    out: list[Row | None] = [None] * len(files)

    def one(i: int, p: Path) -> None:
        row = Row(file=p.name, slot=slot, path=str(p))
        row.http, body, row.seconds, row.error = call_api(p, slot, url, token)
        judge(row, body, cfg, expected.get(p.name.lower()) if expected else None)
        out[i] = row

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, i, p) for i, p in enumerate(files)]
        for f, i in zip(futures, range(len(files))):
            f.result()
            done += 1
            if progress:
                progress(done, len(files), out[i])
    return [r for r in out if r is not None]


# ----------------------------------------------------------------------------------------------------- excel -------
def write_excel(rows: list[Row], path: Path, *, slot: str, url: str, folder: str = "") -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    fills = {"OK": "C6EFCE", "PROBLEM": "FFC7CE", "CHECK": "FFEB9C", "SUCCESS": "C6EFCE", "REVIEW": "FFEB9C",
             "REJECTED": "FFC7CE", "FAILED": "FFC7CE"}
    bold = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="1F4E78")
    wrap = Alignment(wrap_text=True, vertical="top")

    def fill_for(text: str) -> PatternFill | None:
        key = next((k for k in fills if str(text).upper().startswith(k)), None)
        return PatternFill("solid", fgColor=fills[key]) if key else None

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    n = len(rows) or 1
    count = lambda pred: sum(1 for r in rows if pred(r))  # noqa: E731
    secs = sorted(r.seconds for r in rows) or [0]
    summary = [
        ("Report", f"{slot} test"), ("When", datetime.now().strftime("%d %b %Y %H:%M")), ("API", url),
        ("Folder", folder), ("Files tested", len(rows)),
        ("OK", f"{count(lambda r: r.verdict == 'OK')} ({100 * count(lambda r: r.verdict == 'OK') // n}%)"),
        ("PROBLEM (API needs a fix)", count(lambda r: r.verdict == "PROBLEM")),
        ("CHECK (look at the file)", count(lambda r: r.verdict.startswith("CHECK"))),
        ("API said SUCCESS", count(lambda r: r.result == "SUCCESS")),
        ("API said REVIEW", count(lambda r: r.result == "REVIEW")),
        ("API said REJECTED", count(lambda r: r.result == "REJECTED")),
        ("API errors / FAILED", count(lambda r: r.result == "FAILED" or bool(r.error))),
        ("Average time (s)", round(sum(secs) / n, 1)), ("Slowest (s)", round(secs[-1], 1)),
    ]
    if any(r.expected_result or r.mismatches for r in rows):
        summary.insert(5, ("Matched expected answers", f"{count(lambda r: not r.mismatches)} of {len(rows)}"))
    for i, (k, v) in enumerate(summary, 1):
        ws.cell(i, 1, k).font = Font(bold=True)
        ws.cell(i, 2, v)
    top: dict[str, int] = {}
    for r in rows:
        for w in r.wrong:
            top[w] = top.get(w, 0) + 1
    start = len(summary) + 2
    ws.cell(start, 1, "Most common problems").font = Font(bold=True)
    for j, (w, c) in enumerate(sorted(top.items(), key=lambda x: -x[1])[:10], start + 1):
        ws.cell(j, 1, w)
        ws.cell(j, 2, c)
    ws.column_dimensions["A"].width = 38
    ws.column_dimensions["B"].width = 60

    rs = wb.create_sheet("Results")
    cols = ["#", "File", "Verdict", "API result", "Document detected", "Time (s)", "Fields read", "What is right",
            "What is wrong", "Whose problem", "Fix needed", "Expected result"]
    widths = [5, 30, 18, 12, 18, 9, 42, 34, 50, 16, 55, 14]
    for j, (c, w) in enumerate(zip(cols, widths), 1):
        cell = rs.cell(1, j, c)
        cell.font, cell.fill = bold, head_fill
        rs.column_dimensions[get_column_letter(j)].width = w
    for i, r in enumerate(rows, 2):
        vals = [i - 1, r.file, r.verdict, r.result, r.detected, round(r.seconds, 1),
                "\n".join(f"{k}: {v}" for k, v in r.fields.items()), "\n".join(r.right),
                "\n".join(r.wrong) or "-", r.whose or "-", "\n".join(dict.fromkeys(r.fixes)) or "-",
                r.expected_result or "-"]
        for j, v in enumerate(vals, 1):
            cell = rs.cell(i, j, v)
            cell.alignment = wrap
        for j in (3, 4):
            f = fill_for(rs.cell(i, j).value)
            if f:
                rs.cell(i, j).fill = f
    rs.freeze_panes = "C2"
    rs.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(rows) + 1}"

    fs = wb.create_sheet("Field details")
    for j, c in enumerate(["File", "Field", "Value read", "Expected", "OK?"], 1):
        cell = fs.cell(1, j, c)
        cell.font, cell.fill = bold, head_fill
    i = 2
    for r in rows:
        mism = {m.split(":")[0]: m for m in r.mismatches}
        for k, v in r.fields.items():
            ok = "NO" if k in mism or any(p.startswith(k + " ") for p in r.format_problems) else "yes"
            exp = mism[k].split("expected '")[1].split("'")[0] if k in mism and "expected '" in mism[k] else ""
            for j, val in enumerate([r.file, k, str(v), exp, ok], 1):
                fs.cell(i, j, val)
            if ok == "NO":
                fs.cell(i, 5).fill = PatternFill("solid", fgColor="FFC7CE")
            i += 1
        for k in r.missing:
            for j, val in enumerate([r.file, k, "(not read)", "", "NO"], 1):
                fs.cell(i, j, val)
            fs.cell(i, 5).fill = PatternFill("solid", fgColor="FFC7CE")
            i += 1
    for col, w in zip("ABCDE", (30, 20, 40, 30, 8)):
        fs.column_dimensions[col].width = w
    fs.freeze_panes = "A2"

    def header(sheet, names, widths_):
        for j, (c, w) in enumerate(zip(names, widths_), 1):
            cell = sheet.cell(1, j, c)
            cell.font, cell.fill = bold, head_fill
            sheet.column_dimensions[get_column_letter(j)].width = w
        sheet.freeze_panes = "A2"

    # ISSUES BY CAUSE: one line per cause -- what to fix first, where in the code, on which files
    cs = wb.create_sheet("Issues by cause", 1)
    header(cs, ["Cause (reason code / failed check)", "Meaning", "Code area to fix", "Files", "Count", "Fix"],
           [36, 40, 55, 45, 7, 55])
    reasons_cfg = rules().get("reasons") or {}
    checks_cfg, areas_cfg = rules().get("checks") or {}, rules().get("check_areas") or {}
    causes: dict[str, dict] = {}
    for r in rows:
        if r.verdict == "OK":
            continue
        keys = list(r.codes) + [f"check:{c}" for c in r.failed_checks]
        if r.missing:
            keys.append("fields_not_read:" + ",".join(r.missing))
        if r.format_problems:
            keys.append("field_read_wrong")
        if r.mismatches:
            keys.append("expected_mismatch")
        if r.error:
            keys.append("api_error")
        for k in keys:
            c = causes.setdefault(k, {"files": []})
            c["files"].append(r.file)
    for i, (k, c) in enumerate(sorted(causes.items(), key=lambda x: -len(x[1]["files"])), 2):
        if k.startswith("check:"):
            name = k[6:]
            meaning, area, fix = (checks_cfg.get(name, name) + ": FAILED", areas_cfg.get(name, "-"),
                                  "See the reason code on the same files.")
        elif k in reasons_cfg:
            meaning, area, fix = reasons_cfg[k]["meaning"], reasons_cfg[k].get("area", "-"), reasons_cfg[k]["fix"]
        elif k.startswith("fields_not_read:"):
            meaning, area, fix = ("SUCCESS but these fields were not read: " + k.split(":", 1)[1],
                                  "field extraction: app/agents/document_agent/fields/<type>.py",
                                  "Read the field on these layouts.")
        elif k == "field_read_wrong":
            meaning, area, fix = ("A field value does not have the right format", "OCR / field extraction",
                                  "Compare the value with the card; fix OCR or the field rule.")
        elif k == "expected_mismatch":
            meaning, area, fix = ("Result or a field differs from the expected answer", "see the other causes of the file",
                                  "Fix so the API returns the expected answer.")
        elif k == "api_error":
            meaning, area, fix = ("The API did not answer", "server / network", "Check the server log for the request.")
        else:
            meaning, area, fix = (k.replace("_", " ").capitalize(), "unknown code", "Ask what this code means.")
        for j, v in enumerate([k, meaning, area, ", ".join(c["files"]), len(c["files"]), fix], 1):
            cs.cell(i, j, v).alignment = wrap

    # FOR DEVELOPER: what the API said, per file, in its own words
    ds = wb.create_sheet("For developer")
    header(ds, ["File", "Slot", "API result", "Detected", "request_id", "Reason codes", "Failed checks",
                "Code area", "Classification", "OCR", "Stage times (ms)", "Fields read", "Expected vs got", "Time (s)"],
           [28, 14, 11, 16, 36, 34, 30, 50, 22, 22, 34, 45, 40, 8])
    for i, r in enumerate(rows, 2):
        vals = [r.file, r.slot, r.result, r.detected, r.request_id, "\n".join(r.codes) or "-",
                "\n".join(r.failed_checks) or "-", "\n".join(r.areas) or "-", r.classification or "-", r.ocr or "-",
                "\n".join(f"{k}: {v}" for k, v in r.stage_ms.items()) or "-",
                "\n".join(f"{k}: {v}" for k, v in r.fields.items()) or "-", "\n".join(r.mismatches) or "-",
                round(r.seconds, 1)]
        for j, v in enumerate(vals, 1):
            ds.cell(i, j, v).alignment = wrap
        f = fill_for(r.result)
        if f:
            ds.cell(i, 3).fill = f

    # RAW RESPONSES: the API's full JSON (cut at Excel's cell limit)
    raw = wb.create_sheet("Raw responses")
    header(raw, ["File", "API response (JSON)"], [30, 160])
    for i, r in enumerate(rows, 2):
        raw.cell(i, 1, r.file)
        raw.cell(i, 2, r.raw or r.error or "-").alignment = wrap

    ws.cell(1, 4, "Share this Excel with the developer: 'Issues by cause' and 'For developer' say what to fix "
                  "and where.").font = Font(italic=True, color="1F4E78")
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Test the document API on a folder and write an Excel report.")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--type", default="PAN", help="PAN / DRIVING_LICENCE / VOTER_ID / PASSPORT / AUTO")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--token", default="")
    ap.add_argument("--expected", default="", help="CSV / Excel of expected answers (optional)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    folder = Path(a.folder)
    files = files_in(folder)
    if not files:
        raise SystemExit(f"No documents found in {folder}")
    expected = load_expected(Path(a.expected)) if a.expected else {}
    rows = run(files, a.type.upper(), a.url, a.token, expected, a.workers,
               progress=lambda d, n, r: print(f"[{d}/{n}] {r.file}: {r.result} -> {r.verdict} ({r.seconds:.1f}s)"))
    out = Path(a.out) if a.out else REPORTS / f"api_test_{a.type.upper()}_{datetime.now():%Y%m%d_%H%M%S}.xlsx"
    print("Excel:", write_excel(rows, out, slot=a.type.upper(), url=a.url, folder=str(folder)))


if __name__ == "__main__":
    main()
