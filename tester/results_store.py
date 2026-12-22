"""Keep test results in one place that is updated, never duplicated.

    results/<Document type>/passed/<file>          copies of documents that passed
                           /review/<file>          copies of documents the API sent to manual review
                           /failed/<file>          copies of documents that were rejected or errored
                           /<Document type>.xlsx   sheets "Passed" (fields read), "Review" and "Failed" (what went wrong)

A file is identified by its name. Testing it again replaces its copy and its Excel row, and removes it from wherever it
was before (another status or another document type), so it appears exactly once.
"""
from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

PASSED, REVIEW, FAILED = "passed", "review", "failed"
UNKNOWN = "Unknown"
_UNKNOWN_CODES = {"", "UNKNOWN", "UNRECOGNISED", "UNRECOGNIZED", "OTHER", "NONE"}


def _key(code: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(code or "").upper())


def type_name(detected: str, labels: dict) -> str:
    """Folder name for a detected type code: its label from rules.yaml, else the code in plain words."""
    if _key(detected) in _UNKNOWN_CODES:
        return UNKNOWN
    for code, label in labels.items():
        if _key(code) == _key(detected):
            return re.sub(r'[<>:"/\\|?*]', "", label).strip()
    return re.sub(r'[<>:"/\\|?*]', "", str(detected).replace("_", " ").title()).strip() or UNKNOWN


def judge(row, labels: dict) -> dict:
    """-> {folder, passed, problem, reason, fix}: short, one line each."""
    folder = type_name(row.detected, labels)
    if row.result == "SUCCESS" and row.verdict == "OK":
        return {"folder": folder, "passed": True}
    wrong = [w for w in dict.fromkeys(row.wrong) if w]
    wrong = [w for w in wrong if not w.endswith(": FAILED")] or wrong       # the plain reasons beat "check X: FAILED" lines
    fix = next((f for f in dict.fromkeys(row.fixes) if f and f != "-"), "")
    wanted = labels.get(row.slot) if row.slot and row.slot != "AUTO" else None
    # the API asks a person to look, or it passed but a field looks odd (format / not read): a person decides, not a failure
    if (row.result == "REVIEW" or (row.result == "SUCCESS" and (row.missing or row.format_problems) and not row.mismatches)) and not row.error:
        return {"folder": folder if folder != UNKNOWN or not wanted else type_name(row.slot, labels), "detected": folder,
                "passed": False, "review": True, "problem": "Needs review",
                "reason": ("; ".join(wrong[:2]) or "The API sent it to manual review")[:220], "fix": fix[:160]}
    if row.error and 400 <= (row.http or 0) < 500:
        problem, reason = "Unusable file", row.error          # corrupt / password-protected / empty / wrong format
    elif row.error or row.result.startswith("HTTP") or row.result == "FAILED":
        problem, reason = "API error", row.error or (wrong[0] if wrong else f"API answered {row.result}")
    elif folder == UNKNOWN:
        problem, reason = "Unknown type", "The document type could not be recognised" + (f" (expected {wanted})" if wanted else "")
    elif wanted and _key(row.detected) != _key(row.slot):
        problem, reason = "Different type", f"Uploaded as {wanted}, detected as {folder}"
    else:
        problem, reason = "Same type, failed", "; ".join(wrong[:2]) or f"API result {row.result}"
    # a failed file is kept under the type it was uploaded as (so nothing goes missing from that folder); "Detected as" says what the API saw
    return {"folder": type_name(row.slot, labels) if wanted else folder, "detected": folder, "passed": False,
            "problem": problem, "reason": reason[:220], "fix": fix[:160]}


# --------------------------------------------------------------------------------------------------- excel ---------
def _load(path: Path) -> dict:
    out = {"Passed": [], "Review": [], "Failed": []}
    if not path.is_file():
        return out
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True, data_only=True)
    for name in out:
        if name in wb.sheetnames:
            it = wb[name].iter_rows(values_only=True)
            head = next(it, None)
            if head:
                out[name] = [dict(zip(head, r)) for r in it if r and r[0]]
    wb.close()
    return out


def _write(path: Path, data: dict) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = Workbook()
    wb.remove(wb.active)
    for name, fill in (("Passed", "C6EFCE"), ("Review", "FFEB9C"), ("Failed", "FFC7CE")):
        rows = data[name]
        ws = wb.create_sheet(name)
        lead = ["File"] if name == "Passed" else ["File", "Problem", "Reason", "Fix"]
        tail = ["Time (s)", "Checked on"]
        heads = lead + sorted({h for r in rows for h in r} - set(lead) - set(tail), key=lambda h: [x for r in rows for x in r].index(h)) + tail
        ws.append(heads)
        for r in rows:
            ws.append([r.get(h) for h in heads])
        for c in ws[1]:
            c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor=fill)
        for i, h in enumerate(heads, 1):
            w = max([len(str(h))] + [len(str(r.get(h) or "")) for r in rows[:200]])
            ws.column_dimensions[get_column_letter(i)].width = min(max(w + 2, 12), 70)
            for cell in ws[get_column_letter(i)][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "B2"
    wb.save(path)


# ---------------------------------------------------------------------------------------------------- save ---------
def save(rows: list, root: Path, labels: dict) -> list[dict]:
    """Store the rows under root. -> one dict per file: file, folder, status, problem, reason (for display), plus 'warning'."""
    root.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    data = {d: _load(next(iter(d.glob("*.xlsx")), d / "x")) for d in root.iterdir() if d.is_dir()}
    changed: set = set()
    shown = []
    for row in rows:
        name, j = row.file, judge(row, labels)
        dest_dir = root / j["folder"]
        status = PASSED if j["passed"] else REVIEW if j.get("review") else FAILED
        # drop every earlier trace of this file name: files and Excel rows, in every type folder
        for d in [p for p in root.iterdir() if p.is_dir()]:
            for sub in (PASSED, REVIEW, FAILED):
                old = d / sub / name
                if old.is_file() and not (d == dest_dir and sub == status):
                    old.unlink()
            tables = data.setdefault(d, {"Passed": [], "Review": [], "Failed": []})
            for sheet in tables:
                keep = [r for r in tables[sheet] if str(r.get("File", "")).lower() != name.lower()]
                if len(keep) != len(tables[sheet]):
                    tables[sheet], _ = keep, changed.add(d)
        (dest_dir / status).mkdir(parents=True, exist_ok=True)
        src = Path(row.path)
        if src.is_file():
            shutil.copy2(src, dest_dir / status / name)
        tables = data.setdefault(dest_dir, {"Passed": [], "Review": [], "Failed": []})
        if j["passed"]:
            tables["Passed"].append({"File": name, **{k.replace("_", " ").title(): v for k, v in row.fields.items()}, "Time (s)": round(row.seconds, 1), "Checked on": now})
        else:
            tables["Review" if j.get("review") else "Failed"].append({"File": name, "Problem": j["problem"], "Reason": j["reason"], "Fix": j["fix"],
                                     "Detected as": j["detected"], "Time (s)": round(row.seconds, 1), "Checked on": now})
        changed.add(dest_dir)
        shown.append({"File": name, "Saved to": f"{j['folder']}/{status}", "Problem": j.get("problem", ""), "Detected as": j.get("detected", j["folder"]), "Reason": j.get("reason", ""), "Time (s)": round(row.seconds, 1)})
    for d in changed:
        target = d / f"{d.name}.xlsx"
        try:
            _write(target, data[d])
        except PermissionError:
            for s in shown:
                s["Reason"] = (s["Reason"] + " | " if s["Reason"] else "") + f"close {target.name} in Excel to update it"
    return shown
