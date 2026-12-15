"""Streamlit front end for tester.py.   streamlit run app.py"""
from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

import tester

st.set_page_config(page_title="Document API Tester", page_icon="🧪", layout="wide")
st.title("🧪 Document API Tester")
st.caption("Pick a folder of documents, run them through the API, get an Excel report of what is right, what is wrong "
           "and what needs a fix.")

with st.sidebar:
    st.header("API")
    url = st.text_input("API URL", tester.DEFAULT_URL, key="url")
    token = st.text_input("Bearer token (leave empty when auth is off)", type="password", key="token")
    workers = st.slider("Files at a time", 1, 4, 1, help="1 = one by one (best for timing)")
    if st.button("Check API", key="check"):
        try:
            import requests

            r = requests.get(url.split("/api/")[0] + "/health", timeout=5)
            (st.success if r.status_code == 200 else st.warning)(
                "API is up" if r.status_code == 200 else f"Server answered {r.status_code}: is this the document API?")
        except Exception as exc:  # noqa: BLE001
            st.error(f"API not reachable: {exc}")

labels = {k: v.get("label", k) for k, v in (tester.rules().get("documents") or {}).items()}
c1, c2 = st.columns([1, 2])
slot = c1.selectbox("Document type (the upload slot)", list(labels) + ["AUTO"],
                    format_func=lambda k: labels.get(k, "Auto-detect"))
source = c2.radio("Documents from", ["A folder on this computer", "Upload files"], horizontal=True)

files: list[Path] = []
folder = ""
if source == "A folder on this computer":
    folder = st.text_input("Folder path", placeholder=r"D:\test_docs\pan", key="folder")
    if folder and Path(folder).is_dir():
        files = tester.files_in(Path(folder))
        st.info(f"{len(files)} document(s) found in the folder (jpg / png / pdf ...)")
    elif folder:
        st.warning("Folder not found.")
else:
    ups = st.file_uploader("Documents", accept_multiple_files=True,
                           type=[x.strip(".") for x in sorted(tester.FILE_TYPES)])
    if ups:
        tmp = Path(tempfile.mkdtemp(prefix="doc_api_test_"))
        for u in ups:
            (tmp / u.name).write_bytes(u.getbuffer())
        files = tester.files_in(tmp)
        folder = str(tmp)

with st.expander("Expected answers (optional) — to check right vs wrong exactly"):
    st.markdown("A CSV / Excel with a **file** column, optionally **expected_result** (SUCCESS / REVIEW / REJECTED) and "
                "any field columns (e.g. `pan_number`, `name`, `date_of_birth`). Without it, the report judges from "
                "the API's own checks and the field formats.")
    exp_up = st.file_uploader("Expected answers file", type=["csv", "xlsx"])
    expected = {}
    if exp_up:
        p = Path(tempfile.mkdtemp()) / exp_up.name
        p.write_bytes(exp_up.getbuffer())
        expected = tester.load_expected(p)
        st.success(f"{len(expected)} expected row(s) loaded")

if st.button("▶ Run test", type="primary", disabled=not files, key="run"):
    bar = st.progress(0.0, text="Starting...")
    live = st.empty()
    seen: list[dict] = []

    def progress(done: int, total: int, row: tester.Row) -> None:
        bar.progress(done / total, text=f"{done}/{total}: {row.file} -> {row.result} ({row.seconds:.1f}s)")
        seen.append({"File": row.file, "Verdict": row.verdict, "API result": row.result, "Time (s)": round(row.seconds, 1)})
        live.dataframe(seen, width="stretch", hide_index=True)

    rows = tester.run(files, slot, url, token, expected, workers, progress)
    out = Path(folder or tempfile.gettempdir()) / f"api_test_{slot}_{datetime.now():%Y%m%d_%H%M}.xlsx"
    try:
        tester.write_excel(rows, out, slot=slot, url=url, folder=folder)
    except PermissionError:
        out = Path(tempfile.gettempdir()) / out.name
        tester.write_excel(rows, out, slot=slot, url=url, folder=folder)
    st.session_state["report"] = (rows, out)

if "report" in st.session_state:
    rows, out = st.session_state["report"]
    n = len(rows) or 1
    ok = sum(r.verdict == "OK" for r in rows)
    prob = sum(r.verdict == "PROBLEM" for r in rows)
    chk = sum(r.verdict.startswith("CHECK") for r in rows)
    m = st.columns(5)
    m[0].metric("Files", len(rows))
    m[1].metric("OK", f"{ok} ({100 * ok // n}%)")
    m[2].metric("Problem (API fix)", prob)
    m[3].metric("Check the file", chk)
    m[4].metric("Avg time (s)", round(sum(r.seconds for r in rows) / n, 1))
    st.dataframe([{"File": r.file, "Verdict": r.verdict, "API result": r.result, "Detected": r.detected,
                   "Time (s)": round(r.seconds, 1), "Fields read": ", ".join(f"{k}: {v}" for k, v in r.fields.items()),
                   "What is wrong": " | ".join(r.wrong) or "-", "Whose problem": r.whose or "-",
                   "Fix needed": " | ".join(dict.fromkeys(r.fixes)) or "-"} for r in rows],
                 width="stretch", hide_index=True)
    st.success(f"Excel saved: {out}")
    st.download_button("⬇ Download Excel report", out.read_bytes(), file_name=out.name,
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
