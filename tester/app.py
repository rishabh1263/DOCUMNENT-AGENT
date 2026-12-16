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


# ------------------------------------------------------------------------------------------------- one result card --
_VERDICT_COLOR = {"OK": "green", "PROBLEM": "red", "CHECK": "orange"}
_RESULT_COLOR = {"SUCCESS": "green", "REVIEW": "orange", "REJECTED": "red", "FAILED": "red"}
_ICON = {"OK": "✅", "PROBLEM": "❌", "CHECK": "⚠️"}
_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _preview(path: str) -> None:
    p = Path(path)
    if p.suffix.lower() in _IMAGES and p.is_file():
        st.image(str(p), width="stretch")
    elif p.suffix.lower() == ".pdf" and p.is_file():
        try:
            import pymupdf as fitz  # first page as a picture

            with fitz.open(p) as doc:
                st.image(doc[0].get_pixmap(dpi=60).tobytes("png"), width="stretch")
                st.caption(f"PDF, {doc.page_count} page(s)")
        except Exception:  # noqa: BLE001
            st.markdown("### 📄 PDF")
    else:
        st.markdown("### 📄")


def render_card(r) -> None:
    v = r.verdict.split(" ")[0]
    with st.container(border=True):
        head = st.columns([5, 2, 2, 1.4])
        head[0].markdown(f"#### {_ICON.get(v, '•')} {r.file}")
        head[1].badge(r.verdict, color=_VERDICT_COLOR.get(v, "gray"))
        head[2].badge(f"API: {r.result or '-'}", color=_RESULT_COLOR.get(r.result, "gray"))
        head[3].markdown(f"📄 **{r.pages}p** ⏱ **{r.seconds:.1f}s**")
        left, right = st.columns([1, 2.4])
        with left:
            _preview(r.path)
        with right:
            st.markdown(f"**Detected:** {r.detected or '-'} &nbsp;&nbsp; **Slot:** {r.slot}"
                        + (f" &nbsp;&nbsp; **Expected:** {r.expected_result}" if r.expected_result else ""))
            if r.fields:
                bad = {m.split(":")[0] for m in r.mismatches} | {p.split(" ")[0] for p in r.format_problems}
                st.dataframe([{"Field": k.replace("_", " ").title(), "Value": str(val),
                               "OK?": "❌" if k in bad else "✅"} for k, val in r.fields.items()]
                             + [{"Field": k.replace("_", " ").title(), "Value": "(not read)", "OK?": "❌"}
                                for k in r.missing],
                             hide_index=True, width="stretch")
            else:
                st.caption("No fields returned.")
            ok_col, bad_col = st.columns(2)
            with ok_col:
                st.markdown("**✅ What is right**")
                st.markdown("\n".join(f"- {x}" for x in r.right) or "-")
            with bad_col:
                st.markdown("**❌ What is wrong**")
                st.markdown("\n".join(f"- {x}" for x in r.wrong) or "- Nothing")
            fixes = [f for f in dict.fromkeys(r.fixes) if f and f != "-"]
            if fixes:
                (st.error if v == "PROBLEM" else st.warning)(
                    f"🛠 **Fix needed** ({r.whose or 'check'}):\n\n" + "\n".join(f"- {f}" for f in fixes))
            elif v == "OK":
                st.success("No fix needed.")

@st.cache_data(show_spinner="Reading the document (OCR on scanned pages can take a while)...")
def _inspect(path: str, mtime: float):
    """Runs inspect_doc in the API's own Python (it imports the API's OCR code, which this UI's venv lacks)."""
    import json
    import subprocess
    import sys
    from types import SimpleNamespace as NS

    api_python = Path(__file__).resolve().parent.parent / ".venv" / "Scripts" / "python.exe"
    py = str(api_python if api_python.is_file() else sys.executable)
    proc = subprocess.run([py, str(Path(__file__).with_name("inspect_doc.py")), path], capture_output=True,
                          text=True, timeout=900)
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return NS(error=f"inspector failed ({py}): {(proc.stderr or proc.stdout)[-400:]}", pages=[], scores=[],
                  winner="", score=0, threshold=0)
    data["pages"] = [NS(**p) for p in data["pages"]]
    return NS(**data)


def render_text_page(rows) -> None:
    """Every page's text top to bottom, and why the document got the type it got."""
    pick = st.selectbox("Document", rows, format_func=lambda r: f"{r.file}   [{r.verdict.split(' ')[0]} / API: {r.result}] · {r.pages}p")
    if pick is None:
        return
    p = Path(pick.path)
    info = _inspect(pick.path, p.stat().st_mtime if p.exists() else 0.0)
    if info.error:
        st.error(f"Could not read the document locally: {info.error}")
        return

    st.subheader("Why this type was detected")
    st.markdown(f"**API said:** `{pick.detected or '-'}` &nbsp;&nbsp; **Local re-score of the first 2 pages:** "
                f"`{info.winner}` (score {info.score}, needs ≥ {info.threshold})")
    if pick.detected and info.winner != pick.detected:
        st.warning("The local score differs from the API's answer (the API may have used other pages, a PDF text "
                   "layer, or the requested slot). Compare the table below with the text.")
    for row in info.scores[:4]:
        with st.expander(f"{row['class']}: {row['score']}  ({len(row['hits'])} caption(s) matched)",
                         expanded=row["class"] == (pick.detected or info.winner)):
            if row["hits"]:
                st.dataframe(row["hits"], hide_index=True, width="stretch")
            else:
                st.caption("No caption of this class found in the text.")

    st.subheader("Extracted text, page by page")
    st.caption(f"{len(info.pages)} page(s). 'text layer' = read from the PDF itself; 'OCR' = read from the picture.")
    for pg in info.pages:
        with st.expander(f"Page {pg.number} — {pg.source} — {len(pg.text)} characters", expanded=len(info.pages) <= 3):
            if pg.note:
                st.caption(pg.note)
            st.code(pg.text or "(no text)", language=None, wrap_lines=True)
    st.download_button("⬇ Download all text", "\n\n".join(f"===== Page {pg.number} ({pg.source}) =====\n{pg.text}"
                                                           for pg in info.pages),
                       file_name=f"{p.stem}_text.txt", key=f"txt_{pick.file}")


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
        seen.append({"File": row.file, "Verdict": row.verdict, "API result": row.result, "Pages": row.pages, "Time (s)": round(row.seconds, 1)})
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
    st.success(f"Excel saved: {out}")
    st.download_button("⬇ Download Excel report", out.read_bytes(), file_name=out.name,
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_top")

    cards, text_tab, table = st.tabs(["📄 Per file", "🔎 Text & detection", "📋 Table"])
    with text_tab:
        render_text_page(rows)
    with cards:
        f1, f2 = st.columns([2, 3])
        show = f1.multiselect("Show", ["PROBLEM", "CHECK", "OK"], default=["PROBLEM", "CHECK", "OK"])
        find = f2.text_input("Search file name", "")
        picked = [r for r in rows if any(r.verdict.startswith(v) for v in show)
                  and find.lower() in r.file.lower()]
        # problems first, then checks, then OK -- what needs attention is on top
        order = {"PROBLEM": 0, "CHECK": 1, "OK": 2}
        picked.sort(key=lambda r: (order.get(r.verdict.split(" ")[0], 3), r.file))
        st.caption(f"{len(picked)} of {len(rows)} file(s)")
        for r in picked:
            render_card(r)
    with table:
        st.dataframe([{"File": r.file, "Verdict": r.verdict, "API result": r.result, "Detected": r.detected, "Pages": r.pages,
                       "Time (s)": round(r.seconds, 1),
                       "Fields read": ", ".join(f"{k}: {v}" for k, v in r.fields.items()),
                       "What is wrong": " | ".join(r.wrong) or "-", "Whose problem": r.whose or "-",
                       "Fix needed": " | ".join(dict.fromkeys(r.fixes)) or "-"} for r in rows],
                     width="stretch", hide_index=True)
