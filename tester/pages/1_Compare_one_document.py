"""One document at a time: the extracted fields next to the original, to check the result by eye."""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tester  # noqa: E402

st.set_page_config(page_title="Compare one document", page_icon="🔍", layout="wide")
st.title("🔍 Compare one document")
st.caption("Upload one document: its extracted fields appear beside the original so you can check each value by eye.")

with st.sidebar:
    st.header("API")
    url = st.text_input("API URL", tester.DEFAULT_URL, key="cmp_url")
    token = st.text_input("Bearer token (leave empty when auth is off)", type="password", key="cmp_token")

labels = {k: v.get("label", k) for k, v in (tester.rules().get("documents") or {}).items()}
c1, c2 = st.columns([1, 2])
slot = c1.selectbox("Document type (the upload slot)", list(labels) + ["AUTO"], format_func=lambda k: labels.get(k, "Auto-detect"))
up = c2.file_uploader("Document", type=[x.strip(".") for x in sorted(tester.FILE_TYPES)], accept_multiple_files=False)
if not up:
    st.info("Add a document to start.")
    st.stop()

data = up.getvalue()
key = (hashlib.sha1(data).hexdigest(), slot, url)
if st.session_state.get("cmp_key") != key:
    path = Path(tempfile.mkdtemp(prefix="doc_compare_")) / up.name
    path.write_bytes(data)
    row = tester.Row(file=up.name, slot=slot, path=str(path))
    with st.spinner("Reading the document (OCR on scanned pages can take a while)..."):
        row.http, body, row.seconds, row.error = tester.call_api(path, slot, url, token)
        tester.judge(row, body, tester.rules(), None)
    st.session_state.update(cmp_key=key, cmp_row=row, cmp_body=body)
row, body = st.session_state["cmp_row"], st.session_state["cmp_body"]


@st.cache_data(show_spinner=False, max_entries=64)
def _page_png(digest: str, raw: bytes, page: int, dpi: int) -> bytes:
    import pymupdf
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        return doc[page].get_pixmap(dpi=dpi).tobytes("png")


is_pdf = up.name.lower().endswith(".pdf")
pages = 1
if is_pdf:
    import pymupdf
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pages = doc.page_count

left, right = st.columns(2, gap="medium")
with left:
    st.subheader("Original")
    ctl = st.columns([1, 1])
    page = ctl[0].number_input("Page", 1, pages, 1) if pages > 1 else 1
    zoom = ctl[1].slider("Zoom (dpi)", 60, 200, 110, 10) if is_pdf else None
    with st.container(height=820, border=True):
        if is_pdf:
            st.image(_page_png(key[0], data, int(page) - 1, int(zoom)), width="stretch")
            st.caption(f"Page {int(page)} of {pages}")
        else:
            st.image(data, width="stretch")

with right:
    v = row.verdict.split(" ")[0]
    st.subheader("Result")
    b = st.columns([2, 2, 1.4])
    b[0].badge(row.verdict or "-", color={"OK": "green", "PROBLEM": "red", "CHECK": "orange"}.get(v, "gray"))
    b[1].badge(f"API: {row.result or '-'}", color={"SUCCESS": "green", "REVIEW": "orange"}.get(row.result, "red" if row.result else "gray"))
    b[2].markdown(f"⏱ **{row.seconds:.1f}s**")
    st.markdown(f"**Detected:** {row.detected or '-'} &nbsp;&nbsp; **Slot:** {row.slot}")
    with st.container(height=740, border=True):
        if row.error:
            st.error(row.error)
        if row.fields:
            bad = {m.split(":")[0] for m in row.mismatches} | {p.split(" ")[0] for p in row.format_problems}
            st.dataframe([{"Field": k.replace("_", " ").title(), "Value": str(val), "OK?": "❌" if k in bad else "✅"} for k, val in row.fields.items()]
                         + [{"Field": k.replace("_", " ").title(), "Value": "(not read)", "OK?": "❌"} for k in row.missing],
                         hide_index=True, width="stretch")
        else:
            st.caption("No fields returned.")
        ok_col, bad_col = st.columns(2)
        ok_col.markdown("**✅ What is right**\n\n" + ("\n".join(f"- {x}" for x in row.right) or "-"))
        bad_col.markdown("**❌ What is wrong**\n\n" + ("\n".join(f"- {x}" for x in row.wrong) or "- Nothing"))
        fixes = [f for f in dict.fromkeys(row.fixes) if f and f != "-"]
        if fixes:
            (st.error if v == "PROBLEM" else st.warning)(f"🛠 **Fix needed** ({row.whose or 'check'}):\n\n" + "\n".join(f"- {f}" for f in fixes))
        with st.expander("Full API answer (JSON)"):
            st.json(body, expanded=False)
