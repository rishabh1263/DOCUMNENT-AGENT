"""Phase 6 entry point: page dicts (Phases 1-3) -> {"transactions": [...], "transaction_summary": {...}}."""
from __future__ import annotations

import logging
from decimal import Decimal

from app.agents.bank_statement import classify_config
from app.agents.bank_statement.transactions import amounts as A
from app.agents.bank_statement.transactions import columns as C
from app.agents.bank_statement.transactions import config as cfgmod
from app.agents.bank_statement.transactions import normalize as N
from app.agents.bank_statement.transactions import rows as R
from app.agents.bank_statement.transactions import tokens as K

logger = logging.getLogger(__name__)
_UNREAD = ("NOT_PERFORMED", "FAILED", "SKIPPED")


def extract_transactions(pages: list, cfg=None) -> dict:
    cfg, ccfg = cfg or cfgmod.load(), classify_config.load()
    vocab = C.vocabulary(cfg)
    layout, open_row, raw, infos, warnings, unread = None, None, [], [], [], 0
    for page in pages:
        n = page.get("page_number") or 0
        if page.get("extraction_method") != "DIGITAL_PDF" and page.get("ocr_status") in _UNREAD:
            unread += 1
            continue
        toks = K.page_tokens(page)
        if not toks:
            infos.append({"page_number": n, "layout": None, "columns": [], "transactions": 0})
            continue
        h = K.height(toks)
        lines = K.lines(toks, 0.7 * h)
        found = C.header_layout(lines, vocab, h)
        if found:
            layout = found
        elif layout is not None:
            layout = C.Layout(layout.fields, layout.edges, "CARRIED", None, layout.notes)
        elif cfg.infer_columns:
            layout = C.infer_layout(lines, h)
        if layout is None:
            infos.append({"page_number": n, "layout": None, "columns": [], "transactions": 0})
            continue
        done, open_row, opened = R.read_page(n, lines, layout, vocab, h, open_row, cfg.max_rows - len(raw))
        raw += done
        infos.append({"page_number": n, "layout": layout.method, "columns": [f for f in layout.fields if f], "transactions": opened,
                      "notes": layout.notes})
        if len(raw) >= cfg.max_rows:
            warnings.append(f"Stopped at {cfg.max_rows} transactions (BANK_TXN_MAX_ROWS).")
            open_row = None
            break
    if open_row is not None:
        raw.append(open_row)
    if unread:
        warnings.append(f"{unread} page(s) were not read (OCR off, failed or skipped); their transactions are not included.")
    ocr_pages = {p.get("page_number") for p in pages if p.get("extraction_method") == "OCR"}
    signed = A.signed_table([{k: v for k, v in R.cells_of(r).items()} for r in raw if "amount" in r.layout.fields])
    txns, skipped = [], []
    for r in raw:
        kind, item = N.build(r, signed, cfg, ccfg, len(txns) + 1, r.page in ocr_pages)
        (txns if kind == "transaction" else skipped).append(item)
    seen: dict = {}
    for t in txns:                                          # identical rows are flagged, never dropped (a repeated page prints them twice)
        key = (t["transaction_date"], t["description"], t["debit_amount"], t["credit_amount"], t["unresolved_amount"], t["balance"])
        if key in seen and t["transaction_date"] is not None:
            t["validation_status"] = "NEEDS_REVIEW"
            t["warnings"].append(f"POSSIBLE_DUPLICATE: identical to transaction {seen[key]}.")
        else:
            seen[key] = t["sequence"]
    if not txns:
        warnings.append("No transaction table was identified in the readable pages.")
    dates = sorted(t["transaction_date"] for t in txns if t["transaction_date"])
    summary = {"total_transactions": len(txns),
               "total_debits": float(sum((Decimal(str(t["debit_amount"])) for t in txns if t["debit_amount"]), Decimal(0))),
               "total_credits": float(sum((Decimal(str(t["credit_amount"])) for t in txns if t["credit_amount"]), Decimal(0))),
               "first_transaction_date": dates[0] if dates else None, "last_transaction_date": dates[-1] if dates else None,
               "transactions_needing_review": sum(t["validation_status"] == "NEEDS_REVIEW" for t in txns),
               "transactions_with_unresolved_amount": sum(t["unresolved_amount"] is not None for t in txns),
               "pages": infos, "non_transaction_rows": skipped, "warnings": warnings}
    logger.info("transactions count=%d review=%d", len(txns), summary["transactions_needing_review"])    # counts only
    return {"transactions": txns, "transaction_summary": summary}
