"""
Phase 4 scoring: a pure function from evidence + facts + config to the `document_classification` object.
No I/O, no text handling, deterministic: the same evidence always gives the same answer.

Points = weight x credit x OCR factor. The score is points / total weight x 100, so thresholds keep their meaning if
the weights are changed. Safeguards sit on top of the score (reasons are always listed):
  1. PASS needs BOTH transaction evidence AND account/statement evidence. Generic banking words, a letterhead or an
     account number alone can reach a high score but never a PASS.
  2. No transaction evidence at all: FAIL when the pages were read well (a letter, invoice or advert that merely
     mentions a bank); REVIEW when pages were unread or OCR was weak (we may simply not have seen the table).
  3. Strong conflicting evidence (invoice / letter / advert / payslip markers) lowers the verdict one step. It cannot
     FAIL a document that clearly has transaction evidence: that goes to REVIEW.
  4. Missing IFSC, branch, holder name, opening/closing balance or an unknown bank never lower the verdict by
     themselves; they only cost their own points.
"""
from __future__ import annotations

from app.agents.bank_statement.classify_config import Config
from app.agents.bank_statement.evidence import CONFLICT, DETECTED, MISSING, POSSIBLE, Evidence

PASS, REVIEW, FAIL = "PASS", "REVIEW", "FAIL"
_TYPES = {PASS: "BANK_STATEMENT", REVIEW: "POSSIBLE_BANK_STATEMENT", FAIL: "NOT_BANK_STATEMENT"}


def _ocr_credit(ev: Evidence, cfg: Config) -> tuple:
    """(credit after OCR scaling, status, note). Text-layer evidence (ocr None) is exact and unscaled."""
    credit, status, note = ev.credit, ev.status, ""
    if ev.status == MISSING or ev.ocr is None or ev.ocr >= cfg.ocr_full:
        return credit, status, note
    if ev.ocr < cfg.ocr_min:
        return min(credit, cfg.partial_credit), (POSSIBLE if status == DETECTED else status), \
            f" OCR confidence {ev.ocr:.2f} is low, so credit is capped at partial and this needs review."
    scale = cfg.partial_credit + (1 - cfg.partial_credit) * (ev.ocr - cfg.ocr_min) / (cfg.ocr_full - cfg.ocr_min)
    return credit * scale, status, f" Credit reduced because OCR confidence is {ev.ocr:.2f}."


def _row(ev: Evidence, cfg: Config) -> dict:
    weight = float(cfg.weights.get(ev.name, 0))
    credit, status, note = _ocr_credit(ev, cfg)
    return {"indicator_name": ev.name, "expected_evidence": ev.expected, "detected": ev.status != MISSING,
            "detected_value": ev.value, "detection_status": status, "confidence": round(ev.confidence, 2),
            "ocr_confidence": None if ev.ocr is None else round(ev.ocr, 2),
            "points_awarded": round(weight * credit, 2), "maximum_points": weight,
            "evidence_pages": ev.pages, "explanation": ev.explanation + note}


def score(evidence: list, facts: dict, cfg: Config) -> dict:
    rows = [_row(e, cfg) for e in evidence]
    by = {r["indicator_name"]: r for r in rows}
    total_weight = sum(r["maximum_points"] for r in rows) or 1.0
    total = round(sum(r["points_awarded"] for r in rows) / total_weight * 100, 1)
    reasons, conflicts = [], []

    verdict = PASS if total >= cfg.pass_threshold else REVIEW if total >= cfg.review_threshold else FAIL
    reasons.append(f"Score {total} against PASS >= {cfg.pass_threshold:g} and REVIEW >= {cfg.review_threshold:g}.")

    seen = lambda n: by[n]["detection_status"] != MISSING            # noqa: E731
    tx_evidence = (facts["rows"] >= cfg.min_rows or facts["chain"] >= cfg.min_chain
                   or (by["transaction_dates"]["detection_status"] == DETECTED
                       and (seen("debit_credit") or seen("running_balance"))))
    stmt_evidence = (by["statement_terms"]["detection_status"] == DETECTED or seen("account_number")
                     or by["ifsc"]["detection_status"] == DETECTED)
    unread, low_ocr = facts["pages_unread"], (facts["ocr_confidence"] is not None and facts["ocr_confidence"] < cfg.ocr_min)

    if facts["lines"] == 0:
        verdict = REVIEW if unread else FAIL
        reasons.append("No readable text was found" + (f"; {unread} page(s) were not read by OCR." if unread else "."))
    else:
        if not tx_evidence and verdict != FAIL:
            verdict = REVIEW if (unread or low_ocr) else FAIL
            reasons.append("No meaningful transaction evidence (rows, dates with debit/credit, or a balance chain): "
                           "bank wording alone does not make a bank statement"
                           + (" (some pages were unread or poorly read, so it goes to review)." if verdict == REVIEW else "."))
        if verdict == PASS and not (tx_evidence and stmt_evidence):
            verdict = REVIEW
            reasons.append("The score is high but transaction evidence and account/statement evidence are not both present.")

    for c in facts["conflicts"]:
        conflicts.append(f"{c['kind'].replace('_', ' ').title()} markers found: {', '.join(c['markers'])}"
                         + (" (strong)." if c["strong"] else " (weak)."))
    strong = any(c["strong"] for c in facts["conflicts"]) or len(facts["conflicts"]) >= 2
    # many rows whose balances follow each other cannot be an invoice or a letter: one stray marker is only reported
    if strong and len(facts["conflicts"]) == 1 and len(facts["conflicts"][0]["markers"]) == 1 and facts["rows"] >= cfg.full_rows and facts["chain"] >= cfg.min_chain:
        strong = False
        reasons.append("A document-type marker was found but the table is a reconciling transaction table, so it only lowers confidence.")
    if strong and verdict != FAIL:
        verdict = REVIEW if verdict == PASS else (REVIEW if tx_evidence else FAIL)
        reasons.append("Strong conflicting evidence suggests another kind of document; the verdict was lowered one step.")
    for r in rows:
        if r["detection_status"] == CONFLICT:
            conflicts.append(f"{r['indicator_name']}: {r['explanation']}")

    if unread and facts["lines"]:
        reasons.append(f"{unread} of {facts['pages_total']} page(s) were not read (OCR off, failed or skipped); the result uses the pages that were read.")
    if low_ocr:
        reasons.append(f"Average OCR confidence is low ({facts['ocr_confidence']:.2f}); read evidence is less reliable.")

    positive = [f"{r['indicator_name']}: {r['detected_value'] or r['detection_status']} ({r['detection_status']})"
                for r in rows if r["detection_status"] in (DETECTED, POSSIBLE) and r["maximum_points"] > 0]
    missing = [r["indicator_name"] for r in rows if r["detection_status"] == MISSING and r["maximum_points"] > 0]

    base = total / 100 if verdict == PASS else (100 - total) / 100 if verdict == FAIL else 0.5
    if conflicts:
        base *= 0.8
    if facts["pages_total"]:
        base *= 1 - 0.5 * unread / facts["pages_total"]
    return {"document_type": _TYPES[verdict], "classification": verdict, "total_score": total,
            "classification_confidence": round(max(0.0, min(1.0, base)), 2),
            "ocr_confidence": facts["ocr_confidence"], "positive_evidence": positive,
            "missing_indicators": missing, "conflicting_indicators": conflicts, "reasons": reasons,
            "recommended_action": _action(verdict, missing, conflicts, unread), "indicators": rows}


def _action(verdict: str, missing: list, conflicts: list, unread: int) -> str:
    if verdict == PASS:
        return "Proceed to account and transaction extraction."
    if verdict == REVIEW:
        why = ("run OCR on the unread pages and re-submit" if unread else
               "check the flagged conflicts" if conflicts else
               f"confirm manually (missing: {', '.join(missing[:4])})" if missing else "confirm manually")
        return f"Send to manual review: {why}."
    return "Do not process as a bank statement; ask the applicant for a statement showing the account and its transactions."
