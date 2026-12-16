"""
Phase 5: the four bank-account fields (bank name, IFSC, branch name, account number) from the text of Phases 1-3.

Each extractor is independent: it gathers CANDIDATES (labelled or positional), scores them, and either selects one or
reports why it did not. Rules that apply to all of them:
  * nothing ambiguous is dropped: every candidate, including rejected ones with the reason, is listed in `candidates`;
  * two different plausible values are MULTIPLE_CANDIDATES, never a coin toss; weak evidence is NEEDS_REVIEW;
  * extraction confidence (how sure we are it is this field) is separate from `validation_status` (does it look valid);
  * no bank-specific logic; no directory lookup, so a well-formed IFSC is never called "active" or "registered".
It reuses Phase 4's page view (evidence.build_doc), alias table and OCR thresholds. No transactions, periods or balances.
"""
from __future__ import annotations

import logging
import os
import re

from app.agents.bank_statement import classify_config
from app.agents.bank_statement import evidence as E

logger = logging.getLogger(__name__)
EXTRACTED, NOT_FOUND, NEEDS_REVIEW, MULTIPLE, INVALID = "EXTRACTED", "NOT_FOUND", "NEEDS_REVIEW", "MULTIPLE_CANDIDATES", "INVALID_FORMAT"


# ---- settings (env; defaults here) ---------------------------------------------------------------------------
def _env(name: str, default, cast=float):
    try:
        return cast(os.getenv(name, "").strip()) if os.getenv(name, "").strip() else default
    except ValueError:
        logger.warning("%s has an invalid value; using %s", name, default)
        return default


def settings() -> dict:
    return {"enabled": os.getenv("BANK_FIELDS_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"),
            "min_conf": _env("BANK_FIELDS_MIN_CONFIDENCE", 0.75),
            "min_digits": _env("BANK_FIELDS_ACCOUNT_MIN_DIGITS", 9, int), "max_digits": _env("BANK_FIELDS_ACCOUNT_MAX_DIGITS", 18, int),
            "stop_words": tuple(w.strip().upper() for w in os.getenv("BANK_FIELDS_BRANCH_STOP_WORDS_EXTRA", "").split(",") if w.strip())}


# ---- shared pieces -------------------------------------------------------------------------------------------
def _cand(value, line, method, conf, labelled=False, original=None, normalized=None, validation="NOT_VALIDATED", rejected=None, warnings=None):
    return {"value": value, "original": original or value, "normalized": normalized, "line": line, "method": method,
            "conf": conf, "labelled": labelled, "validation": validation, "rejected": rejected, "warnings": list(warnings or [])}


def _ocr_factor(line, ccfg) -> tuple:
    c = line.conf
    if c >= ccfg.ocr_full:
        return 1.0, None
    if c < ccfg.ocr_min:
        return 0.5, f"OCR confidence {c:.2f} is low; the value may be misread."
    return ccfg.partial_credit + (1 - ccfg.partial_credit) * (c - ccfg.ocr_min) / (ccfg.ocr_full - ccfg.ocr_min), None


def _public(c: dict) -> dict:
    ln = c["line"]
    return {"value": c["original"], "source_text": ln.text, "page_number": ln.page, "confidence": round(c["conf"], 2),
            "labelled": c["labelled"], "rejected_reason": c["rejected"]}


def _result(name, status, chosen=None, cands=None, explanation="", warnings=None, validation="NOT_VALIDATED") -> dict:
    ln = chosen["line"] if chosen else None
    return {"field_name": name, "extraction_status": status,
            "extracted_value": chosen["original"] if chosen else None,
            "normalized_value": chosen["normalized"] if chosen else None,
            "source_text": ln.text if ln else None, "page_number": ln.page if ln else None,
            "bounding_box": ln.bbox if ln else None, "extraction_method": chosen["method"] if chosen else None,
            "confidence": round(chosen["conf"], 2) if chosen else 0.0,
            "validation_status": chosen["validation"] if chosen else validation,
            "warnings": list(warnings or []) + (chosen["warnings"] if chosen else []), "explanation": explanation,
            "candidates": [_public(c) for c in (cands or [])]}


def _select(name, cands, cfg, ccfg, found_what: str, validation_if_none="NOT_VALIDATED") -> dict:
    """Pick one candidate or say why not. `cands` includes rejected ones (kept for the audit trail)."""
    ok = [c for c in cands if not c["rejected"]]
    for c in ok:                                           # extraction confidence = detector certainty x OCR factor
        factor, note = _ocr_factor(c["line"], ccfg)
        c["conf"] = round(c["conf"] * factor, 4)
        if note:
            c["warnings"].append(note)
    if not ok:
        return _result(name, NOT_FOUND, None, cands, f"No {found_what} was found.", validation=validation_if_none)
    distinct = {}
    for c in sorted(ok, key=lambda c: -c["conf"]):
        distinct.setdefault(c["normalized"] or c["value"], c)
    best = list(distinct.values())
    labelled = [c for c in best if c["labelled"]]
    if len(best) > 1:
        pool = labelled if labelled else best
        if len(pool) > 1:
            return _result(name, MULTIPLE, None, cands, f"{len(pool)} different {found_what}s were found and none is clearly the right one; "
                           "all are listed in candidates.", [f"Ambiguous: {len(pool)} candidates."], validation_if_none)
        chosen, extra = pool[0], [f"{len(best) - 1} other candidate(s) exist; this one was chosen because it is labelled."]
    else:
        chosen, extra = best[0], []
    status = EXTRACTED if chosen["conf"] >= cfg["min_conf"] and not chosen.get("review") else NEEDS_REVIEW
    why = chosen.get("why", "")
    return _result(name, status, chosen, cands, (why + (" " if why else "") + (
        "" if status == EXTRACTED else f"Confidence {chosen['conf']:.2f} is below {cfg['min_conf']:.2f}: needs manual review.")).strip(), extra)


def _span(text: str, alias: str) -> str:
    """The bank name as printed (without a label such as 'Address :'), with a trailing Ltd / Limited."""
    pat = r"\b" + r"[\W_]*".join(re.escape(w) for w in alias.split()) + r"\b(?:\s+(?:LTD|LIMITED)\b\.?)?"
    m = re.search(pat, text, re.I)
    return m.group(0).strip(" ,.") if m else text


# ---- bank name -----------------------------------------------------------------------------------------------
_BANK_LABEL = re.compile(r"^\s*bank(?:\s+name)?\s*[:\-]\s*(\S.*)$", re.I)
_NOT_BANK_VALUE = re.compile(r"\b(?:account|a/c|statement|branch|ifsc|details?)\b", re.I)


def _bank_candidates(doc, ccfg) -> list:
    table, builtin = E._alias_table(ccfg), E._alias_table(ccfg, master=False)
    cands, body = [], []
    for ln in doc.lines:
        if ln.dated or not E._bank_line_ok(ln.text):
            continue
        m = _BANK_LABEL.match(ln.text)
        labelled = bool(m and not _NOT_BANK_VALUE.search(m.group(1)))
        if not (ln.header or labelled):
            n = E._norm(ln.text)                                  # a mention outside the header: only used when there is no header name
            hit = next(((a, c) for a, c in table if a.strip() and E._has(a, n)), None)
            if hit:
                b = _cand(hit[1], ln, "BODY_DICTIONARY", 0.6, False, _span(ln.text, hit[0].strip())[:80], hit[1], "KNOWN_BANK",
                          warnings=["The name appears in the body text, not the header (the logo may be an image); confirm it is the issuing bank."])
                body.append(b)
            continue
        text = m.group(1).strip() if labelled else ln.text.strip()
        n = E._norm(text)
        hit = next(((a, c) for a, c in table if a.strip() and E._has(a, n)), None)
        if hit:
            conf = 0.97 if labelled else (0.95 if ln.idx < 4 else 0.9)
            cands.append(_cand(hit[1], ln, "LABEL_AND_DICTIONARY" if labelled else "HEADER_DICTIONARY", conf, labelled,
                               (_span(text, hit[0].strip()) if hit[0].strip() in n else hit[1])[:80], hit[1], "KNOWN_BANK"))
        elif labelled and re.search(r"[A-Za-z]{3}", text):
            cands.append(_cand(text, ln, "LABEL", 0.8, True, text[:80], None, "UNKNOWN_BANK",
                               warnings=["Not in the bank dictionary: reported as printed, not mapped to a known bank."]))
        elif len(ln.text) <= 60 and E._UNKNOWN_BANK.match(ln.text.strip()):
            cands.append(_cand(ln.text.strip(), ln, "HEADER_PATTERN", 0.7, False, ln.text.strip(), None, "UNKNOWN_BANK",
                               warnings=["Not in the bank dictionary: reported as printed, not mapped to a known bank."]))
        elif ccfg.fuzzy and ln.header:
            f = E._fuzzy_bank([ln], builtin)
            if f:
                c = _cand(ln.text.strip()[:80], ln, "HEADER_FUZZY", 0.6, False, ln.text.strip()[:80], None, "UNVERIFIED",
                          warnings=[f"Spelling resembles '{f[0]}' (OCR variation); not replaced automatically."])
                c["review"] = True
                cands.append(c)
    cands = cands or body
    for c in cands:
        c["why"] = ("The bank name was matched to the bank dictionary." if c["validation"] == "KNOWN_BANK" else
                    "A bank-like name was found that is not in the dictionary; it is reported as printed." if c["validation"] == "UNKNOWN_BANK"
                    else "A header line resembles a known bank name only by spelling.")
    return cands


# ---- IFSC ----------------------------------------------------------------------------------------------------
_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G"}
_IFSC_LOOSE = re.compile(r"[A-Z0-9]{4}[0O][A-Z0-9]{6}")
_IFSC_STRICT = re.compile(r"[A-Z]{4}0[A-Z0-9]{6}")
_OTHER_PARTY = re.compile(r"\b(?:beneficiary|payee|remitter|counter\s*party)\b", re.I)


def _ifsc_candidates(doc) -> list:
    cands = []
    for ln in doc.lines:
        if ln.dated or _OTHER_PARTY.search(ln.text):
            continue
        labelled_line = bool(re.search(r"\bIFS?C?\b|\bIFSC", ln.text, re.I))
        parts = [p.strip(".-") for p in re.split(r"[\s:;,|()/\\]+", ln.text.upper()) if p.strip(".-")]
        seen = set()
        for i, p in enumerate(parts):
            opts = [p]
            if i + 1 < len(parts) and len(p) == 4 and len(parts[i + 1]) == 7:
                opts.append(p + parts[i + 1])                              # a code the OCR split in two
            opts += [p[len(x):] for x in ("IFSCCODE", "IFSC", "IFS", "CODE") if p.startswith(x) and len(p) == len(x) + 11]
            for tok in opts:
                if tok in seen:
                    continue
                if len(tok) == 11 and _IFSC_LOOSE.fullmatch(tok) and (labelled_line or _IFSC_STRICT.fullmatch(tok)):
                    seen.add(tok)                                  # an unlabelled token must already be a valid IFSC (OCR noise is not "repaired")
                    if _IFSC_STRICT.fullmatch(tok):
                        norm, warn, conf, val = tok, [], 0.98 if labelled_line else 0.88, "VALID_FORMAT"
                    else:
                        # only the safe OCR fixes: look-alike digits in the four bank letters, O for the fifth zero
                        fixed = "".join(_TO_LETTER.get(c, c) for c in tok[:4]) + "0" + tok[5:]
                        if _IFSC_STRICT.fullmatch(fixed):
                            norm, val, conf = fixed, "VALID_FORMAT_AFTER_OCR_CORRECTION", (0.85 if labelled_line else 0.75)
                            warn = [f"Read as '{tok}'; corrected to '{fixed}' (look-alike characters). Verify against the document."]
                        else:
                            norm, val, conf, warn = None, INVALID, 0.5, ["The text is 11 characters but is not a valid IFSC."]
                elif labelled_line and 8 <= len(tok) <= 14 and re.fullmatch(r"[A-Z0-9]+", tok) and re.search(r"\d", tok) \
                        and not re.fullmatch(r"IFSC(CODE)?|IFS|CODE", tok) and i > 0 and re.search(r"IFS", " ".join(parts[:i])):
                    seen.add(tok)
                    norm, val, conf, warn = None, INVALID, 0.5, [f"The code after the IFSC label has {len(tok)} characters; an IFSC has 11."]
                else:
                    continue
                c = _cand(tok, ln, "PATTERN_AND_LABEL" if labelled_line else "PATTERN_AND_CONTEXT", conf, labelled_line, tok, norm, val, warnings=warn)
                if val == INVALID:
                    c["invalid"] = True
                elif val != "VALID_FORMAT":
                    c["review"] = True                    # an OCR-corrected code is never accepted silently
                cands.append(c)
    return cands


def _ifsc(doc, cfg, ccfg) -> dict:
    cands = _ifsc_candidates(doc)
    valid = [c for c in cands if not c.get("invalid")]
    for c in valid:
        c["why"] = "An 11-character IFSC candidate was identified and passed format validation (format only; not checked against the bank directory)."
    if not valid and cands:
        c = cands[0]
        return _result("IFSC", INVALID, c, cands, "A code was found where an IFSC is expected, but it does not have the IFSC format.")
    r = _select("IFSC", valid, cfg, ccfg, "IFSC code", "NOT_VALIDATED")
    r["candidates"] = [_public(c) for c in cands]
    return r


# ---- account number ------------------------------------------------------------------------------------------
_LABEL = re.compile(r"(?<![A-Za-z])(?:account\s*(?:no\.?|number|num\.?|#)|a\s*/\s*c\s*(?:no\.?|number|num\.?)?|acct?\.?\s*(?:no\.?|number|num\.?)?)(?![A-Za-z])", re.I)
_VALUE = re.compile(r"\s*[:\-.#]*\s*([0-9][0-9 \-]{6,30}[0-9]|[Xx*•]{2,}[Xx*•\s\-]*\d{3,4})(?![\w])")
_NO_ACCT = re.compile(r"\b(mobile|phone|contact|tel|cust(?:omer)?\s*(?:id|no|number)|cif|pan|ref(?:erence)?|utr|txn|cheque|chq|micr|pin|gstin?|aadhaa?r|crn|ucic|ifsc|loan|card)\b", re.I)
_CONT = re.compile(r"(?<![\w.,/-])(\d{9,18})(?![\w/]|[.,]\d)")
_NAME_LIKE = re.compile(r"^[A-Z][A-Z.'\-]+(?: [A-Z][A-Z.'\-]+){1,3}$")


def _acct_candidates(doc, cfg, bank_line) -> list:
    lines = [ln for ln in doc.lines if not ln.dated]
    first_page = lines[0].page if lines else 1
    cands = []
    for i, ln in enumerate(lines):
        prev = lines[i - 1].text if i and lines[i - 1].page == ln.page else ""
        found = []
        for lm in _LABEL.finditer(ln.text):
            vm = _VALUE.match(ln.text[lm.end():])
            before = ln.text[max(0, lm.start() - 25):lm.start()]
            if vm and not _NO_ACCT.search(before):
                found.append((vm.group(1).strip(), True))
                break
        if not found and re.fullmatch(r"(?:[0-9][0-9 \-]{6,30}[0-9]|[Xx*•]{2,}[Xx*•\s\-]*\d{3,4})", ln.text.strip()) \
                and len(prev) < 40 and _LABEL.search(prev) and not _NO_ACCT.search(prev):
            found.append((ln.text.strip(), True))
        if not found and ln.page == first_page and i < 40:
            found = [(m.group(1), False) for m in _CONT.finditer(ln.text)]
        for raw, labelled in found:
            digits, masked = re.sub(r"\D", "", raw), bool(re.search(r"[Xx*•]", raw))
            reason = None
            if not masked and not cfg["min_digits"] <= len(digits) <= cfg["max_digits"]:
                reason = f"{len(digits)} digits is outside the {cfg['min_digits']}-{cfg['max_digits']} account-number range"
            elif not labelled and _NO_ACCT.search(ln.text):
                reason = f"the line is labelled '{_NO_ACCT.search(ln.text).group(1)}', not an account number"
            elif not labelled and len(digits) == 10 and digits[0] in "6789":
                reason = "looks like a mobile number"
            elif not labelled and bank_line is not None and ln.page != bank_line.page:
                reason = "unlabelled and not on the first page"
            if labelled:
                conf, method = 0.95, "LABEL_AND_PATTERN"
                warns = ["Only a masked account number is printed on the statement."] if masked else []
                if len(digits) == 10 and digits[0] in "6789" and not masked:
                    warns.append("The labelled number looks like a mobile number; confirm it is the account number.")
            else:
                near_bank = bank_line is not None and 0 < ln.idx - bank_line.idx <= 5 and ln.page == bank_line.page
                adj = [x for x in lines if x.page == ln.page and abs(x.idx - ln.idx) == 1]
                near_name = any(_NAME_LIKE.match(x.text) or re.search(r"\bBRANCH\b", x.text, re.I) for x in adj)
                conf = 0.55 + (0.15 if near_bank else 0) + (0.1 if near_name else 0)
                method = "POSITION_AND_CONTEXT"
                warns = ["No 'Account No' label: chosen from its position under the bank name."
                         if near_bank else "No 'Account No' label and no supporting layout evidence."]
            c = _cand(raw, ln, method, conf, labelled, raw, None if masked else digits,
                      "MASKED_AS_PRINTED" if masked else "PLAUSIBLE_LENGTH", reason, warns)
            c["why"] = ("A labelled account number was found." if labelled else
                        "An unlabelled number was selected from its position and surrounding lines.")
            if masked:
                c["normalized"] = None
            cands.append(c)
    return cands


# ---- branch --------------------------------------------------------------------------------------------------
_BRANCH_LABEL = re.compile(r"^\s*(?:(?:home|base|account|servicing|parent)\s+)?branch(?:\s+(name|address))?\s*([:\-]?)\s*(.*)$", re.I)
_BRANCH_WORD = re.compile(r"\bBRANCH\b", re.I)
_ADDRESS_WORDS = ("ROAD", "RD", "STREET", "ST", "FLOOR", "PLOT", "NAGAR", "SECTOR", "MARG", "BUILDING", "TOWER", "FLAT",
                  "APARTMENT", "COLONY", "LANE", "BLOCK", "HOUSE", "NEAR", "OPP", "OPPOSITE", "CHAMBERS", "COMPLEX")
_HEAD_OFFICE = re.compile(r"\b(?:head|registered|corporate|regd|central)\s*(?:\.|&)?\s*office\b|\bregd\b", re.I)
_ADDR_LABEL = re.compile(r"^\s*(?:customer|communication|mailing|correspondence|permanent|residential|present|your)?\s*address\b", re.I)


def _addressy(text: str, extra: tuple) -> bool:
    words = set(re.sub(r"[^A-Z0-9 ]", " ", text.upper()).split())
    return bool(re.search(r"\b\d{6}\b", text) or sum(ch.isdigit() for ch in text) >= 3 or words & (set(_ADDRESS_WORDS) | set(extra)))


def _branch_candidates(doc, cfg, bank_line, acct_lines) -> list:
    lines = [ln for ln in doc.lines if not ln.dated]
    addr_zone = set()
    for i, ln in enumerate(lines):
        if _ADDR_LABEL.match(ln.text) and not re.match(r"\s*branch", ln.text, re.I):
            addr_zone.update((ln.page, lines[j].idx) for j in range(i, min(i + 5, len(lines))))   # a customer address block
    cands = []
    for ln in lines:
        m = _BRANCH_LABEL.match(ln.text)
        if m:
            kind, sep, value = (m.group(1) or "").lower(), m.group(2), m.group(3).strip()
            if not sep and (len(value.split()) > 4 or len(value) > 30):
                continue                                                  # "Branch or contact your manager ..." is a sentence, not a label
            if not value:
                nxt = next((x for x in lines if x.page == ln.page and x.idx == ln.idx + 1), None)
                if nxt and len(nxt.text) <= 60:
                    value, ln_used = nxt.text.strip(), nxt
                else:
                    continue
            else:
                ln_used = ln
            if re.match(r"(?:code|no\b|id\b|manager)", value, re.I) or not re.search(r"[A-Za-z]{3}", value):
                continue
            if kind == "address":
                c = _cand(value[:120], ln_used, "LABEL", 0.7, True, value[:120], None, "NOT_VALIDATED",
                          warnings=["This is the branch ADDRESS as printed, not a short branch name."])
            elif _addressy(value, cfg["stop_words"]) and len(value.split()) > 6:
                c = _cand(value[:120], ln_used, "LABEL", 0.7, True, value[:120], None, "NOT_VALIDATED",
                          warnings=["The labelled value reads like an address rather than a branch name."])
            else:
                c = _cand(value[:80], ln_used, "LABEL", 0.92, True, value[:80], value.title()[:80])
            c["why"] = "A branch label with a value was found."
            cands.append(c)
        elif ln.header and _BRANCH_WORD.search(ln.text) and len(ln.text.split()) <= 6:
            reason = None
            if (ln.page, ln.idx) in addr_zone:
                reason = "inside the customer address block"
            elif _HEAD_OFFICE.search(ln.text):
                reason = "head / registered office, not the branch"
            elif _addressy(ln.text, cfg["stop_words"]):
                reason = "looks like an address line"
            elif bank_line is not None and ln is bank_line:
                reason = "this is the bank name line"
            near = any(a.page == ln.page and abs(a.idx - ln.idx) <= 4 for a in acct_lines)
            c = _cand(ln.text.strip(), ln, "POSITION_AND_CONTEXT", 0.7 + (0.1 if near else 0), False, ln.text.strip(),
                      ln.text.strip().title(), rejected=reason,
                      warnings=["No 'Branch' label: chosen because the line names a branch in the header area."])
            c["why"] = "An unlabelled branch line was selected from its wording and position in the header."
            cands.append(c)
    return cands


# ---- masking and entry point ---------------------------------------------------------------------------------
def _mask_digits(text, min_digits: int) -> str:
    if not isinstance(text, str):
        return text
    return re.sub(rf"\d(?:[ -]?\d){{{min_digits - 1},}}", lambda m: "X" * (len(re.sub(r"\D", "", m.group(0))) - 4) + re.sub(r"\D", "", m.group(0))[-4:], text)


def _mask_account(res: dict, min_digits: int) -> dict:
    for k in ("extracted_value", "normalized_value", "source_text"):
        res[k] = _mask_digits(res[k], min_digits)
    for c in res["candidates"]:
        c["value"], c["source_text"] = _mask_digits(c["value"], min_digits), _mask_digits(c["source_text"], min_digits)
    return res


def _corroborate_bank(bank: dict, ifsc: dict) -> None:
    """A bank name found only in the body is firmer when the IFSC prefix names the same bank (a hint, not a directory check)."""
    from app.agents.passbook import ifsc as IF
    if bank["extraction_method"] != "BODY_DICTIONARY" or ifsc["extraction_status"] != EXTRACTED or not IF.available():
        return
    name = IF.bank_name((ifsc["normalized_value"] or "")[:4])
    canon = E._norm(bank["normalized_value"] or "").strip()
    if name and canon and (canon in E._norm(name) or E._norm(name).strip() in canon):
        bank["confidence"], bank["extraction_status"] = 0.85, EXTRACTED
        bank["warnings"].append("Corroborated by the IFSC prefix, which belongs to the same bank.")
        bank["explanation"] = "The bank name appears in the body text and the IFSC prefix names the same bank."


def extract_fields(pages: list, mask_value: bool = True, ccfg=None) -> dict:
    cfg, ccfg = settings(), ccfg or classify_config.load()
    doc = E.build_doc(pages)
    banks = _bank_candidates(doc, ccfg)
    bank = _select("BANK_NAME", banks, cfg, ccfg, "bank name")
    bank_line = next((c["line"] for c in banks if c["original"] == bank["extracted_value"]), None) if bank["extracted_value"] else None
    accts = _acct_candidates(doc, cfg, bank_line)
    account = _select("ACCOUNT_NUMBER", accts, cfg, ccfg, "account number")
    branches = _branch_candidates(doc, cfg, bank_line, [c["line"] for c in accts if not c["rejected"]])
    branch = _select("BRANCH_NAME", branches, cfg, ccfg, "branch name")
    ifsc = _ifsc(doc, cfg, ccfg)
    _corroborate_bank(bank, ifsc)
    out = {"bank_name": bank, "ifsc": ifsc, "branch_name": branch, "account_number": account}
    if mask_value:
        _mask_account(account, cfg["min_digits"])
    out["pages_unread"] = doc.pages_unread
    logger.info("fields %s", {k: v["extraction_status"] for k, v in out.items() if isinstance(v, dict)})    # statuses only
    return out
