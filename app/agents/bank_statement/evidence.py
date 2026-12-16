"""
Phase 4 evidence detectors. Each looks for ONE indicator in the text Phases 1 and 3 produced and returns an Evidence
record: status, value (masked where sensitive), detector certainty, credit (share of the weight, before OCR scaling),
the OCR confidence of the supporting text, pages and an explanation. Nothing here scores, classifies or extracts fields:
values are only kept to explain the evidence. No bank-specific logic: one generic alias table plus the IFSC master.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from app.agents.bank_statement import parse as P
from app.agents.bank_statement import reading_order as RO
from app.agents.bank_statement.classify_config import Config
from app.agents.bank_statement.ocr_service import Element
from app.agents.passbook import ifsc as IF

DETECTED, POSSIBLE, MISSING, CONFLICT = "DETECTED", "POSSIBLE", "NOT_DETECTED", "CONFLICT"
_UNREAD = ("NOT_PERFORMED", "FAILED", "SKIPPED")


@dataclass
class Evidence:
    name: str
    expected: str
    status: str = MISSING
    value: str | None = None
    confidence: float = 0.0          # how sure the detector is that this is the indicator
    credit: float = 0.0              # share of the weight earned, before OCR scaling (scoring.py applies that)
    ocr: float | None = None         # OCR confidence of the text that supports it (None: text layer, exact)
    pages: list = field(default_factory=list)
    explanation: str = ""


@dataclass
class Line:
    page: int
    text: str
    conf: float
    header: bool
    dated: bool
    bbox: list | None = None         # where the line sits on the page (OCR pixels or PDF points), when known
    idx: int = 0                     # position of the line on its page


@dataclass
class Row:
    page: int
    nums: list
    conf: float
    text: str


@dataclass
class Doc:
    lines: list
    rows: list
    pages_total: int
    pages_read: int
    pages_unread: int
    ocr_confidence: float | None


# ---- building the document view ------------------------------------------------------------------------------
_SERIAL = re.compile(r"^\d{1,4}\s+(?=\d{1,2}[-/ ][\dA-Za-z]{1,3}[-/ ]\d{2,4})")
_NUM = re.compile(r"(?<![\w./@])(\d[\d,]*(?:\.\d{1,2})?)(?![\w/@])")


def _norm(text: str) -> str:
    return " " + " ".join(re.sub(r"[^A-Z0-9]+", " ", text.upper()).split()) + " "


def _has(term: str, n: str) -> bool:
    """term occurs in normalised text n; long terms also match with the spaces removed (OCR often runs words together:
    "STATEBANKOFINDIA"). Short terms (SBI, HDFC) never do, so they cannot match inside other words."""
    if term in n:
        return True
    flat = term.replace(" ", "")
    return len(flat) >= 11 and flat in n.replace(" ", "")


def _date_led(text: str) -> bool:
    s = _SERIAL.sub("", text.strip())
    m = P._DATE_RE.match(s)
    return bool(m and P.parse_date(m.group(1)))


def _money(text: str) -> list:
    s = P._DATE_RE.sub(" ", _SERIAL.sub("", text.strip()))
    toks = []
    for t in _NUM.findall(s):
        digits = t.replace(",", "").split(".")[0]
        if len(digits) > 11:                        # a reference / UTR number, not an amount
            continue
        toks.append(t)
    decimals = [t for t in toks if "." in t]
    chosen = decimals if len(decimals) >= 2 else toks
    return [float(t.replace(",", "")) for t in chosen]


def _raw_lines(page: dict) -> list:
    text = (page.get("extracted_text") or "").replace("\uff1a", ":")             # OCR reads some colons as full-width
    return [re.sub(r"\s+", " ", ln.replace("\t", " ")).strip() for ln in text.split("\n")]


def _arranged(page: dict) -> list:
    """Digital page: group the text-layer blocks into visual rows by position (cells of one row on one line)."""
    els = []
    for b in page.get("text_blocks") or []:
        box, text = b.get("bounding_box") or b.get("bbox"), " ".join((b.get("text") or "").split())
        if box and text:
            els.append(Element(text, 1.0, *box))
    return [re.sub(r"\s+", " ", ln.replace("\t", " ")).strip() for ln in RO.page_text(RO.arrange(els)).split("\n")] if els else []


def _confs(page: dict, n: int) -> list:
    """OCR confidence per text line: from the block confidences when they line up, else the page average."""
    if page.get("extraction_method") != "OCR":
        return [1.0] * n
    avg = page.get("average_confidence")
    avg = 1.0 if avg is None else float(avg)
    by_line: dict = {}
    for b in page.get("text_blocks") or []:
        if b.get("confidence") is not None and b.get("line_number") is not None:
            by_line.setdefault(b["line_number"], []).append(float(b["confidence"]))
    if len(by_line) == n:
        return [sum(by_line[i + 1]) / len(by_line[i + 1]) if (i + 1) in by_line else avg for i in range(n)]
    return [avg] * n


def _visual(page: dict) -> list:
    """Digital page with word boxes: rows as they LOOK on the page (top to bottom), cells of a row on one line. The text
    layer's own order is arbitrary (some statements list the table before the letterhead and one cell per line)."""
    from app.agents.bank_statement.transactions import tokens as K
    toks = K.page_tokens(page)
    if not toks:
        return []
    out = []
    for line in K.lines(toks, 0.7 * K.height(toks)):
        out.append((" ".join(t.text for t in line), 1.0, [round(min(t.x0 for t in line), 1), round(min(t.y0 for t in line), 1),
                                                         round(max(t.x1 for t in line), 1), round(max(t.y1 for t in line), 1)]))
    return out


def _boxes(page: dict, raw: list) -> list:
    """A box per raw text line: from the OCR line numbers when they line up, else the text-layer block that holds it."""
    blocks = page.get("text_blocks") or []
    if page.get("extraction_method") == "OCR":
        by_line: dict = {}
        for b in blocks:
            if b.get("line_number") is not None and b.get("bounding_box"):
                by_line.setdefault(b["line_number"], []).append(b["bounding_box"])
        if len(by_line) == len(raw):
            return [[min(x[0] for x in by_line[i + 1]), min(x[1] for x in by_line[i + 1]),
                     max(x[2] for x in by_line[i + 1]), max(x[3] for x in by_line[i + 1])] if (i + 1) in by_line else None
                    for i in range(len(raw))]
        return [None] * len(raw)
    flat = [(" ".join((b.get("text") or "").split()), b.get("bounding_box") or b.get("bbox")) for b in blocks]
    return [next((box for text, box in flat if raw[i] and raw[i] in text), None) if i < 40 else None for i in range(len(raw))]


def build_doc(pages: list) -> Doc:
    lines, rows, ocr_confs, read, unread = [], [], [], 0, 0
    first_read = True
    for page in pages:
        number = page.get("page_number") or 0
        if page.get("extraction_method") != "DIGITAL_PDF" and page.get("ocr_status") in _UNREAD:
            unread += 1
            continue
        read += 1
        if page.get("extraction_method") == "OCR" and page.get("average_confidence") is not None:
            ocr_confs.append(float(page["average_confidence"]))
        raw = _raw_lines(page)
        conf = _confs(page, len(raw))
        boxes = _boxes(page, raw)
        view = [(t, c, b) for t, c, b in zip(raw, conf, boxes) if t]
        visual = _visual(page) if page.get("extraction_method") == "DIGITAL_PDF" else []
        if visual:
            view = visual
        elif page.get("extraction_method") == "DIGITAL_PDF":
            alt = [(t, 1.0, None) for t in _arranged(page) if t]
            if sum(_date_led(t) for t, _, _ in alt) > sum(_date_led(t) for t, _, _ in view):
                view = alt                         # the text layer put each cell on its own line
        limit = 15 if first_read else 4
        for i, (text, c, box) in enumerate(view):
            line = Line(number, text, c, i < limit, _date_led(text), box, i)
            lines.append(line)
            if line.dated:
                nums = _money(text)
                if nums:
                    rows.append(Row(number, nums, c, text))
        first_read = False
    return Doc(lines, rows, len(pages), read, unread, round(sum(ocr_confs) / len(ocr_confs), 4) if ocr_confs else None)


def _ocr(lines: list) -> float | None:
    return round(min(ln.conf for ln in lines), 4) if lines else None


def _pages(lines: list) -> list:
    return sorted({ln.page for ln in lines})


def _body(doc: Doc) -> list:
    return [ln for ln in doc.lines if not ln.dated]


# ---- A. bank identification ----------------------------------------------------------------------------------
_BANKS = {
    "HDFC Bank": ["HDFC BANK", "HDFC"], "ICICI Bank": ["ICICI BANK", "ICICI"],
    "State Bank of India": ["STATE BANK OF INDIA", "SBI"], "Axis Bank": ["AXIS BANK"],
    "Kotak Mahindra Bank": ["KOTAK MAHINDRA BANK", "KOTAK BANK", "KOTAK"], "Punjab National Bank": ["PUNJAB NATIONAL BANK", "PNB"],
    "Bank of Baroda": ["BANK OF BARODA", "BOB"], "Union Bank of India": ["UNION BANK OF INDIA", "UNION BANK"],
    "Canara Bank": ["CANARA BANK"], "IDFC FIRST Bank": ["IDFC FIRST BANK", "IDFC BANK", "IDFC"],
    "Yes Bank": ["YES BANK"], "IndusInd Bank": ["INDUSIND BANK", "INDUSIND"], "Bandhan Bank": ["BANDHAN BANK"],
    "AU Small Finance Bank": ["AU SMALL FINANCE BANK"], "UCO Bank": ["UCO BANK"],
    "Central Bank of India": ["CENTRAL BANK OF INDIA"], "Indian Bank": ["INDIAN BANK"], "Federal Bank": ["FEDERAL BANK"],
    "RBL Bank": ["RBL BANK"], "IDBI Bank": ["IDBI BANK", "IDBI"], "Standard Chartered Bank": ["STANDARD CHARTERED"],
    "Bank of India": ["BANK OF INDIA"], "Indian Overseas Bank": ["INDIAN OVERSEAS BANK", "IOB"],
    "South Indian Bank": ["SOUTH INDIAN BANK"], "Karnataka Bank": ["KARNATAKA BANK"],
    "Karur Vysya Bank": ["KARUR VYSYA BANK"], "DBS Bank": ["DBS BANK"], "HSBC": ["HSBC"], "Citibank": ["CITIBANK", "CITI BANK"],
    "Paytm Payments Bank": ["PAYTM PAYMENTS BANK"], "Airtel Payments Bank": ["AIRTEL PAYMENTS BANK"],
    "Jammu & Kashmir Bank": ["JAMMU AND KASHMIR BANK", "J K BANK", "JK BANK"], "Bank of Maharashtra": ["BANK OF MAHARASHTRA"],
    "Punjab & Sind Bank": ["PUNJAB AND SIND BANK"], "Equitas Small Finance Bank": ["EQUITAS SMALL FINANCE BANK"],
    "Ujjivan Small Finance Bank": ["UJJIVAN SMALL FINANCE BANK"], "Dhanlaxmi Bank": ["DHANLAXMI BANK"],
}
_UNKNOWN_BANK = re.compile(r"^(?:the\s+)?[A-Za-z][\w&.\-]*(?:\s+[\w&.\-]+){0,4}\s+(?:co-?operative\s+)?bank(?:\s+(?:ltd|limited))?\.?$", re.I)


def _alias_table(cfg: Config, master: bool = True) -> list:
    table = [(_norm(a), canon) for canon, aliases in {**_BANKS, **cfg.bank_aliases_extra}.items() for a in aliases]
    if master and IF.available():
        table += [(_norm(n), n.title()) for n in IF.bank_names().values() if len(n) >= 8]
    return table


def _bank_line_ok(text: str) -> bool:
    return "@" not in text and not re.search(r"\w/\w", text)     # a UPI handle / slash reference is never the issuer


def bank_name(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("bank_name", "A bank name or well-known abbreviation in the header or letterhead.")
    table = _alias_table(cfg)
    head = [ln for ln in doc.lines if ln.header and _bank_line_ok(ln.text)]

    def find(lines):
        hits: dict = {}
        for ln in lines:
            n = _norm(ln.text)
            for alias, canon in table:
                if alias.strip() and _has(alias, n):
                    hits.setdefault(canon, ln)
                    break                      # one bank per line: built-in names come first, master names after
        return hits

    hits = find(head)
    if len(hits) > 1:                                              # two issuers in the header: contradictory
        ev.status, ev.value, ev.confidence, ev.credit = CONFLICT, " / ".join(sorted(hits)), 0.5, cfg.partial_credit
        ev.ocr, ev.pages = _ocr(list(hits.values())), _pages(list(hits.values()))
        ev.explanation = "More than one bank name appears in the header; the issuer is unclear."
    elif hits:
        (canon, ln), = hits.items()
        ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = DETECTED, canon, 0.95, 1.0, ln.conf, [ln.page]
        ev.explanation = f"Bank name '{canon}' found in the document header."
    else:
        fuzzy = _fuzzy_bank(head, _alias_table(cfg, master=False)) if cfg.fuzzy else None
        if fuzzy:
            canon, ln = fuzzy
            ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = DETECTED, canon, 0.8, 0.9, ln.conf, [ln.page]
            ev.explanation = f"A header word closely matches '{canon}' (OCR spelling variation)."
            return ev
        body = find([ln for ln in _body(doc) if not ln.header and _bank_line_ok(ln.text)])
        if body:
            canon, ln = next(iter(body.items()))
            ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = POSSIBLE, canon, 0.5, cfg.partial_credit, ln.conf, [ln.page]
            ev.explanation = f"'{canon}' is mentioned, but not in the header, so it may not be the issuing bank."
            return ev
        for ln in head:
            if len(ln.text) <= 60 and _UNKNOWN_BANK.match(ln.text.strip()):
                ev.status, ev.value, ev.confidence, ev.credit = POSSIBLE, f"Unrecognised bank: {ln.text.strip()}", 0.6, cfg.unknown_bank_credit
                ev.ocr, ev.pages = ln.conf, [ln.page]
                ev.explanation = "A header line looks like a bank name but is not in the known list; treated as an unrecognised bank, not rejected."
                return ev
        ev.explanation = "No bank name was found in the document header."
    return ev


def _fuzzy_bank(head: list, table: list):
    for ln in head:
        words = _norm(ln.text).split()
        for alias, canon in table:
            a = alias.split()
            if len("".join(a)) < 7:
                continue
            for i in range(len(words) - len(a) + 1):
                win = " ".join(words[i:i + len(a)])
                if difflib.SequenceMatcher(None, words[i], a[0]).ratio() < 0.8:
                    continue
                if difflib.SequenceMatcher(None, win, alias.strip()).ratio() >= 0.85:
                    return canon, ln
    return None


# ---- B. account identification -------------------------------------------------------------------------------
_ACCT_LABEL = re.compile(r"(?:a\s*/\s*c\s*(?:no\.?|number|num\.?)?|acct?\.?\s*(?:no\.?|number|num\.?)?|account\s*(?:no\.?|number|num\.?|#))", re.I)
_NOT_ACCT = re.compile(r"\b(?:mobile|phone|contact|tel|cust(?:omer)?\s*id|cif|pan|ref|utr|cheque|chq|micr|pin|gstin?|aadhaa?r|crn|ucic|ifsc)\b", re.I)
_ACCT_NUM = re.compile(r"(?<![\w.,/-])(\d{9,18})(?![\w/]|[.,]\d)")
_ACCT_MASKED = re.compile(r"(?<!\w)([Xx*•]{3,}[\s-]?\d{3,4})(?!\d)")


def _mask(num: str) -> str:
    return "X" * max(len(num) - 4, 0) + num[-4:]


def account_number(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("account_number", "A 9-18 digit account number, ideally next to an 'A/c' / 'Account No' label.")
    head = [ln for ln in doc.lines if ln.page == (doc.lines[0].page if doc.lines else 1) and not ln.dated][:30]
    labelled, unlabelled = [], []
    for i, ln in enumerate(head):
        prev = head[i - 1].text if i else ""
        for m in list(_ACCT_NUM.finditer(ln.text)) + list(_ACCT_MASKED.finditer(ln.text)):
            raw = m.group(1)
            digits = re.sub(r"\D", "", raw)
            before = ln.text[:m.start()]
            tail_label = len(prev) < 40 and _ACCT_LABEL.search(prev) and not _NOT_ACCT.search(prev)
            is_label = (_ACCT_LABEL.search(before) and not _NOT_ACCT.search(before[-25:])) or (not before.strip() and tail_label)
            if is_label:
                labelled.append((digits, ln))
            elif not _NOT_ACCT.search(ln.text) and not re.search(r"[X*•]", raw) \
                    and not (len(digits) == 10 and digits[0] in "6789"):      # phone-like
                unlabelled.append((digits, ln))
    if labelled:
        digits, ln = labelled[0]
        ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = DETECTED, _mask(digits), 0.95, 1.0, ln.conf, [ln.page]
        ev.explanation = "A labelled account number was found (shown masked)."
    elif unlabelled:
        digits, ln = unlabelled[0]
        ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = POSSIBLE, _mask(digits), 0.55, cfg.partial_credit, ln.conf, [ln.page]
        extra = f" ({len(unlabelled)} candidates; ambiguous)" if len(unlabelled) > 1 else ""
        ev.explanation = ("A 9-18 digit number in the page-1 header has no 'Account No' label, so it is only a possible "
                          "account number" + extra + ".")
    else:
        ev.explanation = "No account number (labelled or in the header) was detected."
    return ev


_HOLDER_LINE = re.compile(r"^[A-Za-z][A-Za-z.'\-]+(?:\s+[A-Za-z][A-Za-z.'\-]+){1,3}$")


def account_holder(doc: Doc, cfg: Config, account: Evidence) -> Evidence:
    ev = Evidence("account_holder", "A labelled account-holder name, or a name line next to the account number.")
    text = "\n".join(ln.text for ln in doc.lines if ln.page == (doc.lines[0].page if doc.lines else 1) and not ln.dated)
    name = P.detect_account_holder(text) if text else None
    if name:
        ev.status, ev.value, ev.confidence, ev.credit, ev.pages = DETECTED, name, 0.9, 1.0, [doc.lines[0].page]
        ev.explanation = "A labelled account-holder name was found."
        return ev
    head = [ln for ln in doc.lines if ln.header and not ln.dated]
    for i, ln in enumerate(head[1:], start=1):
        if account.status == POSSIBLE and ln.text and _HOLDER_LINE.match(ln.text) and ln.text.isupper() \
                and i + 1 < len(head) and account.value and account.value[-4:] in head[i + 1].text:
            ev.status, ev.value, ev.confidence, ev.credit, ev.pages = POSSIBLE, ln.text, 0.4, cfg.partial_credit, [ln.page]
            ev.explanation = "An unlabelled name sits directly above the account number; it may be the holder (not confirmed)."
            return ev
    ev.explanation = "No account-holder name was detected (optional; never a reason to reject)."
    return ev


def ifsc(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("ifsc", "An 11-character IFSC code (4 letters, 0, 6 characters) that exists in the IFSC master.")
    body = _body(doc)
    for ln in body:
        for code in IF.find_in_text(ln.text):
            if not IF.IFSC_RE.match(code):
                continue
            ev.value, ev.ocr, ev.pages = code, ln.conf, [ln.page]
            if not IF.available():
                ev.status, ev.confidence, ev.credit = DETECTED, 0.75, 1.0
                ev.explanation = "A well-formed IFSC code was found (the IFSC master is not installed, so it was not looked up)."
            elif IF.lookup(code):
                ev.status, ev.confidence, ev.credit = DETECTED, 0.97, 1.0
                ev.explanation = "A well-formed IFSC code was found and exists in the IFSC master."
            else:
                ev.status, ev.confidence, ev.credit = POSSIBLE, 0.5, cfg.partial_credit
                ev.explanation = "The IFSC code is well-formed but is not in the IFSC master; it may be misread."
            return ev
    ev.explanation = "IFSC code was not detected in the document."
    return ev


_BRANCH = re.compile(r"^\s*(?:(?:home|base|account|servicing|parent)\s+)?branch(?:\s+name)?\s*[:\-]?\s*(.*)$", re.I)


def branch(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("branch", "A 'Branch' label followed by a branch name.")
    body = _body(doc)
    label_only = None
    for i, ln in enumerate(body):
        m = _BRANCH.match(ln.text)
        if not m:
            continue
        value = m.group(1).strip()
        if not value and i + 1 < len(body) and len(body[i + 1].text) < 50:
            value = body[i + 1].text.strip()
        if re.match(r"(?:code|no\b|id\b)", value, re.I) or not re.search(r"[A-Za-z]{3}", value):
            label_only = label_only or ln
            continue
        ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = DETECTED, value[:60], 0.85, 1.0, ln.conf, [ln.page]
        ev.explanation = "A branch label with a branch name was found."
        return ev
    if label_only:
        ev.status, ev.confidence, ev.credit, ev.ocr, ev.pages = POSSIBLE, 0.4, cfg.partial_credit, label_only.conf, [label_only.page]
        ev.explanation = "The word 'Branch' appears but no branch name follows it."
    else:
        ev.explanation = "Branch name was not detected (optional)."
    return ev


# ---- C. statement identification -----------------------------------------------------------------------------
_STRONG = ("STATEMENT OF ACCOUNT", "STATEMENT OF ACCOUNTS", "ACCOUNT STATEMENT", "BANK STATEMENT", "TRANSACTION STATEMENT",
           "STATEMENT OF TRANSACTIONS", "SAVINGS ACCOUNT STATEMENT", "CURRENT ACCOUNT STATEMENT", "E STATEMENT", "ESTATEMENT",
           "DETAILED STATEMENT")
_WEAK = ("ACCOUNT SUMMARY", "TRANSACTION DETAILS", "TRANSACTION HISTORY", "TRANSACTION SUMMARY", "MINI STATEMENT",
         "STATEMENT PERIOD", "STATEMENT SUMMARY", "STATEMENT DATE", "ACCOUNT ACTIVITY", "STATEMENT FOR THE PERIOD", "PASSBOOK")


def statement_terms(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("statement_terms", "Wording such as 'Statement of Account', 'Account Statement' or 'Account Summary'.")
    strong = [_norm(t) for t in _STRONG + cfg.terms_extra]
    weak = [_norm(t) for t in _WEAK]
    body = _body(doc)
    for terms, status, conf, credit, label in ((strong, DETECTED, 0.95, 1.0, "statement wording"),
                                               (weak, POSSIBLE, 0.6, cfg.partial_credit, "weaker account/transaction wording")):
        for ln in body:
            n = _norm(ln.text)
            hit = next((t for t in terms if _has(t, n)), None)
            if hit:
                ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = status, hit.strip().title(), conf, credit, ln.conf, [ln.page]
                ev.explanation = f"Found {label}: '{hit.strip().title()}'."
                return ev
    if cfg.fuzzy:
        for ln in [x for x in body][:60]:
            words = _norm(ln.text).split()
            for t in strong:
                a = t.split()
                if len(t.strip()) < 12:
                    continue
                for i in range(len(words) - len(a) + 1):
                    if difflib.SequenceMatcher(None, " ".join(words[i:i + len(a)]), t.strip()).ratio() >= 0.85:
                        ev.status, ev.value, ev.confidence, ev.credit, ev.ocr, ev.pages = POSSIBLE, t.strip().title(), 0.6, 0.8, ln.conf, [ln.page]
                        ev.explanation = f"Text closely resembling '{t.strip().title()}' (OCR spelling variation)."
                        return ev
    ev.explanation = "No statement wording (e.g. 'Statement of Account') was detected."
    return ev


# ---- D / E. transactions, table and layout -------------------------------------------------------------------
def transaction_dates(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("transaction_dates", "Several lines that begin with a valid date.")
    dated = [ln for ln in doc.lines if ln.dated]
    full = max(cfg.full_rows // 2, cfg.min_rows)
    ev.value = f"{len(dated)} dated lines" if dated else None
    ev.ocr, ev.pages = _ocr(dated), _pages(dated)
    if len(dated) >= full:
        ev.status, ev.confidence, ev.credit = DETECTED, 0.95, 1.0
        ev.explanation = f"{len(dated)} lines begin with a valid date."
    elif len(dated) >= 2:
        ev.status, ev.confidence, ev.credit = POSSIBLE, 0.5, cfg.partial_credit
        ev.explanation = f"Only {len(dated)} dated lines (need {full} for full evidence)."
    else:
        ev.explanation = "Transaction dates were not detected."
    return ev


_DEBIT = re.compile(r"\b(?:withdrawals?|debits?|paid out|dr amount)\b", re.I)
_CREDIT = re.compile(r"\b(?:deposits?|credits?|paid in|cr amount)\b", re.I)
_SUFFIX = re.compile(r"\d\s*(DR|CR)\b", re.I)


def debit_credit(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("debit_credit", "Debit and credit (or withdrawal and deposit) columns, or DR/CR markers after amounts.")
    deb = cr = False
    used = []
    for ln in _body(doc):
        d, c = bool(_DEBIT.search(ln.text)), bool(_CREDIT.search(ln.text))
        if re.search(r"\bdr\b", ln.text, re.I) and re.search(r"\bcr\b", ln.text, re.I):
            d = c = True
        if d or c:
            deb, cr = deb or d, cr or c
            used.append(ln)
    marks = {m.group(1).upper() for ln in doc.lines if ln.dated for m in _SUFFIX.finditer(ln.text)}
    deb, cr = deb or "DR" in marks, cr or "CR" in marks
    ev.ocr = _ocr(used) if used else _ocr([ln for ln in doc.lines if ln.dated])
    ev.pages = _pages(used) or _pages([ln for ln in doc.lines if ln.dated])
    if deb and cr:
        ev.status, ev.confidence, ev.credit, ev.value = DETECTED, 0.95, 1.0, "debit and credit"
        ev.explanation = "Both debit-side and credit-side indicators were found."
    elif deb or cr:
        ev.status, ev.confidence, ev.credit, ev.value = POSSIBLE, 0.5, cfg.partial_credit, "debit only" if deb else "credit only"
        ev.explanation = "Only one side (debit or credit) was found."
    else:
        ev.explanation = "Debit/credit indicators were not detected."
    return ev


def balance_chain(doc: Doc) -> int:
    """Rows where the balance moves by exactly the row's amount (an evidence check, not a transaction extraction)."""
    n = 0
    for a, b in zip(doc.rows, doc.rows[1:]):
        if len(a.nums) >= 2 and len(b.nums) >= 2 and abs(abs(b.nums[-1] - a.nums[-1]) - b.nums[-2]) <= 0.01:
            n += 1
    return n


def running_balance(doc: Doc, cfg: Config, chain: int) -> Evidence:
    ev = Evidence("running_balance", "A balance column whose values follow each transaction amount.")
    head = [ln for ln in _body(doc) if re.search(r"\bbalance\b", ln.text, re.I)
            and re.search(r"\b(?:date|narration|particulars|description|debit|credit|withdrawals?|deposits?)\b", ln.text, re.I)]
    ev.ocr, ev.pages = _ocr(head) if head else _ocr([ln for ln in doc.lines if ln.dated]), _pages(head) or _pages([ln for ln in doc.lines if ln.dated])
    if chain >= cfg.min_chain:
        ev.status, ev.confidence, ev.credit, ev.value = DETECTED, 0.95 if head else 0.85, 1.0, f"{chain} rows reconcile with the previous balance"
        ev.explanation = f"{chain} consecutive rows change the balance by exactly their amount."
    elif head or chain:
        ev.status, ev.confidence, ev.credit = POSSIBLE, 0.5, cfg.partial_credit
        ev.value = f"{chain} rows reconcile" if chain else "balance column header only"
        ev.explanation = ("A balance column header exists but the values could not be followed row to row." if not chain
                          else f"Only {chain} rows reconcile with the previous balance (need {cfg.min_chain}).")
    else:
        ev.explanation = "No running balance column was detected."
    return ev


def transaction_rows(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("transaction_rows", "Many rows that each hold a date and an amount.")
    n, pages = len(doc.rows), sorted({r.page for r in doc.rows})
    ev.pages, ev.ocr = pages, (round(min(r.conf for r in doc.rows), 4) if doc.rows else None)
    ev.value = f"{n} rows on {len(pages)} page(s)" if n else None
    if n >= cfg.full_rows:
        ev.status, ev.confidence, ev.credit = DETECTED, 0.95, 1.0
        ev.explanation = f"{n} transaction-like rows (date + amount) across {len(pages)} page(s)."
    elif n >= cfg.min_rows:
        ev.status, ev.confidence, ev.credit = POSSIBLE, 0.6, cfg.partial_credit
        ev.explanation = f"{n} transaction-like rows; fewer than {cfg.full_rows} for full evidence."
    else:
        ev.explanation = "Fewer than the minimum number of transaction-like rows were found."
    return ev


_BF = re.compile(r"balance\s*(?:b\s*/?\s*f|brought\s+forward)|brought\s+forward|opening\s+bal", re.I)


def opening_closing(doc: Doc, cfg: Config) -> Evidence:
    ev = Evidence("opening_closing_balance", "A printed opening and/or closing balance.")
    text = "\n".join(ln.text for ln in _body(doc))
    op = P.find_printed_opening_balance(text) is not None or bool(_BF.search(text))
    cl = P.find_printed_closing_balance(text) is not None
    lines = [ln for ln in _body(doc) if re.search(r"opening|closing|brought forward|b/f", ln.text, re.I)]
    ev.ocr, ev.pages = _ocr(lines), _pages(lines)
    if op and cl:
        ev.status, ev.confidence, ev.credit, ev.value = DETECTED, 0.9, 1.0, "opening and closing"
        ev.explanation = "Both an opening and a closing balance are printed."
    elif op or cl:
        ev.status, ev.confidence, ev.credit, ev.value = POSSIBLE, 0.7, cfg.partial_credit, "opening" if op else "closing"
        ev.explanation = f"Only the {'opening' if op else 'closing'} balance is printed (optional)."
    else:
        ev.explanation = "No printed opening or closing balance was detected (optional)."
    return ev


# ---- conflicting evidence ------------------------------------------------------------------------------------
_CONFLICTS = {
    "invoice": (("TAX INVOICE", "INVOICE NO", "INVOICE NUMBER", "BILL TO", "SHIP TO", "GSTIN", "PLACE OF SUPPLY", "HSN", "AMOUNT IN WORDS", "PURCHASE ORDER"), ("TAX INVOICE",)),
    "letter": (("DEAR SIR", "DEAR MADAM", "DEAR CUSTOMER", "DEAR MR", "DEAR MS", "YOURS SINCERELY", "YOURS FAITHFULLY", "THIS IS TO CERTIFY", "WE ARE PLEASED TO INFORM"), ()),
    "advertisement": (("APPLY NOW", "LIMITED PERIOD OFFER", "PRE APPROVED", "EXCLUSIVE OFFER", "CLICK HERE TO APPLY", "OPEN AN ACCOUNT TODAY", "LOW INTEREST RATES", "CONGRATULATIONS", "BEST RATES"), ()),
    "other_document": (("PAYSLIP", "PAY SLIP", "SALARY SLIP", "FORM 16", "INCOME TAX RETURN", "ACKNOWLEDGEMENT NUMBER", "ITR V"), ("PAYSLIP", "PAY SLIP", "SALARY SLIP", "FORM 16")),
}


def _present(text: str, marker: str) -> bool:
    """The marker occurs and is not negated ("should NOT be construed as a Tax Invoice" is not an invoice)."""
    pat, start = _norm(marker), 0
    while (i := text.find(pat, start)) != -1:
        if not re.search(r"\b(?:NOT|NO|NEVER|NEITHER|WITHOUT)\b", text[max(0, i - 40):i]):
            return True
        start = i + 1
    return False


def conflicts(doc: Doc, cfg: Config) -> list:
    """Markers of a different kind of document. `strong`: a hard marker, or 2+ distinct markers of one kind."""
    text = " ".join(_norm(ln.text) for ln in _body(doc))
    out = []
    kinds = {**_CONFLICTS}
    if cfg.conflict_extra:
        kinds["custom"] = (tuple(cfg.conflict_extra), ())
    for kind, (markers, hard) in kinds.items():
        hits = [m for m in markers if _present(text, m)]
        if hits:
            out.append({"kind": kind, "markers": [h.title() for h in hits],
                        "strong": len(hits) >= 2 or any(h in hard for h in hits)})
    return out


def detect_all(doc: Doc, cfg: Config) -> tuple:
    """(evidence list in report order, facts for the scoring safeguards)."""
    chain = balance_chain(doc)
    acct = account_number(doc, cfg)
    evs = [bank_name(doc, cfg), acct, ifsc(doc, cfg), branch(doc, cfg), statement_terms(doc, cfg),
           transaction_dates(doc, cfg), debit_credit(doc, cfg), running_balance(doc, cfg, chain),
           transaction_rows(doc, cfg), opening_closing(doc, cfg), account_holder(doc, cfg, acct)]
    facts = {"rows": len(doc.rows), "chain": chain, "dated": sum(ln.dated for ln in doc.lines),
             "conflicts": conflicts(doc, cfg), "pages_total": doc.pages_total, "pages_read": doc.pages_read,
             "pages_unread": doc.pages_unread, "ocr_confidence": doc.ocr_confidence, "lines": len(doc.lines)}
    return evs, facts
