"""
Phase 4 settings. Every value comes from an environment variable (documented at the end of .env.example); each has a
default here, so nothing has to be set. A bad value is logged and the default is used: a typo must not break uploads.
Read on every call (cheap), so tests and operators can change a variable without a restart.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {
    "bank_name": 15, "account_number": 15, "ifsc": 10, "branch": 5, "statement_terms": 15,
    "transaction_dates": 10, "debit_credit": 10, "running_balance": 15, "transaction_rows": 5,
    "opening_closing_balance": 5, "account_holder": 0,      # holder is reported but, per the 100-point model, unscored
}


@dataclass(frozen=True)
class Config:
    enabled: bool = True
    weights: dict = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    pass_threshold: float = 70.0
    review_threshold: float = 45.0
    partial_credit: float = 0.5
    unknown_bank_credit: float = 0.8
    ocr_full: float = 0.85
    ocr_min: float = 0.60
    min_rows: int = 3
    full_rows: int = 10
    min_chain: int = 3
    fuzzy: bool = True
    bank_aliases_extra: dict = field(default_factory=dict)    # canonical -> [aliases]
    terms_extra: tuple = ()
    conflict_extra: tuple = ()


def _num(name: str, default, cast=float, low=None, high=None):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw.strip())
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError
        return value
    except ValueError:
        logger.warning("%s has an invalid value; using the default %s", name, default)
        return default


def _list(name: str) -> tuple:
    return tuple(p.strip() for p in (os.getenv(name) or "").split(",") if p.strip())


def _weights() -> dict:
    out = dict(DEFAULT_WEIGHTS)
    raw = os.getenv("BANK_CLASSIFY_WEIGHTS")
    if not raw or not raw.strip():
        return out
    try:
        for part in raw.split(","):
            if not part.strip():
                continue
            key, value = part.split(":")
            key, value = key.strip(), float(value)
            if key not in DEFAULT_WEIGHTS or value < 0:
                raise ValueError
            out[key] = value
    except ValueError:
        logger.warning("BANK_CLASSIFY_WEIGHTS is invalid (expected name:number,...); using the default weights")
        return dict(DEFAULT_WEIGHTS)
    if sum(out.values()) <= 0:
        logger.warning("BANK_CLASSIFY_WEIGHTS sums to zero; using the default weights")
        return dict(DEFAULT_WEIGHTS)
    return out


def _aliases() -> dict:
    out: dict = {}
    for part in _list("BANK_CLASSIFY_BANK_ALIASES_EXTRA"):
        name, _, rest = part.partition("=")
        if name.strip():
            out[name.strip()] = [a.strip() for a in rest.split("|") if a.strip()] or [name.strip()]
    return out


def load() -> Config:
    pass_t = _num("BANK_CLASSIFY_PASS_THRESHOLD", 70.0, low=0, high=100)
    review_t = _num("BANK_CLASSIFY_REVIEW_THRESHOLD", 45.0, low=0, high=100)
    if review_t > pass_t:
        logger.warning("BANK_CLASSIFY_REVIEW_THRESHOLD is above the PASS threshold; using 45 and 70")
        pass_t, review_t = 70.0, 45.0
    full = _num("BANK_CLASSIFY_OCR_FULL_CONFIDENCE", 0.85, low=0, high=1)
    low = _num("BANK_CLASSIFY_OCR_MIN_CONFIDENCE", 0.60, low=0, high=1)
    if low >= full:
        logger.warning("BANK_CLASSIFY_OCR_MIN_CONFIDENCE must be below the full-confidence value; using 0.60 and 0.85")
        full, low = 0.85, 0.60
    min_rows = _num("BANK_CLASSIFY_MIN_TRANSACTION_ROWS", 3, int, low=1)
    full_rows = max(min_rows, _num("BANK_CLASSIFY_FULL_TRANSACTION_ROWS", 10, int, low=1))
    return Config(
        enabled=(os.getenv("BANK_CLASSIFY_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")),
        weights=_weights(), pass_threshold=pass_t, review_threshold=review_t,
        partial_credit=_num("BANK_CLASSIFY_PARTIAL_CREDIT", 0.5, low=0, high=1),
        unknown_bank_credit=_num("BANK_CLASSIFY_UNKNOWN_BANK_CREDIT", 0.8, low=0, high=1),
        ocr_full=full, ocr_min=low, min_rows=min_rows, full_rows=full_rows,
        min_chain=_num("BANK_CLASSIFY_MIN_BALANCE_CHAIN", 3, int, low=1),
        fuzzy=(os.getenv("BANK_CLASSIFY_FUZZY_MATCH", "true").strip().lower() not in ("0", "false", "no", "off")),
        bank_aliases_extra=_aliases(), terms_extra=_list("BANK_CLASSIFY_STATEMENT_TERMS_EXTRA"),
        conflict_extra=_list("BANK_CLASSIFY_CONFLICT_TERMS_EXTRA"))
