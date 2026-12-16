"""Phase 6 settings, all from environment variables (documented at the end of .env.example); defaults here."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from app.agents.bank_statement.classify_config import _num

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    enabled: bool = True
    min_confidence: float = 0.75
    currency: str = "INR"
    max_rows: int = 20000
    infer_columns: bool = True
    words_in_response: bool = False
    aliases_extra: dict = field(default_factory=dict)      # field -> extra caption phrases


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    return default if raw is None or not raw.strip() else raw.strip().lower() not in ("0", "false", "no", "off")


def _aliases() -> dict:
    out: dict = {}
    for part in (os.getenv("BANK_TXN_COLUMN_ALIASES_EXTRA") or "").split(","):
        name, _, rest = part.partition("=")
        if name.strip() and rest.strip():
            out[name.strip()] = tuple(a.strip() for a in rest.split("|") if a.strip())
    return out


def load() -> Config:
    return Config(enabled=_flag("BANK_TXN_ENABLED", True), min_confidence=_num("BANK_TXN_MIN_CONFIDENCE", 0.75, low=0, high=1),
                  currency=(os.getenv("BANK_TXN_DEFAULT_CURRENCY") or "INR").strip().upper() or "INR",
                  max_rows=_num("BANK_TXN_MAX_ROWS", 20000, int, low=1), infer_columns=_flag("BANK_TXN_INFER_COLUMNS", True),
                  words_in_response=_flag("BANK_TXN_WORDS_IN_RESPONSE", False), aliases_extra=_aliases())
