"""Phase 4 entry point: is this a bank statement? Reads the page dicts Phases 1-3 produced; never extracts fields."""
from __future__ import annotations

import logging

from app.agents.bank_statement import classify_config, evidence, scoring

logger = logging.getLogger(__name__)


def classify(pages: list, cfg: classify_config.Config | None = None) -> dict:
    cfg = cfg or classify_config.load()
    doc = evidence.build_doc(pages)
    evs, facts = evidence.detect_all(doc, cfg)
    result = scoring.score(evs, facts, cfg)
    # counts and verdict only: never the account number, names or any document text
    logger.info("classify pages=%d score=%s verdict=%s", len(pages), result["total_score"], result["classification"])
    return result
