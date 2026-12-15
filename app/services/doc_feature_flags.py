"""
ON / OFF SWITCHES FOR THE 2026-12-09 DOCUMENT-AGENT AND SIGNATURE CHANGES (env, like every *_ENABLED flag here).

Each defaults ON. Set one to false and that part behaves exactly as it did before the change:

  DOC_EXPECTED_MASTER_ENABLED           sections follow app/config/expected_document_master.yaml (IsActive,
                                        DocClass list, DocClass codes accepted as expected_type)
  DOC_MASTER_CONFIDENCE_ENFORCED        the master's ConfidenceThreshold decides (REVIEW below it). Default OFF
                                        until measured; overrides the yaml's enforce_confidence_threshold
  DOC_IDENTIFIER_REPAIR_REVIEW_ENABLED  an OCR-repaired PAN / DL / EPIC number sends a PASS to REVIEW
  DOC_AGENT_UPLOAD_GATE_ENABLED         /document-agent runs the common upload gate; an unopenable PDF is a 422
  SALARY_SLIP_REUSE_PROBE_OCR_ENABLED   a scanned salary slip reuses the classifier's first-page OCR
  SIGNATURE_THUMB_REVIEW_ENABLED        a thumb impression goes to REVIEW (off: judged as any other mark)
  SIGNATURE_CUT_OFF_REJECT_ENABLED      lenient: a half / cut-off signature is REJECTED (owner 2026-12-09; off:
                                        VERIFIED + advisory, as on 2026-12-02)
  SIGNATURE_LENIENT_REVIEW_KEPT_ENABLED signature service, lenient: a self-check REVIEW stays REVIEW and the answer
                                        is re-stated from the self-check (off: REVIEW -> PASS, earlier fields)

OPERATION SWITCHES (owner 2026-12-09: "extract / verify ko off krna ho toh"):

  DOC_AGENT_EXTRACT_ENABLED             /document-agent operation=EXTRACT and /extract-document (+ batch). Off: HTTP 403
                                        OPERATION_DISABLED -- never a silent VERIFY in its place
  DOC_AGENT_VERIFY_ENABLED              /document-agent operation=VERIFY. Off: HTTP 403 OPERATION_DISABLED
                                        (VERIFICATION_ENABLED[_<TYPE>] still exists: the verdict SKIPPED instead)
"""
from __future__ import annotations

import os

_FALSE = {"0", "false", "no", "off", "n"}
_TRUE = {"1", "true", "yes", "on", "y"}

_DEFAULTS = {
    "DOC_EXPECTED_MASTER_ENABLED": True,
    "DOC_MASTER_CONFIDENCE_ENFORCED": False,
    "DOC_IDENTIFIER_REPAIR_REVIEW_ENABLED": True,
    "DOC_AGENT_UPLOAD_GATE_ENABLED": True,
    "SALARY_SLIP_REUSE_PROBE_OCR_ENABLED": True,
    "SIGNATURE_THUMB_REVIEW_ENABLED": True,
    "SIGNATURE_CUT_OFF_REJECT_ENABLED": True,
    "SIGNATURE_LENIENT_REVIEW_KEPT_ENABLED": True,
    "DOC_AGENT_EXTRACT_ENABLED": True,
    "DOC_AGENT_VERIFY_ENABLED": True,
}


def operation_disabled(operation: str, request_id: str | None = None):
    """An HTTPException (403 OPERATION_DISABLED) when the operation's switch is off, else None."""
    flag = {"EXTRACT": "DOC_AGENT_EXTRACT_ENABLED", "VERIFY": "DOC_AGENT_VERIFY_ENABLED"}.get(operation.upper())
    if flag is None or enabled(flag):
        return None
    from fastapi import HTTPException

    return HTTPException(status_code=403, detail={
        "request_id": request_id, "error": "OPERATION_DISABLED",
        "message": f"{operation.upper()} is switched off on this server ({flag}=false)."})


def enabled(name: str) -> bool:
    """The flag's value from the environment, read on every call (a restart is not needed in tests)."""
    raw = (os.getenv(name) or "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    return _DEFAULTS.get(name, True)


def snapshot() -> dict[str, bool]:
    """Every flag and its current value (for /health or a support check)."""
    return {name: enabled(name) for name in _DEFAULTS}


__all__ = ["enabled", "operation_disabled", "snapshot"]
