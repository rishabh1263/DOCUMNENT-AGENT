"""
CONFIDENCE -- one score for every document API: the document's verification and its NAME's extraction, in one, with
the reasons (owner 2026-10-24; config app/config/extraction_confidence.yaml).

    confidence(document, status=..., name=Signal(...), checks=..., reasons=...)
        -> {"score", "band", "verify": {"score", "status"}, "extract": {"field", "score", "reading"}, "reasons": [...]}

Each API hands over what its reader ALREADY measured (its status, its checks / reason codes, the name's own reading
confidence); nothing is re-read and no extracted value is put in the block -- only numbers, statuses and plain-word
reasons. The `from_*` adapters below are the only document-specific code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_CONFIG = Path(__file__).resolve().parents[1] / "config" / "extraction_confidence.yaml"
_LOADED: dict[str, Any] = {"mtime": None, "data": {}}
_ORDER = ("FAIL", "REVIEW", "PASS")            # worst first


def cfg() -> dict[str, Any]:
    """app/config/extraction_confidence.yaml, parsed once per change."""
    import yaml

    try:
        mtime = _CONFIG.stat().st_mtime
    except OSError:
        return {}
    if _LOADED["mtime"] != mtime:
        _LOADED.update(mtime=mtime, data=yaml.safe_load(_CONFIG.read_text(encoding="utf-8")) or {})
    return _LOADED["data"]


@dataclass(frozen=True)
class Signal:
    """What a reader measured for the name. `format` / `cross_check` given here win over the config's mapping."""
    present: bool
    reading: float | None = None          # the reader's own confidence for the value, 0-1
    format: str | None = None             # PASS | REVIEW | FAIL
    cross_check: str | None = None        # PASS | REVIEW | FAIL


def _worst(results: Iterable[Any]) -> str | None:
    found = [str(r).upper() for r in results if str(r).upper() in _ORDER]
    return min(found, key=_ORDER.index) if found else None


def _band(score: float | None) -> str:
    bands = cfg().get("bands") or {}
    if score is None:
        return "LOW"
    if score >= float(bands.get("HIGH", 85)):
        return "HIGH"
    if score >= float(bands.get("MEDIUM", 60)):
        return "MEDIUM"
    return "LOW"


def _text(key: str, **values: Any) -> str:
    return str((cfg().get("texts") or {}).get(key) or key).format(**values)


def _reason_text(code: str) -> str:
    said = (cfg().get("reason_texts") or {}).get(code)
    return str(said) if said else re.sub(r"_+", " ", str(code)).strip().capitalize() + "."


def _verify(status: str) -> tuple[int, str]:
    scores = {str(k).upper(): int(v) for k, v in (cfg().get("verify_scores") or {}).items()}
    score = scores.get(str(status).upper(), 0)
    full = max(scores.values() or [100])
    key = "verified" if score >= full else "review" if score > 0 else "failed"
    return score, _text(key, status=status)


def _extract(rule: dict[str, Any], name: Signal, checks: dict[str, str], reasons: set[str]) -> tuple[int | None, list[str]]:
    """The name's score (0 when not read, None when nothing measured it) and its reasons."""
    spec = cfg()
    if not name.present:
        return 0, [_text("name_missing")]
    weights = {k: float(v) for k, v in (spec.get("weights") or {}).items()}
    values = {str(k).upper(): float(v) for k, v in (spec.get("check_values") or {}).items()}
    fmt = name.format or _worst(checks.get(c) for c in rule.get("format_checks") or [])
    if not fmt and (rule.get("format_fail") or rule.get("format_review")):
        fmt = "FAIL" if reasons & set(rule.get("format_fail") or []) else \
            "REVIEW" if reasons & set(rule.get("format_review") or []) else "PASS"
    cross = name.cross_check or _worst(checks.get(c) for c in rule.get("cross_checks") or [])
    parts, said = [], []
    if name.reading is not None:
        reading = max(0.0, min(1.0, float(name.reading)))
        parts.append((weights.get("reading", 0.0), reading))
        clear = reading >= float(spec.get("reading_clear", 0.9))
        said.append(_text("name_clear" if clear else "name_unclear", reading=round(reading * 100)))
    else:
        said.append(_text("name_read"))
    if fmt:
        parts.append((weights.get("format", 0.0), values.get(fmt, 0.0)))
        if fmt != "PASS":
            said.append(_text(f"name_format_{fmt.lower()}"))
    if cross:
        parts.append((weights.get("cross_check", 0.0), values.get(cross, 0.0)))
        said.append(_text(f"name_cross_{cross.lower()}"))
    total = sum(w for w, _ in parts)
    return (round(100 * sum(w * v for w, v in parts) / total) if total > 0 else None), said


def confidence(document: str, *, status: str, name: Signal | None = None, checks: dict[str, Any] | None = None,
               reasons: Iterable[str] = ()) -> dict[str, Any]:
    """THE COMMON FUNCTION: one score for the document's verification + its name's extraction, and the reasons."""
    spec = cfg()
    rule = ((spec.get("documents") or {}).get(document) or {})
    checks = {str(k): str(v).upper() for k, v in (checks or {}).items()}
    codes = [str(r) for r in reasons or []]
    verify_score, verify_said = _verify(status)
    field = rule.get("name_field")
    if field:
        extract_score, name_said = _extract(rule, name or Signal(present=False), checks, set(codes))
    else:
        extract_score, name_said = None, [_text("no_name")]
    combine = spec.get("combine") or {}
    if extract_score is None:
        score = verify_score
    else:
        wv, we = float(combine.get("verify", 0.5)), float(combine.get("extract", 0.5))
        score = round((wv * verify_score + we * extract_score) / ((wv + we) or 1.0))
    # worst first: what failed, then the document's own reason codes, then what went well
    said = [verify_said] + name_said
    said += [t for t in (_reason_text(c) for c in codes) if t not in said]
    bad = [s for s in said if s in {_text("failed", status=status), _text("review", status=status),
                                    _text("name_missing")}]
    said = bad + [s for s in said if s not in bad]
    reading = round(float(name.reading), 3) if (field and name and name.present and name.reading is not None) else None
    return {"score": score, "band": _band(score),
            "verify": {"score": verify_score, "status": status},
            "extract": ({"field": "name", "score": extract_score, "reading": reading} if field else None),
            "reasons": said}


# ---------------------------------------------------------------------------------------------------------------------
# the adapters: one reader's result -> its status, checks, reason codes and the name's signal (no value leaves them)
# ---------------------------------------------------------------------------------------------------------------------

def from_pan(out: dict[str, Any], status: str) -> dict[str, Any]:
    """The document agent's PAN result (process_document's dict) and the status the PAN API answers with."""
    extraction = out.get("extraction") or {}
    value = (extraction.get("fields") or {}).get("name")
    disagree = any(isinstance(r, dict) and r.get("field") == "name" and r.get("reason") == "ENGINES_DISAGREE"
                   for r in out.get("review_fields") or [])
    name = Signal(present=value not in (None, ""), reading=(extraction.get("field_quality") or {}).get("name"),
                  cross_check="FAIL" if disagree else None)
    verification = out.get("verification") or {}
    return confidence("PAN", status=status, name=name, checks=verification.get("checks") or {},
                      reasons=verification.get("reason_codes") or [])


def from_passbook(analysis: Any) -> dict[str, Any]:
    """The passbook service's Analysis: the holder name's own confidence and status, the verdict's checks."""
    f = (getattr(analysis, "fields", None) or {}).get("account_holder_name")
    status = str(getattr(f, "status", "") or "")
    present = f is not None and status != "MISSING" and getattr(f, "value", None) not in (None, "")
    own = {"AMBIGUOUS": "REVIEW", "INVALID": "FAIL", "UNREADABLE": "FAIL"}.get(status)
    name = Signal(present=present, reading=getattr(f, "confidence", None) if present else None, format=own)
    verdict = getattr(analysis, "verdict", None)
    return confidence("PASSBOOK", status=str(getattr(verdict, "status", "")),
                      name=name, checks={c.name: c.result for c in getattr(verdict, "checks", None) or []},
                      reasons=getattr(verdict, "reasons", None) or [])


def _reader_name(name: Any) -> Signal:
    """A marksheet-reader name (marksheet / graduation): its row confidence; LOW_CONFIDENCE is a REVIEW."""
    if not getattr(name, "value", None):
        return Signal(present=False)
    status = str(getattr(name, "status", "") or "")
    return Signal(present=True, reading=getattr(name, "confidence", None) or None,
                  format="REVIEW" if status == "LOW_CONFIDENCE" else "PASS" if status == "FOUND" else None)


def from_marksheet(result: Any, status: str, reasons: Iterable[str]) -> dict[str, Any]:
    """`status` / `reasons` as the marksheet API answers (it may turn a VERIFIED into WRONG_CLASS)."""
    return confidence("MARKSHEET", status=status, name=_reader_name(getattr(result, "name", None)), reasons=reasons)


def from_graduation(result: Any) -> dict[str, Any]:
    return confidence("GRADUATION", status=str(getattr(result, "status", "")),
                      name=_reader_name(getattr(result, "name", None)), reasons=getattr(result, "reasons", None) or [])


def from_aadhaar_seeding(result: Any) -> dict[str, Any]:
    """The NPCI screenshot carries no name; no Aadhaar number is read or scored here."""
    return confidence("AADHAAR_SEEDING", status=str(getattr(result, "status", "")),
                      reasons=getattr(result, "reasons", None) or [])


def from_resume(analysis: Any) -> dict[str, Any]:
    verdict = getattr(analysis, "verdict", None)
    name = Signal(present=bool(getattr(getattr(analysis, "resume", None), "name", None)))
    return confidence("RESUME", status=str(getattr(verdict, "status", "")), name=name,
                      checks={c.name: c.result for c in getattr(verdict, "checks", None) or []},
                      reasons=getattr(verdict, "reasons", None) or [])


def for_signature(status: str, reasons: Iterable[str]) -> dict[str, Any]:
    """A signature carries no name: its own checks (present / sharp / whole / handwritten) are the score."""
    return confidence("SIGNATURE", status=status, reasons=reasons)


__all__ = ["Signal", "cfg", "confidence", "for_signature", "from_aadhaar_seeding", "from_graduation",
           "from_marksheet", "from_pan", "from_passbook", "from_resume"]
