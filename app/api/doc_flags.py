"""
PER-REQUEST FLAGS FOR THE IDENTITY-DOCUMENT APIS (2026-11-27 owner: "sirf config se kaam nhi chalega").

PAN, Driving Licence, Voter ID and Passport answers can be shaped by the caller on each request:

    mask=true      ID numbers, names, addresses and the date of birth come back masked (AB******4K, R*** S***,
                   1980-**-**), and the raw OCR evidence behind each value is dropped -- for callers that only
                   need the verdict and must not hold the identity data.

The extraction / verification switches themselves are on each route (operation, extract, include_checks).
"""

from __future__ import annotations

import re
from typing import Any

_ID_HINTS = ("number", "_no", "epic", "pan", "licence", "license", "passport", "mrz", "aadhaar", "uid")
_NAME_HINTS = ("name", "guardian", "father", "mother", "spouse", "husband")
_DATE_HINTS = ("date_of_birth", "dob", "birth")
_ADDRESS_HINTS = ("address", "place", "pin")


def _mask_id(v: str) -> str:
    s = re.sub(r"\s+", "", v)
    return s[:2] + "*" * max(0, len(s) - 3) + s[-1:] if len(s) > 3 else "***"


def _mask_name(v: str) -> str:
    return " ".join(w[:1] + "***" for w in v.split()) or "***"


def _mask_date(v: str) -> str:
    year = re.search(r"(19|20)\d{2}", v)
    return f"{year.group(0)}-**-**" if year else "****-**-**"


def mask_value(key: str, value: Any) -> Any:
    """The masked form of one field's value, chosen by what the field holds (judged from its name)."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, list):
        return [mask_value(key, v) for v in value]
    v, k = str(value), key.lower()
    if not v.strip():
        return value
    if any(h in k for h in _DATE_HINTS):
        return _mask_date(v)
    if any(h in k for h in _NAME_HINTS):
        return _mask_name(v)
    if any(h in k for h in _ADDRESS_HINTS):
        return v[:3] + "***"
    if any(h in k for h in _ID_HINTS):
        return _mask_id(v)
    return value                                    # gender, vehicle class, issue / expiry dates: not identifying


def mask_fields(fields: Any) -> Any:
    """Mask a {name: field} mapping in place (a field is a dict with `value` or the bare value) and return it.
    Raw OCR evidence and name comparison keys are dropped: they carry the same personal data unmasked."""
    if not isinstance(fields, dict):
        return fields
    for key, f in list(fields.items()):
        if isinstance(f, dict):
            if "value" in f:
                f["value"] = mask_value(key, f["value"])
            for raw in ("evidence", "match_key", "raw", "raw_text", "normalized", "normalised"):
                if raw in f:
                    f[raw] = None
        else:
            fields[key] = mask_value(key, f)
    return fields


def mask_result(result: Any, mask: bool) -> Any:
    """A DocumentExtractionResult (or anything with a `fields` mapping of ExtractedField) masked in place."""
    if not mask or result is None:
        return result
    for key, f in (getattr(result, "fields", None) or {}).items():
        if hasattr(f, "value"):
            f.value = mask_value(key, f.value)
            for raw in ("evidence", "match_key"):
                if hasattr(f, raw):
                    setattr(f, raw, None)
    return result
