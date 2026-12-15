"""
The document taxonomy: every section, every document expected within it.

AUTHORITATIVE AND COMPLETE. These 23 rows are the lender's list of
(DocumentSectionName -> ExpectedDocumentName). Each row stays a row: two rows
that are verified by the same machinery ("Age Proof -> PAN" and "Identity
Proof -> PAN") are still two rows, because a section is a REQUIREMENT and the
document is what satisfies it.

EACH ROW NAMES:

    document_type   what the row resolves to. A real document class where one
                    exists (PAN, PASSPORT, BANK_STATEMENT ...); a GENERIC
                    CATEGORY where the row names a category rather than a
                    document (GOVT_ISSUED_DOCUMENT, ID_PROOF, ADDRESS_PROOF).
                    A generic category is never silently turned into PAN,
                    Aadhaar or a licence.
    generic         True for those categories.

Which issuer, if any, can confirm a document is decided per `document_type`
by the provider registry in issuer.py -- not here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TaxonomyEntry:
    number: int
    section: str
    expected_document: str
    document_type: str
    generic: bool = False


#: The 23 rows, in the order the lender lists them.
TAXONOMY: tuple[TaxonomyEntry, ...] = (
    # AGE PROOF
    TaxonomyEntry(1, "Age Proof", "Govt. Issued Document", "GOVT_ISSUED_DOCUMENT", generic=True),
    TaxonomyEntry(2, "Age Proof", "PAN", "PAN"),
    TaxonomyEntry(3, "Age Proof", "Passport", "PASSPORT"),
    TaxonomyEntry(4, "Age Proof", "Aadhar", "AADHAAR"),
    TaxonomyEntry(5, "Age Proof", "Driving License", "DRIVING_LICENCE"),
    TaxonomyEntry(6, "Age Proof", "Mark Sheet", "MARK_SHEET"),
    TaxonomyEntry(7, "Age Proof", "Voter ID", "VOTER_ID"),
    # SIGNATURE VERIFICATION
    TaxonomyEntry(8, "Signature Verification", "Bank Sign Verification", "BANK_SIGNATURE"),
    TaxonomyEntry(9, "Signature Verification", "PAN", "PAN"),
    TaxonomyEntry(10, "Signature Verification", "Driving License", "DRIVING_LICENCE"),
    TaxonomyEntry(11, "Signature Verification", "Passport", "PASSPORT"),
    # IDENTITY PROOF
    TaxonomyEntry(12, "Identity Proof", "Govt. Issued Document", "GOVT_ISSUED_DOCUMENT", generic=True),
    TaxonomyEntry(13, "Identity Proof", "PAN", "PAN"),
    TaxonomyEntry(14, "Identity Proof", "ID Proof", "ID_PROOF", generic=True),
    TaxonomyEntry(15, "Identity Proof", "Address Proof", "ADDRESS_PROOF", generic=True),
    TaxonomyEntry(16, "Identity Proof", "Aadhar", "AADHAAR"),
    TaxonomyEntry(17, "Identity Proof", "Driving License", "DRIVING_LICENCE"),
    # INCOME PROOF
    TaxonomyEntry(18, "Income Proof", "ITR Return Document", "ITR"),
    TaxonomyEntry(19, "Income Proof", "Bank statement", "BANK_STATEMENT"),
    TaxonomyEntry(20, "Income Proof", "Salary Slip", "SALARY_SLIP"),
    # PROPERTY OWNERSHIP PROOF
    TaxonomyEntry(21, "Property Ownership Proof", "Sale Deed", "SALE_DEED"),
    # BUSINESS PHOTOGRAPHS
    TaxonomyEntry(22, "Business Photographs", "Business Proof1", "BUSINESS_PROOF_1"),
    TaxonomyEntry(23, "Business Photographs", "Business Proof2", "BUSINESS_PROOF_2"),
)

#: The generic categories. Each is a requirement some document satisfies,
#: never a document with an issuer of its own.
GENERIC_CATEGORIES = frozenset(e.document_type for e in TAXONOMY if e.generic)


def _key(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())


_BY_NAME = {(_key(e.section), _key(e.expected_document)): e for e in TAXONOMY}


def resolve(section: str, expected_document: str) -> TaxonomyEntry | None:
    """The row for a (section, expected document) pair, or None."""
    return _BY_NAME.get((_key(section), _key(expected_document)))


def document_types() -> frozenset[str]:
    """Every document type or category the taxonomy resolves to."""
    return frozenset(e.document_type for e in TAXONOMY)


def section_key(section: str) -> str:
    """"Age Proof" -> "AGE_PROOF": how a section is named in configuration."""
    return re.sub(r"[^A-Z0-9]+", "_", str(section or "").upper()).strip("_")


def sections() -> dict[str, tuple[str, ...]]:
    """
    Section -> the document types that can satisfy it, in the lender's order.

    THE TAXONOMY IS NOT A CHECKLIST. This says what COULD evidence a
    section; which sections a case actually needs is decided by policy
    (app/agents/policy/engine.py) from stage, product and case attributes.
    """
    out: dict[str, list[str]] = {}
    for entry in TAXONOMY:
        types = out.setdefault(section_key(entry.section), [])
        if entry.document_type not in types:
            types.append(entry.document_type)
    return {name: tuple(types) for name, types in out.items()}


# ---- THE EXPECTED DOCUMENT MASTER (owner 2026-12-09, app/config/expected_document_master.yaml) ----------------------

def master() -> dict:
    """The lender's Expected Document Master: rows by id, plus the DocClass aliases. {} when the file is missing."""
    return _master()


def _load_master() -> dict:
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parents[2] / "config" / "expected_document_master.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return {"rows": {int(r["id"]): r for r in data.get("rows") or []},
            "aliases": {str(k).upper(): str(v).upper() for k, v in (data.get("doc_class_aliases") or {}).items()},
            "enforce_confidence_threshold": bool(data.get("enforce_confidence_threshold", False))}


_MASTER_CACHE: dict | None = None


def _master() -> dict:
    global _MASTER_CACHE
    if _MASTER_CACHE is None:
        _MASTER_CACHE = _load_master()
    return _MASTER_CACHE


def master_row(number: int) -> dict | None:
    """The master's row for a taxonomy row number (same numbering, 1-23)."""
    return _master().get("rows", {}).get(int(number))


def is_active(entry: TaxonomyEntry) -> bool:
    """IsActive in the master; a row the master does not list stays active (nothing silently dropped)."""
    row = master_row(entry.number)
    return True if row is None else bool(row.get("active", True))


def doc_class_alias(value: str | None) -> str | None:
    """A master DocClass code (VID, PAY_SLIP, DRIVING_LICENSE, AADHAAR_CARD ...) -> this service's class name."""
    if value is None:
        return None
    key = re.sub(r"[^A-Z0-9_]", "", str(value).upper())
    return _master().get("aliases", {}).get(key, value)


def confidence_threshold_enforced() -> bool:
    """Whether the master's ConfidenceThreshold decides: env DOC_MASTER_CONFIDENCE_ENFORCED when set, else the
    yaml's enforce_confidence_threshold (both default off until measured)."""
    import os

    if (os.getenv("DOC_MASTER_CONFIDENCE_ENFORCED") or "").strip():
        from app.services.doc_feature_flags import enabled as _flag

        return _flag("DOC_MASTER_CONFIDENCE_ENFORCED")
    return bool(_master().get("enforce_confidence_threshold", False))


def confidence_threshold(document_type: str, section: str | None = None) -> float | None:
    """The master's ConfidenceThreshold (0-1) for a document type (in a section, when given); None when none."""
    for entry in TAXONOMY:
        if entry.document_type != document_type or (section and section_key(entry.section) != section_key(section)):
            continue
        row = master_row(entry.number)
        if row and float(row.get("confidence_threshold") or 0) > 0:
            return float(row["confidence_threshold"]) / 100.0
    return None


def accepted_for(section: str) -> tuple[str, ...]:
    """
    The concrete document types that satisfy a section. A GENERIC category
    (GOVT_ISSUED_DOCUMENT, ID_PROOF, ADDRESS_PROOF) is left out: a category
    is not a document anyone can upload. A row the Expected Document Master
    marks INACTIVE (IsActive 0) does not satisfy its section (2026-12-09).
    """
    from app.services.doc_feature_flags import enabled as _flag

    if not _flag("DOC_EXPECTED_MASTER_ENABLED"):      # the lender's 23 rows as before the master (2026-12-09)
        return tuple(t for t in sections().get(section_key(section), ()) if t not in GENERIC_CATEGORIES)
    known = {e.document_type for e in TAXONOMY if not e.generic}
    out: list[str] = []
    for entry in TAXONOMY:
        if section_key(entry.section) != section_key(section) or not is_active(entry):
            continue
        if entry.generic:
            # a category row ("Address Proof") is satisfied by the master's DocClass list, mapped to this service's
            # classes -- only classes it can read (a utility bill has no reader here, so it is not offered)
            row = master_row(entry.number) or {}
            types = [doc_class_alias(str(c).upper()) for c in row.get("doc_classes") or []]
            types = [t for t in types if t in known]
        else:
            types = [entry.document_type]
        for t in types:
            if t not in out:
                out.append(t)
    return tuple(out)


__all__ = ["GENERIC_CATEGORIES", "TAXONOMY", "TaxonomyEntry", "accepted_for", "confidence_threshold",
           "doc_class_alias", "document_types", "is_active", "master", "master_row", "resolve", "section_key",
           "sections"]
