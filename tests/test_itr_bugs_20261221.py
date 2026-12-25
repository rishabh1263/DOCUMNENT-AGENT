"""ITR bugs found 2026-12-21 (each reproduced on crafted text before the fix)."""
import datetime

from app.agents.itr import extract as X
from app.agents.itr.schemas import ITRStatus

BASE = ("INDIAN INCOME TAX RETURN ACKNOWLEDGEMENT\nAssessment Year\n2025-26\nAcknowledgement Number : 123456789012345\n"
        "Name\nRAVI KUMAR\nPAN\nABCPK1234F\nForm Number\nITR-4\nDate of filing : 31-Jul-2025\n")


def test_total_income_is_not_gross_total_income():
    r = X._parse([BASE + "Gross Total Income\n9,00,000\nTotal Income\n7,50,000\n"], "DIGITAL", 1)
    assert r.total_income == 750000


def test_assessment_year_is_read_under_its_caption():
    assert X._assessment_year("Previous Year 2024-25\nAssessment Year\n2025-26") == "2025-26"
    assert X._assessment_year("Assessment Year 2023-2024") == "2023-24"
    assert X._assessment_year("generated 2025-07-31") is None              # a date is not a year


def test_the_verifier_name_stops_before_the_pan():
    r = X._parse([BASE + "filed and verified by\nSURESH KUMAR HAVING PAN ABCPK1234F\n"], "DIGITAL", 1)
    assert r.verified_by == "SURESH KUMAR"
    r = X._parse([BASE + "and verified by\nSURESH\nKUMAR\nhaving PAN ABCPK1234F\n"], "DIGITAL", 1)
    assert r.verified_by == "SURESH KUMAR"                                   # a name wrapped onto the next line


def test_figures_not_read_are_never_success():
    r = X._parse([BASE + "Total Income\n7,50,000\n"], "DIGITAL", 1)
    assert r.reconciliation == "NOT_ATTEMPTED" and r.status == ITRStatus.PARTIAL


def test_the_latest_assessment_year_that_can_exist():
    assert X._latest_assessment_year(datetime.date(2026, 12, 21)) == "2026-27"
    assert X._latest_assessment_year(datetime.date(2026, 2, 1)) == "2025-26"


def test_a_bundle_takes_the_latest_year():
    old = BASE.replace("2025-26", "2023-24") + "Total Income\n5,00,000\n"
    new = BASE + "Total Income\n7,50,000\n"
    r = X._best_acknowledgement([old, new], "SCANNED", 2)
    assert r.assessment_year == "2025-26" and r.total_income == 750000
