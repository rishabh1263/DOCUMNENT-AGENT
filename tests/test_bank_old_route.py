"""Fixes to the document-agent bank statement reader (found on real statements)."""
from decimal import Decimal

from app.agents.bank_statement import parse as P
from app.agents.bank_statement import tables as T

MAPPING = {"date": 0, "narration": 1, "debit": 2, "credit": 3, "balance": 4}


def test_dd_mon_yy_dates():
    assert str(P.parse_date("15-MAR-25")) == "2025-03-15"
    assert str(P.parse_date("5/May/25")) == "2025-05-05"


def test_negative_balance_keeps_its_sign():
    assert P.parse_balance("-23,821.16") == Decimal("-23821.16")
    assert P.parse_balance("1,000.00") == Decimal("1000.00")
    assert P.parse_amount("-500.00") == Decimal("500.00")          # movements are unsigned


def test_account_number_prefers_the_labelled_one():
    text = "MICR : 400240166\nAccount No : 50100689185590\nCust ID : 268087804"
    assert P.mask_account(text) == "XXXXXXXXXX5590"
    assert P.mask_account("MICR 400240166\nCIF 268087804\nsome number 123456789012") == "XXXXXXXX9012"


def test_summary_block_is_not_a_transaction():
    rows = [["09-FEB-26", "ATM", "1,000.00", "0.00", "181.02"],
            ["", "Debit Count", "48", "", "181.02"]]
    out, open_row = T.rows_to_transactions(rows, MAPPING, 1)
    out += T.flush(open_row, 1)
    assert len(out) == 1 and out[0].debit == Decimal("1000.00")
