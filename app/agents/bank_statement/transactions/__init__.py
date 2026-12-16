"""
Phase 6: transaction extraction and normalization, in stages that never reach into each other:

    tokens.py    1  words with page positions (digital words, or OCR lines split into words)
    columns.py   2  where the transaction table is and what each column means (header, carried, or inferred)
    rows.py      3  transaction rows: bounded by dates, narration continuation lines joined, repeated headers skipped
    amounts.py   4  debit / credit / balance interpretation          dates.py  5  date normalization
    normalize.py 6  description + standard schema + per-field confidence
    extract.py      entry point: pages -> {"transactions": [...], "transaction_summary": {...}}

No bank-specific code: one configurable caption vocabulary and the page geometry decide everything.
"""
