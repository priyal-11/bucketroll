"""Hand-built tapes for small, checkable cases."""

from __future__ import annotations

import pandas as pd

from bucketroll.book import Book

COLUMNS = ["loan_id", "month_end", "state", "balance", "scheduled_principal", "principal_paid"]


def raw_tape(rows: list[tuple]) -> pd.DataFrame:
    """Rows are ``(loan, 'YYYY-MM', state, balance, paid)``; scheduled principal equals paid."""
    df = pd.DataFrame(
        [(loan, month, state, bal, paid, paid) for loan, month, state, bal, paid in rows],
        columns=COLUMNS,
    )
    df["month_end"] = pd.to_datetime(df["month_end"]) + pd.offsets.MonthEnd(0)
    return df


def book_of(rows: list[tuple]) -> Book:
    return Book.from_raw(raw_tape(rows))


# Three loans, January to April 2025; the expected counts are worked out in test_rolls.
SMALL = [
    ("L1", "2025-01", "C", 1000, 0),
    ("L1", "2025-02", "C", 900, 100),
    ("L1", "2025-03", "B1", 900, 0),
    ("L1", "2025-04", "B2", 900, 0),
    ("L2", "2025-01", "C", 500, 0),
    ("L2", "2025-02", "B1", 500, 0),
    ("L2", "2025-03", "C", 400, 100),
    ("L2", "2025-04", "PO", 350, 50),
    ("L3", "2025-01", "C", 200, 0),
    ("L3", "2025-02", "C", 100, 100),
    ("L3", "2025-03", "B1", 100, 0),
    ("L3", "2025-04", "B1", 100, 0),
]

# One borrower who is 30+ days past due, cures, and returns to B1 and then B2.
REPEAT = [
    ("R1", "2025-01", "C", 100, 0),
    ("R1", "2025-02", "B1", 100, 0),
    ("R1", "2025-03", "B2", 100, 0),
    ("R1", "2025-04", "C", 80, 20),
    ("R1", "2025-05", "B1", 80, 0),
    ("R1", "2025-06", "B2", 80, 0),
]
