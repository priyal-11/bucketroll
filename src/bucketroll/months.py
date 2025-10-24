"""Month arithmetic on integer month indexes (year * 12 + month - 1)."""

from __future__ import annotations

import pandas as pd


def to_index(value: str | pd.Timestamp) -> int:
    """Month index of a date or a ``YYYY-MM`` / ``YYYY-MM-DD`` string."""
    ts = pd.Timestamp(value)
    return ts.year * 12 + ts.month - 1


def to_month_end(index: int) -> pd.Timestamp:
    """Last calendar day of the month with this index."""
    return pd.Timestamp(year=index // 12, month=index % 12 + 1, day=1) + pd.offsets.MonthEnd(0)


def calendar_month(index: int) -> int:
    """Calendar month 1-12 of a month index."""
    return index % 12 + 1


def label(index: int) -> str:
    """``YYYY-MM`` label of a month index."""
    return f"{index // 12}-{index % 12 + 1:02d}"


def parse_range(text: str) -> tuple[int, int]:
    """Parse ``2024-07:2025-12`` into inclusive month indexes."""
    if ":" not in text:
        raise ValueError(f"expected START:END such as 2024-07:2025-12, got {text!r}")
    first, last = text.split(":", 1)
    lo, hi = to_index(first), to_index(last)
    if hi < lo:
        raise ValueError(f"range {text!r} ends before it starts")
    return lo, hi
