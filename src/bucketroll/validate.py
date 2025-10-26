"""Delinquency-logic checks on a loan tape; every issue names the loan and the month."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .states import B4, BASE_STATES, CO, PO, C

CENT = 0.01


@dataclass(frozen=True)
class Issue:
    loan_id: str
    month: str
    message: str

    def __str__(self) -> str:
        return f"loan {self.loan_id} {self.month}: {self.message}"


def _name(code: int) -> str:
    return BASE_STATES[code]


def validate(raw: pd.DataFrame) -> list[Issue]:
    """Return every violation in the tape, ordered by loan then month."""
    df = raw.sort_values(["loan_id", "month_end"], kind="stable").reset_index(drop=True)
    issues: list[Issue] = []
    month = df["month_end"].dt.strftime("%Y-%m").to_numpy()
    loan = df["loan_id"].to_numpy()

    def add(mask: np.ndarray, text) -> None:
        for i in np.flatnonzero(mask):
            issues.append(Issue(str(loan[i]), str(month[i]), text(i) if callable(text) else text))

    codes = df["state"].map({s: i for i, s in enumerate(BASE_STATES)})
    add(codes.isna().to_numpy(), lambda i: f"unknown state {df['state'].iloc[i]!r}")
    code = codes.fillna(-1).to_numpy(int)
    bal = df["balance"].to_numpy(float)
    paid = df["principal_paid"].to_numpy(float)
    sched = df["scheduled_principal"].to_numpy(float)
    m = (df["month_end"].dt.year * 12 + df["month_end"].dt.month - 1).to_numpy(np.int64)

    add(bal < 0, "negative balance")
    add(paid < 0, "negative principal paid")
    add(sched < 0, "negative scheduled principal")

    first = np.ones(len(df), dtype=bool)
    first[1:] = loan[1:] != loan[:-1]
    add(first & (code != C) & (code >= 0), "first row of a loan must be current")

    cont = ~first
    prev_code = np.roll(code, 1)
    prev_bal = np.roll(bal, 1)
    gap = cont & (m - np.roll(m, 1) != 1)
    add(gap, "months are not consecutive")
    after_end = cont & ((prev_code == CO) | (prev_code == PO))
    add(
        after_end,
        lambda i: (
            f"row after {'charge-off' if prev_code[i] == CO else 'payoff'}; "
            f"{'charged off' if prev_code[i] == CO else 'paid off'} is absorbing"
        ),
    )

    live = cont & (prev_code >= 0) & (prev_code < CO) & (code >= 0) & ~after_end
    bad_co = live & (code == CO) & (prev_code != B4)
    add(bad_co, lambda i: f"charge-off from {_name(prev_code[i])}; only B4 can charge off")
    bad_po = live & (code == PO) & (prev_code != C)
    add(bad_po, lambda i: f"paid off from {_name(prev_code[i])}; only a current loan can pay off")
    jump = live & (code > prev_code) & (code < CO) & ~((prev_code == C) & (code == 1))
    jump &= code - prev_code > 1
    add(
        jump,
        lambda i: (
            f"moved {_name(prev_code[i])} to {_name(code[i])}: at most one bucket forward a month"
        ),
    )
    partial = live & (code < prev_code) & (code != C)
    add(
        partial,
        lambda i: f"moved back {_name(prev_code[i])} to {_name(code[i])} without curing to current",
    )
    check_acct = live & ~bad_co & ~bad_po & ~jump & ~partial
    off = check_acct & (np.abs(bal - (prev_bal - paid)) > CENT)
    add(off, "balance does not equal prior balance minus principal paid")

    issues.sort(key=lambda x: (x.loan_id, x.month, x.message))
    return issues
