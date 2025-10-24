"""Transition matrices (count- and balance-weighted, pooled and by calendar month)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .book import Book
from .months import calendar_month
from .states import B1, allowed_mask, state_names

WEIGHTINGS = ("balance", "count")
DEFAULT_WINDOW = 36
DEFAULT_CREDIBILITY = 150.0


@dataclass(frozen=True)
class RollModel:
    """Estimated transition structure as of one month."""

    states: tuple[str, ...]
    as_of: int
    window: int
    weighting: str
    pooled: np.ndarray  # (S, S) row-stochastic
    seasonal: np.ndarray  # (12, S, S), index = calendar month - 1
    observations: np.ndarray  # (12, S) loan-months behind each seasonal row
    principal_rate: np.ndarray  # (S,) principal collected / opening balance, by from-state

    def matrix_for(self, month: int) -> np.ndarray:
        """Seasonal matrix applying to a transition into ``month``."""
        return self.seasonal[calendar_month(month) - 1]


def state_indexes(trans: pd.DataFrame, split_repeat: bool) -> tuple[np.ndarray, np.ndarray]:
    """From/to state positions in the chosen state set (B1 split into first-time and repeat)."""
    from_idx = trans["from_state"].to_numpy(np.int64).copy()
    to_idx = trans["to_state"].to_numpy(np.int64).copy()
    if split_repeat:
        repeat = trans["repeat"].to_numpy(bool)
        # B1R takes position 2; everything from B2 up shifts by one.
        for arr, is_b1 in ((from_idx, from_idx == B1), (to_idx, to_idx == B1)):
            arr[arr > B1] += 1
            arr[is_b1 & repeat] = B1 + 1
    return from_idx, to_idx


def estimate(
    book: Book,
    as_of: int,
    *,
    window: int = DEFAULT_WINDOW,
    weighting: str = "balance",
    split_repeat: bool = False,
    credibility: float = DEFAULT_CREDIBILITY,
) -> RollModel:
    """Estimate matrices from transitions into the ``window`` months ending at ``as_of``.

    Nothing after ``as_of`` is read. Calendar-month matrices are shrunk towards the pooled
    matrix with weight ``n / (n + credibility)`` on the month's own row, ``n`` being the
    loan-months observed in that row, so thin rows (B3, B4) do not chase noise.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    names = state_names(split_repeat)
    size = len(names)
    sel = book.window(as_of - window + 1, as_of)
    from_idx, to_idx = state_indexes(sel, split_repeat)
    weights = sel["balance"].to_numpy(float) if weighting == "balance" else np.ones(len(sel))
    cal = (sel["m"].to_numpy(np.int64) % 12).astype(np.int64)

    flat = (cal * size + from_idx) * size + to_idx
    mass = np.bincount(flat, weights=weights, minlength=12 * size * size).reshape(12, size, size)
    seen = np.bincount(cal * size + from_idx, minlength=12 * size).reshape(12, size).astype(float)

    forbidden = ~allowed_mask(names)
    if (mass.sum(axis=0)[forbidden] > 0).any():
        raise ValueError("tape contains transitions the delinquency logic forbids; run validate")

    pooled = _rows(mass.sum(axis=0))
    seasonal = np.empty_like(mass)
    for c in range(12):
        own = _rows(mass[c])
        denom = seen[c][:, None] + credibility
        w = np.divide(seen[c][:, None], denom, out=np.zeros_like(denom), where=denom > 0)
        seasonal[c] = w * own + (1.0 - w) * pooled

    opening = np.bincount(from_idx, weights=sel["from_balance"].to_numpy(float), minlength=size)
    collected = np.bincount(from_idx, weights=sel["principal"].to_numpy(float), minlength=size)
    rate = np.divide(collected, opening, out=np.zeros(size), where=opening > 0)
    return RollModel(names, as_of, window, weighting, pooled, seasonal, seen, rate)


def _rows(mass: np.ndarray) -> np.ndarray:
    """Row-normalise a (S, S) mass matrix; rows with no mass stay put (identity)."""
    totals = mass.sum(axis=1, keepdims=True)
    out = np.where(totals > 0, mass / np.where(totals > 0, totals, 1.0), 0.0)
    for i in np.flatnonzero(totals[:, 0] == 0):
        out[i, i] = 1.0
    return out
