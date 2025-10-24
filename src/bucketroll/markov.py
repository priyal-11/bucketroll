"""Checking the Markov assumption: does a B1 borrower's own history change the roll rate?"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import stats

from .backtest import BacktestResult, backtest
from .book import Book
from .states import B1, B2


@dataclass(frozen=True)
class MarkovCheck:
    """B1-to-B2 roll rates of first-time and repeat delinquents."""

    first_n: int
    first_rolls: int
    repeat_n: int
    repeat_rolls: int
    first_rate: float
    repeat_rate: float
    ratio: float
    ci_low: float
    ci_high: float
    p_value: float


def markov_check(book: Book, as_of: int | None = None) -> MarkovCheck:
    """Rate ratio of repeat to first-time B1-to-B2 roll (Wald interval and test on the log ratio).

    Repeat means the loan was 30+ days past due before the month began. Under a first-order
    Markov chain on the delinquency bucket alone the ratio would be 1.
    """
    as_of = book.last_month if as_of is None else as_of
    sel = book.window(book.first_month, as_of)
    sel = sel[sel["from_state"] == B1]
    repeat = sel["repeat"].to_numpy(bool)
    rolled = (sel["to_state"] == B2).to_numpy()
    n_r, x_r = int(repeat.sum()), int(rolled[repeat].sum())
    n_f, x_f = int((~repeat).sum()), int(rolled[~repeat].sum())
    if min(x_r, x_f) == 0 or min(n_r, n_f) == 0:
        raise ValueError("not enough B1 history to compare first-time and repeat delinquents")
    p_r, p_f = x_r / n_r, x_f / n_f
    log_ratio = math.log(p_r / p_f)
    se = math.sqrt(1 / x_r - 1 / n_r + 1 / x_f - 1 / n_f)
    z = stats.norm.ppf(0.975)
    p_value = float(2 * stats.norm.sf(abs(log_ratio) / se))
    return MarkovCheck(
        n_f,
        x_f,
        n_r,
        x_r,
        p_f,
        p_r,
        p_r / p_f,
        math.exp(log_ratio - z * se),
        math.exp(log_ratio + z * se),
        p_value,
    )


def split_comparison(
    book: Book, first_origin: int, last_origin: int, horizon: int = 6
) -> BacktestResult:
    """Seasonal backtest with B1 unsplit (``seasonal``) and split (``seasonal_split``)."""
    return backtest(
        book, first_origin, last_origin, horizon, methods=("seasonal", "seasonal_split")
    )
