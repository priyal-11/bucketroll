"""Rolling-origin backtest of charge-off forecasts against the flat loss rate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .book import Book
from .forecast import forecast
from .months import label
from .rolls import DEFAULT_CREDIBILITY, DEFAULT_WINDOW
from .states import CO, state_names

METHODS = ("seasonal", "pooled", "flat")
EXTRA_METHODS = ("seasonal_split",)


def flat_monthly_rate(book: Book, origin: int) -> float:
    """Trailing-twelve-month charge-offs over average balance, as a monthly rate."""
    window = book.window(origin - 11, origin)
    charged = window.loc[window["to_state"] == CO, "balance"].sum()
    balances = book.active_balance_by_month()
    average = balances.reindex(range(origin - 11, origin + 1)).fillna(0.0).mean()
    return float(charged / average / 12.0) if average > 0 else 0.0


def actual_charge_offs(book: Book, origin: int, horizon: int) -> np.ndarray:
    """Charge-off dollars in months origin+1..origin+horizon among loans open at the origin.

    Entries for months beyond the end of the tape are NaN.
    """
    rows = book.rows_at(origin)
    open_loans = set(rows.loc[rows["state"] < CO, "lid"].to_numpy().tolist())
    window = book.window(origin + 1, origin + horizon)
    window = window[(window["to_state"] == CO) & window["lid"].isin(open_loans)]
    by_month = window.groupby("m")["balance"].sum()
    out = np.full(horizon, np.nan)
    for h in range(1, horizon + 1):
        if origin + h <= book.last_month:
            out[h - 1] = float(by_month.get(origin + h, 0.0))
    return out


MIN_HISTORY = 12  # one of each calendar month, so every seasonal roll rate has data behind it


def check_origins(book: Book, first_origin: int, last_origin: int) -> None:
    """Raise ValueError unless the origins have a year of history and something to score.

    The first origin needs ``MIN_HISTORY`` months of tape before it, or the roll rates rest on a
    stub of history. The first origin must also fall before the last tape month: an origin at
    the end of the tape has no later month to compare against.
    """
    earliest = book.first_month + MIN_HISTORY
    if first_origin < earliest:
        raise ValueError(
            f"the first origin needs {MIN_HISTORY} months of history; "
            f"the earliest origin on this tape is {label(earliest)}"
        )
    if first_origin >= book.last_month:
        raise ValueError(
            f"nothing to score: the tape ends {label(book.last_month)}, "
            f"so the first origin must be earlier"
        )


@dataclass(frozen=True)
class BacktestResult:
    detail: pd.DataFrame  # origin, horizon, method, forecast, actual

    def summary(self) -> pd.DataFrame:
        """WAPE and bias by horizon and method, pooled over origins."""
        rows = []
        for (horizon, method), part in self.detail.groupby(["horizon", "method"], sort=True):
            actual = part["actual"].sum()
            if actual <= 0:  # WAPE and bias are undefined with no charge-offs to compare to
                continue
            error = (part["forecast"] - part["actual"]).abs().sum()
            rows.append(
                {
                    "horizon": horizon,
                    "method": method,
                    "wape": float(error / actual),
                    "bias": float((part["forecast"].sum() - actual) / actual),
                    "origins": int(len(part)),
                }
            )
        return pd.DataFrame(rows)

    def wape(self, method: str, horizon: int) -> float:
        s = self.summary()
        return float(s[(s["method"] == method) & (s["horizon"] == horizon)]["wape"].iloc[0])


def backtest(
    book: Book,
    first_origin: int,
    last_origin: int,
    horizon: int = 6,
    *,
    methods: tuple[str, ...] = METHODS,
    window: int = DEFAULT_WINDOW,
    credibility: float = DEFAULT_CREDIBILITY,
) -> BacktestResult:
    """Forecast from every origin with data up to that origin only; compare to what happened."""
    check_origins(book, first_origin, last_origin)
    records = []
    for origin in range(first_origin, last_origin + 1):
        actual = actual_charge_offs(book, origin, horizon)
        runs: dict[str, np.ndarray] = {}
        kwargs = {"window": window, "credibility": credibility}
        pooled = forecast(book, origin, horizon, seasonal=False, **kwargs)
        if "seasonal" in methods:
            runs["seasonal"] = (
                forecast(book, origin, horizon, **kwargs).table()["charge_offs"].to_numpy()
            )
        if "seasonal_split" in methods:
            runs["seasonal_split"] = (
                forecast(book, origin, horizon, split_repeat=True, **kwargs)
                .table()["charge_offs"]
                .to_numpy()
            )
        if "pooled" in methods:
            runs["pooled"] = pooled.table()["charge_offs"].to_numpy()
        if "flat" in methods:
            names = state_names(False)
            live = pooled.chain.balances[:, : len(names) - 2].sum(axis=1)
            runs["flat"] = flat_monthly_rate(book, origin) * live[:-1]
        for method in methods:
            for h in range(1, horizon + 1):
                if not np.isnan(actual[h - 1]):
                    records.append((origin, h, method, float(runs[method][h - 1]), actual[h - 1]))
    detail = pd.DataFrame(records, columns=["origin", "horizon", "method", "forecast", "actual"])
    return BacktestResult(detail)


__all__ = ["METHODS", "BacktestResult", "backtest"]
