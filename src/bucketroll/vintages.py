"""Vintage drift: observed vs GLM-expected current-to-B1 transitions per origination quarter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from . import states as st
from .book import Book

AGE_BINS = [-1, 3, 6, 12, 24, 10_000]
AGE_LABELS = ["0-3", "4-6", "7-12", "13-24", "25+"]


@dataclass(frozen=True)
class VintageResult:
    table: pd.DataFrame  # vintage, exposures, observed, expected, ratio, p_value, q_value
    coefficients: pd.DataFrame  # term, estimate, std_error


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(adjusted, 1.0)
    return q


def poisson_p_value(observed: int, expected: float) -> float:
    """Exact two-sided Poisson p-value (twice the smaller tail, capped at 1)."""
    lower = stats.poisson.cdf(observed, expected)
    upper = stats.poisson.sf(observed - 1, expected)
    return float(min(1.0, 2.0 * min(lower, upper)))


def vintage_drift(book: Book, as_of: int | None = None) -> VintageResult:
    """Fit a binomial GLM of C-to-B1 on calendar month, age band and score band.

    Each origination-quarter vintage is then compared with the sum of its fitted
    probabilities: observed/expected ratio, exact Poisson p-value, Benjamini-Hochberg q.
    """
    as_of = book.last_month if as_of is None else as_of
    attrs = book.loan_attributes()
    sel = book.window(book.first_month, as_of)
    sel = sel[(sel["from_state"] == st.C) & (sel["to_state"] >= 0)]
    frame = pd.DataFrame(
        {
            "month": sel["m"].to_numpy() % 12 + 1,
            "age_band": pd.cut(sel["age"], AGE_BINS, labels=AGE_LABELS).astype(str).to_numpy(),
            "band": attrs["score_band"].to_numpy()[sel["lid"].to_numpy()],
            "vintage": attrs["origination_date"]
            .dt.to_period("Q")
            .astype(str)
            .to_numpy()[sel["lid"].to_numpy()],
            "event": (sel["to_state"] == st.B1).to_numpy().astype(int),
        }
    )
    cells = ["month", "age_band", "band"]
    by_cell = frame.groupby(cells, as_index=False).agg(n=("event", "size"), events=("event", "sum"))
    by_cell["fail"] = by_cell["n"] - by_cell["events"]
    model = smf.glm(
        "events + fail ~ C(month) + C(age_band) + C(band)",
        data=by_cell,
        family=sm.families.Binomial(),
    ).fit()
    by_cell["p_hat"] = model.predict(by_cell)

    by_vintage = frame.groupby(cells + ["vintage"], as_index=False).agg(
        n=("event", "size"), events=("event", "sum")
    )
    by_vintage = by_vintage.merge(by_cell[cells + ["p_hat"]], on=cells, how="left")
    by_vintage["expected"] = by_vintage["n"] * by_vintage["p_hat"]
    table = (
        by_vintage.groupby("vintage", as_index=False)
        .agg(exposures=("n", "sum"), observed=("events", "sum"), expected=("expected", "sum"))
        .sort_values("vintage", kind="stable")
        .reset_index(drop=True)
    )
    table["ratio"] = table["observed"] / table["expected"]
    table["p_value"] = [
        poisson_p_value(int(o), float(e))
        for o, e in zip(table["observed"], table["expected"], strict=True)
    ]
    table["q_value"] = benjamini_hochberg(table["p_value"].to_numpy())
    coefs = pd.DataFrame(
        {
            "term": model.params.index,
            "estimate": model.params.to_numpy(),
            "std_error": model.bse.to_numpy(),
        }
    )
    return VintageResult(table, coefs)
