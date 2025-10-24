"""Run-off forecast: balance vector times month-specific matrices, with a conservation check."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .book import Book
from .months import label
from .rolls import DEFAULT_CREDIBILITY, DEFAULT_WINDOW, RollModel, estimate
from .states import CO, active_count, state_names

TOLERANCE = 0.01


@dataclass(frozen=True)
class Chain:
    """Result of rolling a balance vector forward."""

    balances: np.ndarray  # (H + 1, S): opening, then month-end state balances
    principal: np.ndarray  # (H,) principal collected each month

    @property
    def horizon(self) -> int:
        return len(self.principal)

    def conservation_gap(self) -> np.ndarray:
        """State balances plus cumulative principal minus the opening balance, per month."""
        total = self.balances.sum(axis=1) + np.concatenate([[0.0], np.cumsum(self.principal)])
        return total[1:] - total[0]


def roll_forward(
    opening: np.ndarray,
    matrices: list[np.ndarray] | np.ndarray,
    principal_rate: np.ndarray | None = None,
) -> Chain:
    """Apply scheduled principal, then one transition matrix per month.

    Principal is collected at ``principal_rate`` (by state) from each state's balance; what
    remains is redistributed by the matrix row. Absorbing states hold their cumulative amounts.
    """
    size = len(opening)
    rate = np.zeros(size) if principal_rate is None else np.asarray(principal_rate, float)
    balances = [np.asarray(opening, float)]
    principal = []
    for matrix in matrices:
        now = balances[-1]
        collected = now * rate
        balances.append((now - collected) @ np.asarray(matrix, float))
        principal.append(collected.sum())
    return Chain(np.vstack(balances), np.array(principal))


def opening_book(book: Book, as_of: int, split_repeat: bool = False) -> np.ndarray:
    """State balances of the loans still on the books at ``as_of``."""
    rows = book.rows_at(as_of)
    rows = rows[rows["state"] < CO]
    names = state_names(split_repeat)
    vec = np.zeros(len(names))
    for code, name in enumerate(("C", "B1", "B2", "B3", "B4")):
        part = rows[rows["state"] == code]
        if split_repeat and name == "B1":
            vec[names.index("B1")] = part.loc[~part["ever30"], "balance"].sum()
            vec[names.index("B1R")] = part.loc[part["ever30"], "balance"].sum()
        else:
            vec[names.index(name)] = part["balance"].sum()
    return vec


@dataclass(frozen=True)
class Forecast:
    """A run-off forecast of the as-of book (no new originations)."""

    as_of: int
    states: tuple[str, ...]
    chain: Chain
    model: RollModel

    @property
    def months(self) -> list[int]:
        return [self.as_of + k for k in range(1, self.chain.horizon + 1)]

    def table(self) -> pd.DataFrame:
        """Monthly charge-offs, payoffs, principal collected, ending balance and gap."""
        co = self.states.index("CO")
        po = self.states.index("PO")
        bal = self.chain.balances
        live = bal[:, : active_count(self.states)].sum(axis=1)
        return pd.DataFrame(
            {
                "month": self.months,
                "charge_offs": np.diff(bal[:, co]),
                "payoffs": np.diff(bal[:, po]),
                "principal_collected": self.chain.principal,
                "ending_balance": live[1:],
                "conservation_gap": self.chain.conservation_gap(),
            }
        )

    def state_balances(self) -> pd.DataFrame:
        """Ending balance by state for every forecast month."""
        frame = pd.DataFrame(self.chain.balances[1:], columns=list(self.states))
        frame.insert(0, "month", self.months)
        return frame

    def max_gap(self) -> float:
        return float(np.abs(self.chain.conservation_gap()).max())


def forecast(
    book: Book,
    as_of: int,
    months: int = 12,
    *,
    seasonal: bool = True,
    split_repeat: bool = False,
    window: int = DEFAULT_WINDOW,
    weighting: str = "balance",
    credibility: float = DEFAULT_CREDIBILITY,
) -> Forecast:
    """Forecast ``months`` months of run-off from the book as it stood at ``as_of``.

    Only tape rows up to ``as_of`` are used, so a forecast from the full tape equals one
    from the tape truncated at ``as_of``.
    """
    if not book.first_month <= as_of <= book.last_month:
        raise ValueError(f"as_of {label(as_of)} is outside the tape")
    model = estimate(
        book,
        as_of,
        window=window,
        weighting=weighting,
        split_repeat=split_repeat,
        credibility=credibility,
    )
    opening = opening_book(book, as_of, split_repeat)
    matrices = [
        model.matrix_for(as_of + k) if seasonal else model.pooled for k in range(1, months + 1)
    ]
    chain = roll_forward(opening, matrices, model.principal_rate)
    result = Forecast(as_of, model.states, chain, model)
    if result.max_gap() > TOLERANCE:
        raise ArithmeticError(f"forecast leaks {result.max_gap():.4f} dollars")
    return result


def one_step_reconciliation(book: Book, origin: int) -> pd.DataFrame:
    """Forecast one month ahead from ``origin`` and compare with the tape at ``origin + 1``.

    Unlike the conservation gap, which holds for any row-stochastic matrix, this tests the
    estimates: the model sees only transitions up to ``origin``, and the month after is scored
    on the loans open at ``origin``. Columns: state, forecast, actual (balances at month end,
    absorbing states hold the amount that moved in that month).
    """
    if not book.first_month <= origin < book.last_month:
        raise ValueError(f"origin {label(origin)} needs a later month on the tape")
    result = forecast(book, origin, 1)
    at_origin = book.rows_at(origin)
    opening_ids = set(at_origin.loc[at_origin["state"] < CO, "lid"].to_numpy().tolist())
    nxt = book.rows_at(origin + 1)
    nxt = nxt[nxt["lid"].isin(opening_ids)]
    actual = nxt.groupby("state")["balance"].sum()
    names = result.states
    return pd.DataFrame(
        {
            "state": list(names),
            "forecast": result.chain.balances[1],
            "actual": [float(actual.get(code, 0.0)) for code in range(len(names))],
        }
    )
