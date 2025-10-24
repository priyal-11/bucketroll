"""Loading a loan tape and deriving the month-to-month transitions every analysis uses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .states import CO, CODE

TAPE_COLUMNS = ("loan_id", "month_end", "state", "balance", "scheduled_principal", "principal_paid")


def read_tape(path: Path) -> pd.DataFrame:
    """Read ``tape.csv`` as written by the generator (state kept as text)."""
    raw = pd.read_csv(path, dtype={"loan_id": str, "state": str})
    raw["month_end"] = pd.to_datetime(raw["month_end"])
    return raw


def read_loans(path: Path) -> pd.DataFrame:
    """Read ``loans.csv``."""
    loans = pd.read_csv(path, dtype={"loan_id": str, "score_band": str})
    loans["origination_date"] = pd.to_datetime(loans["origination_date"])
    return loans


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Sort a valid tape and add integer codes, month index, age and the ever-30+ flag."""
    df = raw.sort_values(["loan_id", "month_end"], kind="stable").reset_index(drop=True)
    lid = pd.factorize(df["loan_id"])[0]
    out = pd.DataFrame(
        {
            "lid": lid,
            "loan_id": df["loan_id"].to_numpy(),
            "m": (df["month_end"].dt.year * 12 + df["month_end"].dt.month - 1).to_numpy(np.int64),
            "state": df["state"].map(CODE).to_numpy(np.int8),
            "balance": df["balance"].to_numpy(float),
            "sched": df["scheduled_principal"].to_numpy(float),
            "principal": df["principal_paid"].to_numpy(float),
        }
    )
    is30 = out["state"].between(2, 4)
    out["ever30"] = is30.groupby(out["lid"]).cummax().to_numpy()
    out["age"] = out.groupby("lid").cumcount().to_numpy()
    return out


def build_transitions(tape: pd.DataFrame) -> pd.DataFrame:
    """One row per loan-month: from/to state, balances, principal, age and repeat flag.

    ``balance`` is the balance after that month's principal (for a charge-off or payoff it is
    the amount that moved into the absorbing state), so it is the weight of the transition.
    ``repeat`` is true when the loan had been 30+ days past due before the month began.
    """
    lid = tape["lid"].to_numpy()
    dest = np.flatnonzero(lid[1:] == lid[:-1]) + 1
    src = dest - 1
    live = tape["state"].to_numpy()[src] < CO
    dest, src = dest[live], src[live]
    trans = pd.DataFrame(
        {
            "lid": lid[dest],
            "m": tape["m"].to_numpy()[dest],
            "from_state": tape["state"].to_numpy()[src],
            "to_state": tape["state"].to_numpy()[dest],
            "from_balance": tape["balance"].to_numpy()[src],
            "balance": tape["balance"].to_numpy()[dest],
            "principal": tape["principal"].to_numpy()[dest],
            "age": tape["age"].to_numpy()[dest],
            "repeat": tape["ever30"].to_numpy()[src],
        }
    )
    return trans.sort_values(["m", "lid"], kind="stable").reset_index(drop=True)


@dataclass
class Book:
    """A prepared tape with its transitions and, optionally, the loan attributes."""

    tape: pd.DataFrame
    trans: pd.DataFrame
    loans: pd.DataFrame | None = None
    _month_bounds: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._month_bounds = self.trans["m"].to_numpy()

    @classmethod
    def from_raw(cls, raw: pd.DataFrame, loans: pd.DataFrame | None = None) -> Book:
        tape = prepare(raw)
        return cls(tape, build_transitions(tape), loans)

    @classmethod
    def load(cls, data_dir: Path, raw: pd.DataFrame | None = None) -> Book:
        """Load ``data_dir``; pass ``raw`` (the tape already read) to skip reading it again."""
        loans_path = Path(data_dir) / "loans.csv"
        loans = read_loans(loans_path) if loans_path.exists() else None
        tape = read_tape(Path(data_dir) / "tape.csv") if raw is None else raw
        return cls.from_raw(tape, loans)

    @property
    def last_month(self) -> int:
        return int(self.tape["m"].max())

    @property
    def first_month(self) -> int:
        return int(self.tape["m"].min())

    def window(self, first: int, last: int) -> pd.DataFrame:
        """Transitions into months ``first..last`` inclusive (never beyond ``last``)."""
        lo = np.searchsorted(self._month_bounds, first, side="left")
        hi = np.searchsorted(self._month_bounds, last, side="right")
        return self.trans.iloc[lo:hi]

    def rows_at(self, month: int) -> pd.DataFrame:
        """Tape rows at one month end."""
        return self.tape[self.tape["m"] == month]

    def until(self, month: int) -> Book:
        """The same book as seen at the end of ``month``: later tape rows are dropped."""
        tape = self.tape[self.tape["m"] <= month].reset_index(drop=True)
        return Book(tape, build_transitions(tape), self.loans)

    def active_balance_by_month(self) -> pd.Series:
        """Total balance of non-absorbing loans at each month end."""
        live = self.tape[self.tape["state"] < CO]
        return live.groupby("m")["balance"].sum()

    def loan_attributes(self) -> pd.DataFrame:
        """Loan attributes aligned to the integer loan key (``lid``)."""
        if self.loans is None:
            raise ValueError("loans.csv is required for this analysis")
        ids = self.tape.drop_duplicates("lid").set_index("lid")["loan_id"]
        attrs = self.loans.set_index("loan_id").reindex(ids.to_numpy())
        attrs.index = ids.index
        return attrs
