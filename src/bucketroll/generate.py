"""Seeded generator of a synthetic instalment loan book and its monthly delinquency tape.

Documented properties (also written to ``truth.json``):

* about 550 originations a month from 2022-01 to 2026-09, terms 36/48/60 months,
  four score bands (A-D);
* monthly current-to-B1 probability 2.2% on average (1.2% to 4.0% by score band),
  multiplied by 1.25 in December and January and by 0.80 in March and April;
* cure rates out of B1-B4 are multiplied by 1.30 in March and April (tax refunds) and
  depend on the calendar month only;
* B1 first-time: 45% cure, 25% stay, 30% roll; later buckets roll harder;
* prepayment 1.4% a month, charge-off on reaching 120 days past due;
* injected: loans booked 2025-01-06 to 2025-03-31 carry a 1.7x current-to-B1 rate (a
  scorecard cut-off error); borrowers previously 30+ days past due roll B1 to B2 at 1.8x
  the first-time rate, the extra probability taken from "stay" so their cure rate is unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .months import to_month_end
from .states import BASE_STATES

FIRST_MONTH = 2022 * 12  # 2022-01
N_MONTHS = 57  # 2022-01 .. 2026-09
DEFAULT_LOANS = 550 * N_MONTHS

BAND_NAMES = ("A", "B", "C", "D")
BAND_MIX = (0.28, 0.34, 0.26, 0.12)
BAND_DELINQUENCY = (0.012, 0.019, 0.028, 0.040)
BAND_APR = ((0.065, 0.095), (0.095, 0.135), (0.135, 0.185), (0.185, 0.255))
TERMS = (36, 48, 60)
TERM_MIX = (0.40, 0.35, 0.25)

DELINQUENCY_SEASON = {12: 1.25, 1: 1.25, 3: 0.80, 4: 0.80}
CURE_SEASON = {3: 1.30, 4: 1.30}
# (cure, stay, roll) out of B1, B2, B3, B4 before seasonality.
BUCKET_FLOWS = ((0.45, 0.25, 0.30), (0.25, 0.20, 0.55), (0.15, 0.15, 0.70), (0.08, 0.10, 0.82))
PREPAY = 0.014
CUTOFF_FIRST, CUTOFF_LAST, CUTOFF_MULT = "2025-01-06", "2025-03-31", 1.7
REPEAT_ROLL_MULT = 1.8


def _truth(seed: int, n_loans: int) -> dict:
    return {
        "seed": seed,
        "loans": n_loans,
        "months": ["2022-01", "2026-09"],
        "delinquency_by_band": dict(zip(BAND_NAMES, BAND_DELINQUENCY, strict=True)),
        "band_mix": dict(zip(BAND_NAMES, BAND_MIX, strict=True)),
        "delinquency_season": {str(k): v for k, v in DELINQUENCY_SEASON.items()},
        "cure_season": {str(k): v for k, v in CURE_SEASON.items()},
        "bucket_flows_cure_stay_roll": {f"B{i + 1}": list(f) for i, f in enumerate(BUCKET_FLOWS)},
        "prepay": PREPAY,
        "cutoff_error": {"first": CUTOFF_FIRST, "last": CUTOFF_LAST, "multiplier": CUTOFF_MULT},
        "repeat_b1_roll_multiplier": REPEAT_ROLL_MULT,
        "march_to_october_b1_cure_ratio": CURE_SEASON[3],
    }


def _originations(n_loans: int, rng: np.random.Generator) -> pd.DataFrame:
    base, extra = divmod(n_loans, N_MONTHS)
    per_month = np.full(N_MONTHS, base)
    per_month[:extra] += 1
    month_idx = np.repeat(np.arange(N_MONTHS), per_month)
    first_days = [to_month_end(FIRST_MONTH + t).day for t in range(N_MONTHS)]
    day = np.array([rng.integers(1, first_days[t] + 1) for t in month_idx])
    order = np.lexsort((day, month_idx))
    month_idx, day = month_idx[order], day[order]
    n = len(month_idx)
    band = rng.choice(4, size=n, p=BAND_MIX)
    term = rng.choice(TERMS, size=n, p=TERM_MIX)
    amount = np.clip(rng.lognormal(np.log(16000), 0.45, size=n), 3000, 60000)
    amount = np.round(amount / 50) * 50
    lo = np.array([BAND_APR[b][0] for b in range(4)])[band]
    hi = np.array([BAND_APR[b][1] for b in range(4)])[band]
    apr = np.round(rng.uniform(lo, hi), 4)
    dates = [
        pd.Timestamp(year=(FIRST_MONTH + t) // 12, month=(FIRST_MONTH + t) % 12 + 1, day=int(d))
        for t, d in zip(month_idx, day, strict=True)
    ]
    loans = pd.DataFrame(
        {
            "loan_id": [f"L{i + 1:06d}" for i in range(n)],
            "origination_date": dates,
            "amount": amount,
            "term": term,
            "apr": apr,
            "score_band": np.array(BAND_NAMES)[band],
        }
    )
    loans["_month"] = month_idx
    return loans


def _schedule(amount: np.ndarray, apr: np.ndarray, term: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Contractual principal due at the given age (1-based payment number)."""
    i = apr / 12.0
    pmt = amount * i / (1.0 - (1.0 + i) ** (-term))
    k = np.minimum(age, term)
    return pmt * (1.0 + i) ** (-(term - k + 1))


def simulate(
    n_loans: int = DEFAULT_LOANS, seed: int = 31
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return ``(loans, tape, truth)`` for a seeded book of ``n_loans`` originations."""
    rng = np.random.default_rng(seed)
    loans = _originations(n_loans, rng)
    n = len(loans)
    orig = loans["_month"].to_numpy()
    amount = loans["amount"].to_numpy()
    apr = loans["apr"].to_numpy()
    term = loans["term"].to_numpy()
    band = loans["score_band"].map({b: i for i, b in enumerate(BAND_NAMES)}).to_numpy()
    cutoff = (
        (loans["origination_date"] >= pd.Timestamp(CUTOFF_FIRST))
        & (loans["origination_date"] <= pd.Timestamp(CUTOFF_LAST))
    ).to_numpy()
    p_delinq = np.array(BAND_DELINQUENCY)[band]
    p_delinq = p_delinq * np.where(cutoff, CUTOFF_MULT, 1.0)

    state = np.full(n, -1, dtype=np.int8)
    balance = np.zeros(n)
    ever30 = np.zeros(n, dtype=bool)
    flows = np.array(BUCKET_FLOWS)
    frames: list[pd.DataFrame] = []

    def emit(ids, t, st, bal, sched, paid):
        frames.append(
            pd.DataFrame(
                {
                    "lid": ids,
                    "m": np.full(len(ids), t),
                    "state": st,
                    "balance": bal,
                    "sched": sched,
                    "paid": paid,
                }
            )
        )

    for t in range(N_MONTHS):
        cal = (FIRST_MONTH + t) % 12 + 1
        ids = np.flatnonzero((orig < t) & (state >= 0) & (state <= 4))
        if len(ids):
            age = t - orig[ids]
            s = state[ids].astype(int)
            bal = balance[ids]
            due = _schedule(amount[ids], apr[ids], term[ids], age)
            matured = age >= term[ids]
            sched = np.round(np.where(matured, bal, np.minimum(due, bal)), 2)
            u = rng.random(len(ids))
            nxt = np.empty(len(ids), dtype=int)
            paid = np.zeros(len(ids))

            cur = s == 0
            pd_now = p_delinq[ids] * DELINQUENCY_SEASON.get(cal, 1.0)
            go_b1 = u < pd_now
            go_po = ~go_b1 & (matured | (u < pd_now + PREPAY))
            nxt[cur] = np.where(go_b1, 1, np.where(go_po, 6, 0))[cur]
            paid[cur] = sched[cur]

            dq = ~cur
            k = np.clip(s - 1, 0, 3)
            cure = flows[k, 0] * CURE_SEASON.get(cal, 1.0)
            rest = 1.0 - cure
            roll = rest * flows[k, 2] / (flows[k, 1] + flows[k, 2])
            repeat_b1 = (s == 1) & ever30[ids]
            roll = np.where(repeat_b1, np.minimum(rest, REPEAT_ROLL_MULT * roll), roll)
            stay = rest - roll
            step = np.where(u < cure, 0, np.where(u < cure + stay, s, s + 1))
            nxt[dq] = step[dq]
            cured = dq & (nxt == 0)
            catch_up = np.minimum(2.0 * due, 0.9 * bal)
            paid[cured] = np.round(catch_up[cured], 2)

            new_bal = np.round(bal - paid, 2)
            state[ids] = nxt
            balance[ids] = np.where(nxt >= 5, 0.0, new_bal)
            ever30[ids] |= (nxt >= 2) & (nxt <= 4)
            emit(ids, t, nxt.astype(np.int8), new_bal, sched, paid)
            # Absorbing loans keep state 5/6 and are excluded from later months.
        born = np.flatnonzero(orig == t)
        if len(born):
            state[born] = 0
            balance[born] = amount[born]
            emit(
                born,
                t,
                np.zeros(len(born), dtype=np.int8),
                amount[born],
                np.zeros(len(born)),
                np.zeros(len(born)),
            )

    tape = pd.concat(frames, ignore_index=True)
    tape = tape.sort_values(["lid", "m"], kind="stable").reset_index(drop=True)
    out = pd.DataFrame(
        {
            "loan_id": loans["loan_id"].to_numpy()[tape["lid"].to_numpy()],
            "month_end": [to_month_end(FIRST_MONTH + int(m)) for m in tape["m"].to_numpy()],
            "state": np.array(BASE_STATES)[tape["state"].to_numpy()],
            "balance": tape["balance"].to_numpy(),
            "scheduled_principal": tape["sched"].to_numpy(),
            "principal_paid": tape["paid"].to_numpy(),
        }
    )
    return loans.drop(columns="_month"), out, _truth(seed, n)


def write(out_dir: Path, n_loans: int = DEFAULT_LOANS, seed: int = 31) -> dict:
    """Generate a book and write ``loans.csv``, ``tape.csv`` and ``truth.json``."""
    loans, tape, truth = simulate(n_loans, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    loans_out = loans.assign(
        origination_date=loans["origination_date"].dt.strftime("%Y-%m-%d"),
        amount=loans["amount"].map("{:.2f}".format),
        apr=loans["apr"].map("{:.4f}".format),
    )
    loans_out.to_csv(out_dir / "loans.csv", index=False)
    tape_out = tape.assign(month_end=tape["month_end"].dt.strftime("%Y-%m-%d"))
    tape_out.to_csv(out_dir / "tape.csv", index=False, float_format="%.2f")
    truth = {**truth, "tape_rows": int(len(tape))}
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=2, sort_keys=True) + "\n")
    return truth
