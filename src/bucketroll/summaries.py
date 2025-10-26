"""Header/row views of each analysis, shared by the CLI (text) and the report (Markdown)."""

from __future__ import annotations

import numpy as np

from .backtest import BacktestResult
from .forecast import Forecast
from .markov import MarkovCheck
from .months import label
from .render import money, pct
from .rolls import RollModel
from .vintages import VintageResult

Table = tuple[list[str], list[list[str]]]


def forecast_table(fc: Forecast) -> Table:
    t = fc.table()
    headers = ["month", "charge-offs", "principal", "payoffs", "ending balance", "gap"]
    rows = [
        [
            label(int(r.month)),
            money(r.charge_offs),
            money(r.principal_collected),
            money(r.payoffs),
            money(r.ending_balance),
            f"{round(r.conservation_gap, 4) + 0.0:.4f}",
        ]
        for r in t.itertuples()
    ]
    rows.append(
        [
            "total",
            money(t["charge_offs"].sum()),
            money(t["principal_collected"].sum()),
            money(t["payoffs"].sum()),
            "",
            f"{np.abs(t['conservation_gap']).max():.4f}",
        ]
    )
    return headers, rows


def backtest_table(result: BacktestResult, methods: list[str] | None = None) -> Table:
    s = result.summary()
    methods = methods or sorted(s["method"].unique())
    headers = ["horizon"] + [f"{m} WAPE" for m in methods] + [f"{m} bias" for m in methods]
    rows = []
    for h, part in s.groupby("horizon"):
        by = part.set_index("method")
        rows.append(
            [f"{h} mo"]
            + [pct(by.loc[m, "wape"]) for m in methods]
            + [f"{by.loc[m, 'bias'] * 100:+.1f}%" for m in methods]
        )
    return headers, rows


def vintage_table(result: VintageResult) -> Table:
    headers = ["vintage", "exposure", "observed", "expected", "O/E", "p", "q (BH)"]
    rows = [
        [
            r.vintage,
            f"{r.exposures:,}",
            f"{r.observed:,}",
            f"{r.expected:,.1f}",
            f"{r.ratio:.2f}",
            f"{r.p_value:.2g}",
            f"{r.q_value:.2g}",
        ]
        for r in result.table.itertuples()
    ]
    return headers, rows


def markov_table(check: MarkovCheck) -> Table:
    headers = ["group", "B1 loan-months", "rolled to B2", "roll rate"]
    rows = [
        ["first-time", f"{check.first_n:,}", f"{check.first_rolls:,}", pct(check.first_rate)],
        ["repeat", f"{check.repeat_n:,}", f"{check.repeat_rolls:,}", pct(check.repeat_rate)],
    ]
    return headers, rows


def matrix_table(model: RollModel, matrix: np.ndarray | None = None) -> Table:
    matrix = model.pooled if matrix is None else matrix
    headers = ["from \\ to"] + list(model.states)
    rows = [
        [name] + [f"{v:.4f}" if v else "." for v in matrix[i]]
        for i, name in enumerate(model.states)
    ]
    return headers, rows


def split_table(result: BacktestResult) -> Table:
    s = result.summary().pivot(index="horizon", columns="method", values="wape")
    headers = ["horizon", "WAPE B1 unsplit", "WAPE B1 split"]
    rows = [[f"{h} mo", pct(r["seasonal"]), pct(r["seasonal_split"])] for h, r in s.iterrows()]
    return headers, rows
