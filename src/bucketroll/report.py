"""Markdown report and forecast chart."""

from __future__ import annotations

from pathlib import Path

from matplotlib.figure import Figure

from .backtest import backtest, flat_monthly_rate
from .book import Book
from .forecast import forecast
from .markov import markov_check, split_comparison
from .months import label, to_month_end
from .render import markdown_table
from .states import CO
from .summaries import (
    backtest_table,
    forecast_table,
    markov_table,
    split_table,
    vintage_table,
)
from .vintages import vintage_drift


def plot_forecast(book: Book, as_of: int, months: int, path: Path) -> None:
    """History of monthly charge-offs, the seasonal and pooled run-offs, and the flat rate."""
    seasonal = forecast(book, as_of, months)
    pooled = forecast(book, as_of, months, seasonal=False)
    hist = book.window(as_of - 23, as_of)
    hist = hist[hist["to_state"] == CO].groupby("m")["balance"].sum()
    hist = hist.reindex(range(as_of - 23, as_of + 1)).fillna(0.0)
    live = pooled.chain.balances[:-1, :5].sum(axis=1)
    flat = flat_monthly_rate(book, as_of) * live

    # Figure without pyplot: no global backend is selected and savefig renders with Agg.
    fig = Figure(figsize=(9, 4.5), dpi=110)
    ax = fig.subplots()
    ax.plot(
        [to_month_end(m) for m in hist.index],
        hist.to_numpy() / 1e3,
        color="#444444",
        label="actual (whole book)",
    )
    future = [to_month_end(m) for m in seasonal.months]
    ax.plot(
        future,
        seasonal.table()["charge_offs"] / 1e3,
        color="#0b6e4f",
        label="seasonal roll rates (as-of book)",
    )
    ax.plot(
        future,
        pooled.table()["charge_offs"] / 1e3,
        color="#d98c1f",
        linestyle="--",
        label="pooled roll rates",
    )
    ax.plot(future, flat / 1e3, color="#b23a48", linestyle=":", label="flat loss rate")
    ax.set_ylabel("monthly charge-offs ($ thousands)")
    ax.set_title(f"Charge-off forecast from {label(as_of)} (run-off, no new originations)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)


def write_report(
    book: Book,
    out_dir: Path,
    as_of: int,
    months: int = 12,
    origins: tuple[int, int] = (0, 0),
    horizon: int = 6,
) -> Path:
    """Write ``report.md`` and ``forecast.png`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fc = forecast(book, as_of, months)
    bt = backtest(book, origins[0], origins[1], horizon)
    vint = vintage_drift(book, as_of)
    check = markov_check(book, as_of)
    split = split_comparison(book, origins[0], origins[1], horizon)
    plot_forecast(book, as_of, months, out_dir / "forecast.png")

    def md(table):
        return markdown_table(*table)

    q2025 = vint.table[vint.table["vintage"] == "2025Q1"]
    flagged = vint.table[vint.table["q_value"] < 0.05]["vintage"].tolist()
    lines = [
        f"# Charge-off forecast as of {label(as_of)}",
        "",
        "![forecast](forecast.png)",
        "",
        f"## Forecast: next {months} months (run-off of the as-of book)",
        "",
        md(forecast_table(fc)),
        "",
        f"Largest conservation gap: ${fc.max_gap():.6f} (limit $0.01). Dollars are balances.",
        "",
        f"## Backtest: origins {label(origins[0])} to {label(origins[1])}, "
        f"horizons 1-{horizon} months",
        "",
        md(backtest_table(bt, ["seasonal", "pooled", "flat"])),
        "",
        "WAPE is the sum of absolute monthly errors over the sum of actual charge-offs; bias is "
        "forecast minus actual over actual. Data is truncated at each origin.",
        "",
        "## Vintage drift: C to B1 by origination quarter",
        "",
        md(vintage_table(vint)),
        "",
        "Vintages with Benjamini-Hochberg q < 0.05: "
        + (", ".join(flagged) if flagged else "none")
        + ".",
        *([f"2025Q1 observed/expected is {q2025['ratio'].iloc[0]:.2f}."] if len(q2025) else []),
        "",
        "## Markov check: B1 to B2",
        "",
        md(markov_table(check)),
        "",
        f"Rate ratio repeat / first-time: {check.ratio:.2f} "
        f"(95% CI {check.ci_low:.2f} to {check.ci_high:.2f}), p = {check.p_value:.2g}.",
        "",
        "Seasonal backtest WAPE with B1 unsplit and split into first-time and repeat:",
        "",
        md(split_table(split)),
        "",
    ]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines))
    return path


__all__ = ["plot_forecast", "write_report"]
