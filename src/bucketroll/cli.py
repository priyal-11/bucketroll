"""Command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from .backtest import backtest, check_origins
from .book import Book, read_tape
from .forecast import forecast as run_forecast
from .generate import DEFAULT_LOANS, write
from .markov import markov_check, split_comparison
from .months import label, parse_range, to_index
from .render import text_table
from .report import write_report
from .rolls import DEFAULT_WINDOW, estimate
from .summaries import (
    backtest_table,
    forecast_table,
    markov_table,
    matrix_table,
    split_table,
    vintage_table,
)
from .validate import validate as validate_tape
from .vintages import vintage_drift

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help="Roll-rate forecasting of charge-offs for an instalment loan book.",
)

DataOpt = Annotated[Path, typer.Option("--data", help="Directory with loans.csv and tape.csv.")]
AsOfOpt = Annotated[
    str | None, typer.Option("--as-of", help="Month-end date; default is the last tape month.")
]
OriginsOpt = Annotated[str, typer.Option("--origins", help="Forecast origins START:END (YYYY-MM).")]


def _table(table: tuple[list[str], list[list[str]]]) -> None:
    typer.echo(text_table(*table))


def _load(data: Path) -> Book:
    """Load a book after checking the tape; exit with the issues if it is invalid."""
    raw = read_tape(data / "tape.csv")
    issues = validate_tape(raw)
    if issues:
        for issue in issues[:10]:
            typer.echo(str(issue), err=True)
        typer.echo(f"tape is invalid ({len(issues)} issues); run `bucketroll validate`", err=True)
        raise typer.Exit(1)
    return Book.load(data, raw)


def _as_of(book: Book, as_of: str | None) -> int:
    """Month index of ``--as-of``, which must fall inside the tape."""
    if as_of is None:
        return book.last_month
    try:
        when = to_index(as_of)
    except ValueError as err:
        raise typer.BadParameter(f"cannot read {as_of!r} as a date", param_hint="--as-of") from err
    if not book.first_month <= when <= book.last_month:
        raise typer.BadParameter(
            f"{label(when)} is outside the tape, {label(book.first_month)} "
            f"to {label(book.last_month)}",
            param_hint="--as-of",
        )
    return when


def _origins(book: Book, text: str) -> tuple[int, int]:
    """Month indexes of ``--origins A:B``, inside the tape and scorable, else a usage error."""
    try:
        lo, hi = parse_range(text)
    except ValueError as err:
        raise typer.BadParameter(str(err), param_hint="--origins") from err
    for when in (lo, hi):
        if not book.first_month <= when <= book.last_month:
            raise typer.BadParameter(
                f"{label(when)} is outside the tape, {label(book.first_month)} "
                f"to {label(book.last_month)}",
                param_hint="--origins",
            )
    try:
        check_origins(book, lo, hi)
    except ValueError as err:
        raise typer.BadParameter(str(err), param_hint="--origins") from err
    return lo, hi


@app.command()
def generate(
    seed: Annotated[int, typer.Option(help="Random seed.")] = 31,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data"),
    loans: Annotated[int, typer.Option(help="Number of originations.")] = DEFAULT_LOANS,
) -> None:
    """Write loans.csv, tape.csv and truth.json."""
    truth = write(out, loans, seed)
    typer.echo(f"wrote {truth['loans']:,} loans and {truth['tape_rows']:,} tape rows to {out}")


@app.command()
def validate(data: DataOpt = Path("data")) -> None:
    """Check the tape against the delinquency logic."""
    issues = validate_tape(read_tape(data / "tape.csv"))
    if not issues:
        typer.echo("tape is valid")
        return
    for issue in issues[:50]:
        typer.echo(str(issue))
    if len(issues) > 50:
        typer.echo(f"... and {len(issues) - 50} more")
    typer.echo(f"{len(issues)} issues")
    raise typer.Exit(1)


@app.command()
def rolls(
    data: DataOpt = Path("data"),
    as_of: AsOfOpt = None,
    window: Annotated[int, typer.Option(help="Months of history.")] = DEFAULT_WINDOW,
    weighting: Annotated[str, typer.Option(help="balance or count.")] = "balance",
    split_repeat: Annotated[bool, typer.Option("--split-repeat")] = False,
    month: Annotated[int | None, typer.Option(help="Show this calendar month, 1-12.")] = None,
) -> None:
    """Print the estimated transition matrix (pooled, or one calendar month)."""
    if month is not None and not 1 <= month <= 12:
        raise typer.BadParameter("must be between 1 and 12", param_hint="--month")
    book = _load(data)
    when = _as_of(book, as_of)
    model = estimate(book, when, window=window, weighting=weighting, split_repeat=split_repeat)
    kind = "pooled" if month is None else f"calendar month {month}"
    typer.echo(f"{weighting}-weighted {kind} transitions, {window} months to {label(when)}")
    matrix = model.pooled if month is None else model.seasonal[month - 1]
    _table(matrix_table(model, matrix))
    typer.echo("")
    typer.echo("principal collected per month, share of opening balance:")
    typer.echo(
        "  "
        + "  ".join(
            f"{n} {r:.4f}" for n, r in zip(model.states, model.principal_rate, strict=True) if r
        )
    )


@app.command()
def forecast(
    data: DataOpt = Path("data"),
    as_of: AsOfOpt = None,
    months: Annotated[int, typer.Option(help="Forecast horizon.")] = 12,
    split_repeat: Annotated[bool, typer.Option("--split-repeat")] = False,
) -> None:
    """Run off the as-of book with seasonal roll rates; dollars are balances."""
    book = _load(data)
    when = _as_of(book, as_of)
    fc = run_forecast(book, when, months, split_repeat=split_repeat)
    typer.echo(f"run-off of the {label(when)} book, no new originations")
    _table(forecast_table(fc))


@app.command("backtest")
def backtest_cmd(
    data: DataOpt = Path("data"),
    origins: OriginsOpt = "2024-07:2025-12",
    horizon: Annotated[int, typer.Option(help="Months ahead.")] = 6,
) -> None:
    """Rolling-origin backtest: seasonal and pooled roll rates against the flat loss rate."""
    book = _load(data)
    lo, hi = _origins(book, origins)
    result = backtest(book, lo, hi, horizon)
    typer.echo(f"origins {label(lo)} to {label(hi)}, data truncated at each origin")
    _table(backtest_table(result, ["seasonal", "pooled", "flat"]))


@app.command()
def vintages(data: DataOpt = Path("data"), as_of: AsOfOpt = None) -> None:
    """Origination-quarter drift in current-to-B1 transitions."""
    book = _load(data)
    result = vintage_drift(book, _as_of(book, as_of))
    _table(vintage_table(result))
    flagged = result.table[result.table["q_value"] < 0.05]["vintage"].tolist()
    typer.echo("")
    typer.echo("q < 0.05: " + (", ".join(flagged) if flagged else "none"))


@app.command()
def markov(
    data: DataOpt = Path("data"),
    as_of: AsOfOpt = None,
    origins: OriginsOpt = "2024-07:2025-12",
    horizon: Annotated[int, typer.Option(help="Months ahead.")] = 6,
) -> None:
    """Does a borrower's delinquency history change the B1-to-B2 roll rate?"""
    book = _load(data)
    when = _as_of(book, as_of)
    if when < book.last_month:
        book = book.until(when)  # the backtest below must not score months after --as-of
    lo, hi = _origins(book, origins)
    check = markov_check(book, when)
    _table(markov_table(check))
    typer.echo("")
    typer.echo(
        f"rate ratio repeat / first-time {check.ratio:.2f} "
        f"(95% CI {check.ci_low:.2f} to {check.ci_high:.2f}), p = {check.p_value:.2g}"
    )
    typer.echo("")
    typer.echo(f"seasonal backtest WAPE, origins {label(lo)} to {label(hi)}, B1 unsplit vs split:")
    _table(split_table(split_comparison(book, lo, hi, horizon)))


@app.command()
def report(
    data: DataOpt = Path("data"),
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("out"),
    as_of: AsOfOpt = None,
    months: Annotated[int, typer.Option(help="Forecast horizon.")] = 12,
    origins: OriginsOpt = "2024-07:2025-12",
    horizon: Annotated[int, typer.Option(help="Backtest months ahead.")] = 6,
) -> None:
    """Write report.md and forecast.png."""
    book = _load(data)
    when = _as_of(book, as_of)
    if when < book.last_month:
        book = book.until(when)  # the backtest must not score months after --as-of
    path = write_report(book, out, when, months, _origins(book, origins), horizon)
    typer.echo(f"wrote {path} and {out / 'forecast.png'}")


if __name__ == "__main__":
    app()
