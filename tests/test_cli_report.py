import re
import shutil

from typer.testing import CliRunner

from bucketroll.book import read_tape
from bucketroll.cli import app

runner = CliRunner()


def run(*args):
    result = runner.invoke(app, [str(a) for a in args])
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    return result.exit_code, re.sub(r"[ \t]+", " ", text)


def test_generate_writes_the_three_files(tmp_path):
    code, out = run("generate", "--seed", 3, "--out", tmp_path, "--loans", 300)
    assert code == 0 and "wrote 300 loans" in out
    assert {p.name for p in tmp_path.iterdir()} == {"loans.csv", "tape.csv", "truth.json"}


def test_validate_accepts_a_generated_tape(data_dir):
    assert run("validate", "--data", data_dir) == (0, "tape is valid\n")


def test_validate_rejects_a_bad_tape_naming_loan_and_month(data_dir, tmp_path):
    shutil.copy(data_dir / "loans.csv", tmp_path / "loans.csv")
    tape = read_tape(data_dir / "tape.csv")
    first = tape[tape["loan_id"] == "L000001"].copy()
    first.loc[first.index[1], "state"] = "B3"  # C to B3 in the loan's second month
    tape.loc[first.index, "state"] = first["state"]
    tape.assign(month_end=tape["month_end"].dt.strftime("%Y-%m-%d")).to_csv(
        tmp_path / "tape.csv", index=False
    )
    code, out = run("validate", "--data", tmp_path)
    assert code == 1
    assert "loan L000001 2022-02: moved C to B3" in out
    code, out = run("forecast", "--data", tmp_path)
    assert code == 1 and "run `bucketroll validate`" in out


def test_forecast_prints_the_conservation_check(data_dir):
    code, out = run("forecast", "--data", data_dir, "--as-of", "2026-09-30", "--months", 3)
    assert code == 0
    assert "run-off of the 2026-09 book" in out
    assert re.search(r"2026-10 [\d,]+ [\d,]+ [\d,]+ [\d,]+ 0\.0000", out)
    assert out.strip().splitlines()[-1].startswith("total")


def test_rolls_prints_a_row_stochastic_pooled_matrix(data_dir):
    code, out = run("rolls", "--data", data_dir, "--split-repeat")
    assert code == 0 and "B1R" in out and "pooled transitions" in out
    code, out = run("rolls", "--data", data_dir, "--month", 3, "--weighting", "count")
    assert code == 0 and "calendar month 3" in out


def test_backtest_table_has_the_three_methods(data_dir):
    code, out = run("backtest", "--data", data_dir, "--origins", "2025-01:2025-03", "--horizon", 3)
    assert code == 0
    assert "seasonal WAPE pooled WAPE flat WAPE" in out
    assert len([ln for ln in out.splitlines() if ln.endswith("%") and " mo " in ln]) == 3


def test_vintages_and_markov_commands(data_dir):
    code, out = run("vintages", "--data", data_dir)
    assert code == 0 and "2025Q1" in out and "q < 0.05: 2025Q1" in out
    code, out = run("markov", "--data", data_dir, "--origins", "2025-01:2025-02", "--horizon", 2)
    assert code == 0 and "rate ratio repeat / first-time" in out and "B1 split" in out


def test_report_writes_markdown_and_chart(data_dir, tmp_path):
    code, out = run("report", "--data", data_dir, "--out", tmp_path, "--origins", "2025-01:2025-03")
    assert code == 0
    text = (tmp_path / "report.md").read_text()
    for heading in ("## Forecast", "## Backtest", "## Vintage drift", "## Markov check"):
        assert heading in text
    assert "| 2025Q1 |" in text
    png = (tmp_path / "forecast.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 10_000


def test_as_of_outside_the_tape_is_a_usage_error(data_dir):
    for command in ("forecast", "rolls", "vintages", "markov", "report"):
        code, out = run(command, "--data", data_dir, "--as-of", "2027-06-30")
        assert code == 2 and "outside the tape" in out, command
    code, out = run("forecast", "--data", data_dir, "--as-of", "1999-01-31")
    assert code == 2 and "outside the tape" in out
    code, out = run("forecast", "--data", data_dir, "--as-of", "not-a-date")
    assert code == 2 and "cannot read" in out and "Traceback" not in out


def test_rolls_month_must_be_a_calendar_month(data_dir):
    for month in (0, 13, -1):
        code, out = run("rolls", "--data", data_dir, "--month", month)
        assert code == 2 and "between 1 and 12" in out


def test_bad_origins_are_usage_errors_not_tracebacks(data_dir):
    for command in ("backtest", "markov", "report"):
        for bad in ("2025-12:2024-07", "2024-07", "abc:def"):
            code, out = run(command, "--data", data_dir, "--origins", bad)
            assert code == 2 and "--origins" in out and "Traceback" not in out, (command, bad)


def test_origins_outside_the_tape_are_usage_errors(data_dir):
    for command in ("backtest", "markov", "report"):
        for bad in ("2030-01:2030-06", "2019-01:2024-06", "2024-06:2030-01"):
            code, out = run(command, "--data", data_dir, "--origins", bad)
            assert code == 2 and "outside the tape" in out and "Traceback" not in out, (
                command,
                bad,
            )


def test_origins_with_nothing_to_score_are_usage_errors(data_dir):
    # 2026-09 is the last tape month (no actuals); 2022-01 and 2022-12 lack a year of history.
    for command in ("backtest", "markov", "report"):
        for bad, why in (
            ("2026-09:2026-09", "nothing to score"),
            ("2022-01:2022-03", "months of history"),
            ("2022-12:2022-12", "months of history"),
        ):
            code, out = run(command, "--data", data_dir, "--origins", bad)
            assert code == 2 and why in out and "Traceback" not in out, (command, bad)


def test_markov_as_of_limits_the_backtest_to_months_up_to_it(data_dir):
    code, out = run(
        "markov", "--data", data_dir, "--as-of", "2025-06", "--origins", "2025-01:2025-03"
    )
    assert code == 0 and "origins 2025-01 to 2025-03" in out
    code, out = run(
        "markov", "--data", data_dir, "--as-of", "2025-06", "--origins", "2025-01:2025-09"
    )
    assert code == 2 and "is outside the tape" in out
