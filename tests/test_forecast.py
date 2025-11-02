import numpy as np
import pandas as pd
import pytest

from bucketroll.forecast import forecast, one_step_reconciliation, opening_book
from bucketroll.months import calendar_month, label, parse_range, to_index, to_month_end
from bucketroll.states import BASE_STATES


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("seasonal", [True, False])
def test_every_month_conserves_the_opening_book_to_the_cent(book, split, seasonal):
    as_of = to_index("2026-09-30")
    fc = forecast(book, as_of, 12, split_repeat=split, seasonal=seasonal)
    opening = opening_book(book, as_of, split).sum()
    chain = fc.chain
    totals = chain.balances.sum(axis=1)[1:] + np.cumsum(chain.principal)
    assert np.abs(totals - opening).max() < 0.01
    assert fc.max_gap() < 0.01
    # Cumulative charge-offs and payoffs only grow; the live book only shrinks.
    t = fc.table()
    assert (t["charge_offs"] >= 0).all() and (t["payoffs"] >= 0).all()
    assert (t["ending_balance"].diff().dropna() < 0).all()


def test_opening_book_matches_the_tape_at_the_as_of_month(book):
    as_of = book.last_month
    rows = book.rows_at(as_of)
    live = rows[rows["state"] < 5]
    assert opening_book(book, as_of).sum() == pytest.approx(live["balance"].sum())
    first_month_charge_off = forecast(book, as_of, 1).table()["charge_offs"].iloc[0]
    b4 = live.loc[live["state"] == 4, "balance"].sum()
    assert 0.5 * b4 < first_month_charge_off < b4  # B4 rolls to CO about 82% of the time


def test_forecast_from_full_tape_equals_forecast_from_truncated_tape(book):
    origin = to_index("2025-06-30")
    full = forecast(book, origin, 6)
    cut = forecast(book.until(origin), origin, 6)
    pd.testing.assert_frame_equal(full.table(), cut.table())
    np.testing.assert_array_equal(full.model.pooled, cut.model.pooled)


def test_future_rows_cannot_change_the_forecast(book):
    origin = to_index("2025-06-30")
    base = forecast(book, origin, 6).table()
    tampered = book.until(book.last_month)
    future = tampered.tape["m"] > origin
    tampered.tape.loc[future, "balance"] = 1e9
    tampered.trans.loc[tampered.trans["m"] > origin, "balance"] = 1e9
    pd.testing.assert_frame_equal(base, forecast(tampered, origin, 6).table())


def test_seasonal_forecast_moves_with_the_calendar(book):
    a = forecast(book, to_index("2026-09-30"), 12).table()["charge_offs"]
    b = forecast(book, to_index("2026-09-30"), 12, seasonal=False).table()["charge_offs"]
    assert not np.allclose(a, b)
    assert a.sum() == pytest.approx(b.sum(), rel=0.15)


def test_state_balances_have_one_column_per_state(book):
    fc = forecast(book, book.last_month, 3, split_repeat=True)
    frame = fc.state_balances()
    assert list(frame.columns) == ["month", *fc.states]
    assert len(frame) == 3


def test_month_helpers_round_trip():
    idx = to_index("2026-09-30")
    assert label(idx) == "2026-09" and calendar_month(idx) == 9
    assert to_month_end(idx) == pd.Timestamp("2026-09-30")
    assert parse_range("2024-07:2025-12") == (to_index("2024-07"), to_index("2025-12"))
    with pytest.raises(ValueError):
        parse_range("2025-12:2024-07")
    with pytest.raises(ValueError):
        parse_range("2025-12")


def test_forecast_refuses_an_as_of_outside_the_tape(book):

    for bad in (book.last_month + 1, book.first_month - 1):
        with pytest.raises(ValueError, match="outside the tape"):
            forecast(book, bad, 3)


def test_one_step_forecast_reconciles_with_the_tape_it_has_not_seen(book):
    """Conservation holds for any row-stochastic matrix; this checks the estimates themselves."""
    origin = to_index("2025-06")
    table = one_step_reconciliation(book, origin).set_index("state")
    assert list(table.index) == list(BASE_STATES)
    # The next month is out of sample: the model saw transitions up to the origin only.
    live = table.loc[["C", "B1", "B2", "B3", "B4"]]
    assert abs(live["forecast"].sum() / live["actual"].sum() - 1) < 0.02
    assert abs(table.loc["C", "forecast"] / table.loc["C", "actual"] - 1) < 0.02
    assert abs(table.loc["B1", "forecast"] / table.loc["B1", "actual"] - 1) < 0.15
    # A matrix that sent everything to charge-off would conserve dollars and fail this.
    assert table.loc["CO", "forecast"] > 0
    assert abs(table.loc["CO", "forecast"] / table.loc["CO", "actual"] - 1) < 0.35


def test_one_step_reconciliation_needs_a_later_month(book):
    with pytest.raises(ValueError, match="later month"):
        one_step_reconciliation(book, book.last_month)
