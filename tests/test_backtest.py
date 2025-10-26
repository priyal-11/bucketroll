import math

import numpy as np
import pandas as pd
import pytest
from helpers import book_of

from bucketroll.backtest import BacktestResult, actual_charge_offs, backtest, flat_monthly_rate
from bucketroll.months import to_index

FIRST, LAST = to_index("2024-07"), to_index("2025-12")


@pytest.fixture(scope="module")
def result(book):
    return backtest(book, FIRST, LAST, 6, methods=("seasonal", "pooled", "flat", "seasonal_split"))


def test_seasonal_has_the_lowest_wape_at_six_months_and_beats_flat_by_20_percent(result):
    seasonal, pooled, flat = (result.wape(m, 6) for m in ("seasonal", "pooled", "flat"))
    assert seasonal < pooled and seasonal < flat
    assert seasonal <= 0.8 * flat


def test_flat_rate_is_biased_low_on_a_growing_run_off_book(result):
    s = result.summary()
    flat = s[(s["method"] == "flat") & (s["horizon"] == 6)]["bias"].iloc[0]
    seasonal = s[(s["method"] == "seasonal") & (s["horizon"] == 6)]["bias"].iloc[0]
    assert flat < -0.15 and abs(seasonal) < 0.10


def test_every_origin_and_horizon_is_scored_for_every_method(result):
    d = result.detail
    assert d["origin"].nunique() == LAST - FIRST + 1
    assert set(d["horizon"]) == set(range(1, 7))
    assert len(d) == (LAST - FIRST + 1) * 6 * 4


def test_wape_and_bias_follow_their_definitions():
    detail = pd.DataFrame(
        {
            "origin": [1, 2],
            "horizon": [1, 1],
            "method": ["m", "m"],
            "forecast": [90.0, 130.0],
            "actual": [100.0, 100.0],
        }
    )
    row = BacktestResult(detail).summary().iloc[0]
    assert row["wape"] == pytest.approx((10 + 30) / 200)
    assert row["bias"] == pytest.approx(20 / 200)


def _flat_book():
    rows = [("A", f"2025-{m:02d}", "C", 1000, 0) for m in range(1, 13)]
    rows += [("B", "2025-11", "B4", 600, 0), ("B", "2025-12", "CO", 600, 0)]
    return book_of(rows)


def test_flat_rate_is_t12m_charge_offs_over_average_balance_per_month():
    book = _flat_book()
    # Active balance: 1000 for Jan-Oct, 1600 in Nov, 1000 in Dec -> average 1050.
    assert flat_monthly_rate(book, to_index("2025-12")) == pytest.approx(600 / 1050 / 12)


def test_actual_charge_offs_only_count_loans_open_at_the_origin():
    book = _flat_book()
    got = actual_charge_offs(book, to_index("2025-11"), 3)
    assert got[0] == 600.0 and np.isnan(got[1]) and np.isnan(got[2])


def test_backtest_does_not_use_data_after_the_origin(book):
    origin = to_index("2025-03")
    one = backtest(book, origin, origin, 3, methods=("seasonal", "pooled", "flat"))
    cut = backtest(
        book.until(origin + 3), origin, origin, 3, methods=("seasonal", "pooled", "flat")
    )
    pd.testing.assert_frame_equal(one.detail, cut.detail)
    assert not math.isnan(one.detail["actual"].sum())


def test_backtest_rejects_origins_without_history_or_actuals(book):
    with pytest.raises(ValueError, match="nothing to score"):
        backtest(book, book.last_month, book.last_month, 6)
    with pytest.raises(ValueError, match="months of history"):
        backtest(book, book.first_month, book.first_month + 2, 6)
    ok = backtest(book, to_index("2025-12"), book.last_month, 3)  # last origin has no actuals
    assert not ok.detail.empty and ok.detail["origin"].max() < book.last_month
    assert ok.summary()["wape"].notna().all()
