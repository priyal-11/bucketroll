import math

import numpy as np
import pytest
from helpers import book_of

from bucketroll.forecast import forecast
from bucketroll.markov import markov_check, split_comparison
from bucketroll.months import to_index
from bucketroll.rolls import estimate
from bucketroll.vintages import benjamini_hochberg, poisson_p_value, vintage_drift


def test_benjamini_hochberg_hand_values():
    q = benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.005]))
    assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_poisson_p_value_is_exact_and_two_sided():
    assert poisson_p_value(0, 3.0) == pytest.approx(2 * math.exp(-3))
    assert poisson_p_value(5, 5.0) == 1.0
    assert poisson_p_value(15, 5.0) < 0.001


@pytest.fixture(scope="module")
def vintages(book):
    return vintage_drift(book)


def test_2025q1_vintage_is_flagged_with_a_ratio_in_range(vintages):
    row = vintages.table.set_index("vintage").loc["2025Q1"]
    assert 1.4 <= row["ratio"] <= 2.0
    assert row["q_value"] < 0.01


def test_no_other_vintage_is_flagged(vintages):
    others = vintages.table[vintages.table["vintage"] != "2025Q1"]
    assert (others["q_value"] >= 0.05).all()
    assert len(vintages.table) == 19


def test_expected_transitions_sum_to_observed_over_the_whole_book(vintages):
    t = vintages.table
    assert t["expected"].sum() == pytest.approx(t["observed"].sum(), rel=1e-6)


def test_glm_has_calendar_month_age_band_and_score_band_terms(vintages):
    terms = " ".join(vintages.coefficients["term"])
    assert "C(month)" in terms and "C(age_band)" in terms and "C(band)" in terms


def test_repeat_delinquents_roll_about_1_8_times_as_often(book):
    check = markov_check(book)
    assert 1.5 <= check.ratio <= 2.1
    assert check.p_value < 0.001
    assert check.ci_low < check.ratio < check.ci_high


def test_markov_check_hand_counts():
    rows = []
    for i in range(100):  # 100 first-time delinquents, 30 roll
        s = "B2" if i < 30 else "C"
        rows += [
            (f"F{i}", "2025-01", "C", 100, 0),
            (f"F{i}", "2025-02", "B1", 100, 0),
            (f"F{i}", "2025-03", s, 100 if s == "B2" else 80, 0 if s == "B2" else 20),
        ]
    for i in range(40):  # 40 later repeat delinquents: first spell always rolls
        rows += [
            (f"R{i}", "2025-01", "C", 100, 0),
            (f"R{i}", "2025-02", "B1", 100, 0),
            (f"R{i}", "2025-03", "B2", 100, 0),
            (f"R{i}", "2025-04", "C", 80, 20),
            (f"R{i}", "2025-05", "B1", 80, 0),
            (
                f"R{i}",
                "2025-06",
                "B2" if i < 30 else "C",
                80 if i < 30 else 60,
                0 if i < 30 else 20,
            ),
        ]
    check = markov_check(book_of(rows))
    assert (check.first_n, check.first_rolls) == (140, 70)
    assert (check.repeat_n, check.repeat_rolls) == (40, 30)
    assert check.ratio == pytest.approx(1.5)
    se = math.sqrt(1 / 30 - 1 / 40 + 1 / 70 - 1 / 140)
    assert check.ci_low == pytest.approx(math.exp(math.log(1.5) - 1.959964 * se), rel=1e-5)


def test_markov_check_needs_both_groups():
    with pytest.raises(ValueError, match="not enough"):
        markov_check(book_of([("A", "2025-01", "C", 1, 0), ("A", "2025-02", "B1", 1, 0)]))


def test_split_repeat_keeps_rows_stochastic_and_the_forecast_conservative(book):
    as_of = book.last_month
    model = estimate(book, as_of, split_repeat=True)
    assert np.abs(model.seasonal.sum(axis=2) - 1).max() < 1e-12
    b1, b1r, b2 = (model.states.index(n) for n in ("B1", "B1R", "B2"))
    assert model.pooled[b1r, b2] > 1.4 * model.pooled[b1, b2]
    assert forecast(book, as_of, 12, split_repeat=True).max_gap() < 0.01


def test_split_comparison_reports_both_variants(book):
    result = split_comparison(book, to_index("2025-01"), to_index("2025-03"), 3)
    assert set(result.summary()["method"]) == {"seasonal", "seasonal_split"}
