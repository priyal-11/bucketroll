import json

import pandas as pd

from bucketroll.book import read_loans, read_tape
from bucketroll.generate import simulate, write
from bucketroll.rolls import estimate
from bucketroll.validate import validate


def test_same_seed_same_book_and_different_seed_differs():
    a = simulate(400, 5)
    b = simulate(400, 5)
    c = simulate(400, 6)
    pd.testing.assert_frame_equal(a[1], b[1])
    assert not a[1].equals(c[1])


def test_files_and_truth_are_written(data_dir):
    loans = read_loans(data_dir / "loans.csv")
    truth = json.loads((data_dir / "truth.json").read_text())
    assert len(loans) == truth["loans"] == 20000
    assert set(loans["term"]) == {36, 48, 60}
    assert set(loans["score_band"]) == {"A", "B", "C", "D"}
    assert loans["origination_date"].min() >= pd.Timestamp("2022-01-01")
    assert loans["origination_date"].max() <= pd.Timestamp("2026-09-30")
    assert truth["cutoff_error"]["multiplier"] == 1.7
    assert 0 < truth["tape_rows"]


def test_generated_tape_passes_validation(data_dir):
    assert validate(read_tape(data_dir / "tape.csv")) == []


def test_default_size_is_about_550_originations_a_month(tmp_path):
    truth = write(tmp_path, seed=31, n_loans=550 * 57)
    assert truth["loans"] == 31350


def test_current_to_b1_rate_is_about_2_2_percent(book):
    t = book.trans[book.trans["from_state"] == 0]
    rate = (t["to_state"] == 1).mean()
    assert 0.020 < rate < 0.025


def test_delinquency_is_higher_in_december_january_and_lower_in_march_april(book):
    t = book.trans[book.trans["from_state"] == 0]
    cal = t["m"] % 12 + 1
    by_month = (t["to_state"] == 1).groupby(cal).mean()
    base = by_month[[5, 6, 7, 8, 9, 10, 11]].mean()
    assert by_month[[12, 1]].mean() / base > 1.15
    assert by_month[[3, 4]].mean() / base < 0.90


def test_higher_score_bands_go_delinquent_more_often(book):
    t = book.trans[book.trans["from_state"] == 0]
    band = book.loan_attributes()["score_band"].to_numpy()[t["lid"].to_numpy()]
    rates = (t["to_state"] == 1).groupby(band).mean()
    assert rates["A"] < rates["B"] < rates["C"] < rates["D"]
    assert 0.009 < rates["A"] < 0.016 and 0.033 < rates["D"] < 0.047


def test_b1_first_time_flows_match_the_stated_mix(book):
    t = book.trans[(book.trans["from_state"] == 1) & ~book.trans["repeat"]]
    t = t[(t["m"] % 12 + 1).isin([5, 6, 7, 8, 9, 10, 11, 12])]
    shares = t["to_state"].value_counts(normalize=True)
    assert abs(shares[0] - 0.45) < 0.03
    assert abs(shares[1] - 0.25) < 0.03
    assert abs(shares[2] - 0.30) < 0.03


def test_march_b1_cure_rate_is_130_percent_of_october(book):
    model = estimate(book, book.last_month, window=60, weighting="count", credibility=0.0)
    march, october = model.seasonal[2][1, 0], model.seasonal[9][1, 0]
    assert abs(march / october - 1.30) < 0.10


def test_prepayment_is_about_1_4_percent_of_current_loans(book):
    t = book.trans[(book.trans["from_state"] == 0) & (book.trans["age"] < 36)]
    assert 0.012 < (t["to_state"] == 6).mean() < 0.016


def test_cutoff_error_loans_exist_in_the_stated_window(data_dir):
    loans = read_loans(data_dir / "loans.csv")
    hit = loans[
        (loans["origination_date"] >= "2025-01-06") & (loans["origination_date"] <= "2025-03-31")
    ]
    assert 800 < len(hit) < 1300
