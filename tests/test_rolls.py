import numpy as np
import pytest
from helpers import REPEAT, SMALL, book_of

from bucketroll.forecast import opening_book
from bucketroll.months import to_index
from bucketroll.rolls import estimate
from bucketroll.states import allowed_mask, state_names

APRIL = to_index("2025-04")


def test_count_weighted_matrix_matches_hand_counts():
    model = estimate(book_of(SMALL), APRIL, weighting="count")
    c, b1, b2, po = 0, 1, 2, 6
    # C row: 6 transitions (2 stay, 3 to B1, 1 payoff).
    assert model.pooled[c, c] == pytest.approx(2 / 6)
    assert model.pooled[c, b1] == pytest.approx(3 / 6)
    assert model.pooled[c, po] == pytest.approx(1 / 6)
    # B1 row: 3 transitions (cure, stay, roll).
    assert model.pooled[b1, [c, b1, b2]] == pytest.approx([1 / 3] * 3)


def test_balance_weighted_matrix_uses_post_principal_balances():
    model = estimate(book_of(SMALL), APRIL, weighting="balance")
    c, b1, b2, po = 0, 1, 2, 6
    assert model.pooled[c, [c, b1, po]] == pytest.approx([1000 / 2850, 1500 / 2850, 350 / 2850])
    assert model.pooled[b1, [c, b1, b2]] == pytest.approx([400 / 1400, 100 / 1400, 900 / 1400])


def test_principal_rate_is_collected_over_opening_balance_by_state():
    model = estimate(book_of(SMALL), APRIL)
    assert model.principal_rate[0] == pytest.approx(250 / 3100)
    assert model.principal_rate[1] == pytest.approx(100 / 1500)
    assert model.principal_rate[5] == 0.0


@pytest.mark.parametrize("split", [False, True])
def test_rows_sum_to_one_absorbing_rows_absorb_and_forbidden_cells_are_zero(book, split):
    model = estimate(book, book.last_month, split_repeat=split)
    names = model.states
    mats = np.concatenate([model.pooled[None], model.seasonal])
    assert np.abs(mats.sum(axis=2) - 1.0).max() < 1e-12
    for absorbing in ("CO", "PO"):
        k = names.index(absorbing)
        assert np.all(mats[:, k, k] == 1.0)
    assert np.all(mats[:, ~allowed_mask(names)] == 0.0)
    assert mats[0, names.index("C"), names.index("B2")] == 0.0


def test_forbidden_transition_in_tape_is_refused():
    book = book_of([("A", "2025-01", "C", 100, 0), ("A", "2025-02", "B2", 100, 0)])
    with pytest.raises(ValueError, match="forbids"):
        estimate(book, to_index("2025-02"))


def test_window_ends_at_as_of_and_ignores_later_months():
    book = book_of(SMALL)
    until_march = estimate(book, to_index("2025-03"), weighting="count")
    # Only Feb and Mar transitions: C row has C->C x2, C->B1 x3 (L1 Mar, L2 Feb, L3 Mar).
    assert until_march.pooled[0, 6] == 0.0
    assert until_march.pooled[0, 1] == pytest.approx(3 / 5)


def test_calendar_month_row_is_shrunk_towards_pooled():
    book = book_of(SMALL)
    raw = estimate(book, APRIL, weighting="count", credibility=0.0)
    shrunk = estimate(book, APRIL, weighting="count", credibility=3.0)
    # April C row has one observation (C->PO): raw 1.0 payoff, shrunk 1/(1+3) of it.
    assert raw.seasonal[3][0, 6] == 1.0
    assert shrunk.seasonal[3][0, 6] == pytest.approx(0.25 * 1.0 + 0.75 * (1 / 6))
    assert shrunk.seasonal[3].sum(axis=1) == pytest.approx(np.ones(7))


def test_split_repeat_separates_borrowers_with_30_plus_history():
    book = book_of(REPEAT)
    model = estimate(book, to_index("2025-06"), weighting="count", split_repeat=True)
    names = model.states
    b1, b1r, b2, c = (names.index(n) for n in ("B1", "B1R", "B2", "C"))
    assert model.pooled[b1, b2] == 1.0  # first B1 spell rolled
    assert model.pooled[b1r, b2] == 1.0  # the repeat spell rolled
    assert model.pooled[c, b1] == 0.5 and model.pooled[c, b1r] == 0.5


def test_opening_book_splits_b1_by_history():
    rows = REPEAT[:5]  # ends 2025-05 with the loan back in B1 after a B2 spell
    book = book_of(rows)
    may = to_index("2025-05")
    assert opening_book(book, may).tolist() == [0, 80, 0, 0, 0, 0, 0]
    split = opening_book(book, may, split_repeat=True)
    assert split[state_names(True).index("B1R")] == 80 and split[1] == 0
