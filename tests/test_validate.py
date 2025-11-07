from helpers import raw_tape

from bucketroll.validate import validate


def messages(rows):
    """Issues other than the first-row rule, which hand-built mid-life tapes ignore."""
    return [str(i) for i in validate(raw_tape(rows)) if "first row" not in i.message]


def test_clean_tape_has_no_issues():
    rows = [
        ("A", "2025-01", "C", 100, 0),
        ("A", "2025-02", "B1", 100, 0),
        ("A", "2025-03", "C", 80, 20),
    ]
    assert validate(raw_tape(rows)) == []


def test_c_to_b3_jump_names_loan_and_month():
    rows = [("A", "2025-01", "C", 100, 0), ("A", "2025-02", "B3", 100, 0)]
    (issue,) = validate(raw_tape(rows))
    assert (issue.loan_id, issue.month) == ("A", "2025-02")
    assert "C to B3" in issue.message and "one bucket" in issue.message


def test_row_after_charge_off_is_rejected():
    rows = [
        ("A", "2025-01", "B4", 100, 0),
        ("A", "2025-02", "CO", 100, 0),
        ("A", "2025-03", "CO", 100, 0),
    ]
    assert messages(rows) == ["loan A 2025-03: row after charge-off; charged off is absorbing"]


def test_jump_and_row_after_charge_off_are_both_reported():
    rows = [
        ("A", "2025-01", "C", 100, 0),
        ("A", "2025-02", "B3", 100, 0),
        ("B", "2025-01", "B4", 50, 0),
        ("B", "2025-02", "CO", 50, 0),
        ("B", "2025-03", "B4", 50, 0),
    ]
    got = messages(rows)
    assert len(got) == 2
    assert got[0].startswith("loan A 2025-02") and got[1].startswith("loan B 2025-03")


def test_charge_off_only_from_b4():
    rows = [("A", "2025-01", "B3", 100, 0), ("A", "2025-02", "CO", 100, 0)]
    assert "only B4 can charge off" in messages(rows)[0]


def test_payoff_only_from_current():
    rows = [("A", "2025-01", "B1", 100, 0), ("A", "2025-02", "PO", 100, 0)]
    assert "only a current loan can pay off" in messages(rows)[0]


def test_partial_cure_is_not_a_cure():
    rows = [("A", "2025-01", "B3", 100, 0), ("A", "2025-02", "B1", 100, 0)]
    assert "without curing to current" in messages(rows)[0]


def test_negative_balance_and_broken_accounting():
    got = messages([("A", "2025-01", "C", 100, 0), ("A", "2025-02", "C", -5, 0)])
    assert any("negative balance" in m for m in got)
    got = messages([("A", "2025-01", "C", 100, 0), ("A", "2025-02", "C", 90, 5)])
    assert any("balance does not equal prior balance minus principal paid" in m for m in got)


def test_gap_in_months_and_unknown_state():
    got = messages([("A", "2025-01", "C", 100, 0), ("A", "2025-03", "C", 100, 0)])
    assert "months are not consecutive" in got[0]
    assert "unknown state 'X'" in messages([("A", "2025-01", "X", 100, 0)])[0]


def test_first_row_must_be_current():
    (issue,) = validate(raw_tape([("A", "2025-01", "B2", 100, 0)]))
    assert str(issue) == "loan A 2025-01: first row of a loan must be current"
