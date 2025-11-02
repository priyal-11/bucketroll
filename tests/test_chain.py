import numpy as np

from bucketroll.forecast import roll_forward

# States C, D, CO.
MATRIX = np.array([[0.95, 0.05, 0.0], [0.40, 0.40, 0.20], [0.0, 0.0, 1.0]])


def test_two_month_chain_fixture():
    chain = roll_forward(np.array([1000.0, 0.0, 0.0]), [MATRIX, MATRIX])
    assert np.allclose(chain.balances[1], [950.0, 50.0, 0.0], atol=1e-9)
    assert np.allclose(chain.balances[2], [922.5, 67.5, 10.0], atol=1e-9)


def test_charged_off_balance_never_leaves():
    chain = roll_forward(np.array([0.0, 0.0, 40.0]), [MATRIX] * 3)
    assert np.allclose(chain.balances[:, 2], 40.0)


def test_principal_is_collected_before_the_matrix_and_conserved():
    rate = np.array([0.10, 0.0, 0.0])
    chain = roll_forward(np.array([1000.0, 0.0, 0.0]), [MATRIX, MATRIX], rate)
    # Month 1: collect 100, redistribute 900 -> C 855, D 45.
    assert np.allclose(chain.balances[1], [855.0, 45.0, 0.0])
    assert chain.principal[0] == 100.0
    assert np.all(np.abs(chain.conservation_gap()) < 1e-9)
