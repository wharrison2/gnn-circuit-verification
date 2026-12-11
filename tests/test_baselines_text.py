"""Text-only difficulty baseline: number parsing, answer-blind features."""
import numpy as np

from gnn_interp.baselines import difficulty_features


def test_difficulty_features_ignore_answer():
    f = difficulty_features("48 + 39 = 87", "", 2)
    assert np.array_equal(f, difficulty_features("48 + 39 = 99", "", 2), equal_nan=True)  # answer-blind
    assert f[0] == 48 and f[1] == 39 and f[4] == 2 and f[8] == 1 and f[12] == 1  # operands, digits, '+', carry
    assert f[-1] == 2 and difficulty_features("48 + 31 = 79")[12] == 0
    assert difficulty_features("52 - 38 = 14")[12] == 1  # borrow
    g = difficulty_features("= 42 + 5", "12 + 30 + 5")  # chained: operands from prev_line, 1 op remaining
    assert g[:3].tolist() == [12, 30, 5] and g[-2] == 1
    assert np.array_equal(g, difficulty_features("= 99 + 5", "12 + 30 + 5"), equal_nan=True)


def test_parsers_read_thousands_separators():
    assert difficulty_features("= 1,234 + 5", "1,000 + 234 + 5")[:3].tolist() == [1000, 234, 5]


def test_matrix_fit_predict_drops_all_nan_columns():
    """scikit-learn >= 1.9 gradient boosting raises on a column with no values (e.g. the carry flag)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from gnn_interp.baselines import matrix_fit_predict

    rng = np.random.default_rng(0)
    X = np.c_[rng.normal(size=40), np.full(40, np.nan)]
    fp = matrix_fit_predict(X, (X[:, 0] > 0).astype(int), lambda s: HistGradientBoostingClassifier(random_state=s))
    p = fp(np.arange(30), np.arange(30, 40), 0)
    assert p.shape == (10,) and np.isfinite(p).all()
