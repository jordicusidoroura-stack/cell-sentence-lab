import numpy as np

from cellsentence.baselines import MeanShiftBaseline
from cellsentence.evaluate import aggregate_profiles, evaluate


def test_aggregate_averages_replicates():
    names, prof = aggregate_profiles(["a", "a", "b"], np.array([[0.0, 0.0], [2.0, 2.0], [5.0, 5.0]]))
    assert names == ["a", "b"]
    assert np.allclose(prof, [[1.0, 1.0], [5.0, 5.0]])


def test_aggregate_carries_extra():
    names, prof, extra = aggregate_profiles(["a", "a"], np.zeros((2, 2)), extra=["CCO", "CCO"])
    assert names == ["a"] and extra == ["CCO"]


def test_evaluate_returns_all_four():
    y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    m = MeanShiftBaseline().fit(["a", "b", "c"], y)
    out = evaluate(m, ["a", "b", "c"], y, k=1)
    assert set(out) == {"pearson_delta", "mae", "de_overlap@1", "discrimination"}
    assert out["discrimination"] >= 0.4      # identical predictions: chance
