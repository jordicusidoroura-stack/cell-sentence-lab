import numpy as np

from cellsentence.baselines import (
    AdditiveBaseline,
    ControlBaseline,
    MeanShiftBaseline,
    RetrievalBaseline,
)


def test_control_predicts_zero():
    m = ControlBaseline().fit(["a", "b"], np.ones((2, 4)))
    assert np.allclose(m.predict("a"), np.zeros(4))


def test_mean_shift_is_the_mean():
    d = np.array([[1.0, 2.0], [3.0, 4.0]])
    m = MeanShiftBaseline().fit(["a", "b"], d)
    assert np.allclose(m.predict("anything"), [2.0, 3.0])


def test_additive_sums_known_singles():
    perts = [("a",), ("b",)]
    d = np.array([[1.0, 0.0], [0.0, 2.0]])
    m = AdditiveBaseline().fit(perts, d)
    assert np.allclose(m.predict(("a", "b")), [1.0, 2.0])


def test_additive_falls_back_for_unknown():
    m = AdditiveBaseline().fit([("a",)], np.array([[1.0, 1.0]]))
    assert np.allclose(m.predict(("zzz",)), [1.0, 1.0])


def test_retrieval_recovers_the_near_neighbour():
    feats = {"a": [0.0], "b": [10.0]}
    d = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = RetrievalBaseline(lambda p: feats[p], temperature=0.5).fit(["a", "b"], d)
    out = m.predict("a")
    assert out[0] > 0.9 and out[1] < 0.1


def test_retrieval_falls_back_when_nothing_is_close():
    feats = {"a": [0.0], "b": [1.0], "far": [1e6]}
    d = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = RetrievalBaseline(lambda p: feats[p], temperature=1e-6).fit(["a", "b"], d)
    out = m.predict("far")           # all weights underflow to zero
    assert np.all(np.isfinite(out))
    assert np.allclose(out, [0.5, 0.5])
