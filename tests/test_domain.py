import numpy as np
import pytest

from cellsentence.domain import (
    KNNDomain,
    LeverageDomain,
    RangeDomain,
    calibrate_threshold,
    coverage_error_curve,
)

rng = np.random.default_rng(0)
TRAIN = rng.normal(0.0, 1.0, size=(200, 3))


@pytest.mark.parametrize("cls", [LeverageDomain, KNNDomain, RangeDomain])
def test_far_points_score_higher_than_near_points(cls):
    d = cls().fit(TRAIN)
    near = d.score(rng.normal(0.0, 1.0, size=(50, 3)))
    far = d.score(rng.normal(12.0, 1.0, size=(50, 3)))
    assert far.mean() > near.mean()


@pytest.mark.parametrize("cls", [LeverageDomain, KNNDomain, RangeDomain])
def test_in_domain_flags_far_points(cls):
    d = cls().fit(TRAIN)
    assert d.in_domain(rng.normal(0.0, 1.0, size=(20, 3))).mean() > 0.7
    assert d.in_domain(rng.normal(12.0, 1.0, size=(20, 3))).mean() < 0.1


def test_range_domain_is_exactly_zero_inside_the_box():
    d = RangeDomain().fit(TRAIN)
    inside = TRAIN[:10]
    assert np.allclose(d.score(inside), 0.0)
    assert d.score(np.full((1, 3), 99.0))[0] > 0


def test_leverage_threshold_is_three_p_over_n():
    d = LeverageDomain().fit(TRAIN)
    assert d.threshold_ == pytest.approx(3.0 * 3 / 200)


def test_constant_feature_does_not_make_everything_novel():
    X = np.column_stack([rng.normal(size=100), np.full(100, 7.0)])
    d = KNNDomain().fit(X)
    s = d.score(np.column_stack([rng.normal(size=10), np.full(10, 7.0)]))
    assert np.all(np.isfinite(s))


def test_knn_rejects_k_larger_than_training_set():
    with pytest.raises(ValueError):
        KNNDomain(k=50).fit(TRAIN[:10])


def test_calibrate_picks_the_loosest_threshold_within_tolerance():
    scores = np.arange(100, dtype=float)
    errors = np.arange(100, dtype=float)          # error rises with novelty
    tau = calibrate_threshold(scores, errors, tolerance=10.0)
    kept = errors[scores <= tau]
    assert kept.mean() <= 10.0
    assert errors[scores <= tau + 1].mean() > 10.0


def test_calibrate_returns_nan_when_nothing_qualifies():
    scores = np.arange(50, dtype=float)
    errors = np.full(50, 99.0)
    assert np.isnan(calibrate_threshold(scores, errors, tolerance=1.0))


def test_coverage_curve_rises_when_novelty_tracks_error():
    scores = np.arange(100, dtype=float)
    errors = np.arange(100, dtype=float)
    cov, err = coverage_error_curve(scores, errors)
    assert cov[0] < cov[-1]
    assert err[0] < err[-1]


def test_coverage_curve_is_flat_when_novelty_is_uninformative():
    scores = rng.normal(size=200)
    errors = np.full(200, 5.0)
    _, err = coverage_error_curve(scores, errors)
    assert np.allclose(err, 5.0)
