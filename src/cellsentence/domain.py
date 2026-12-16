r"""Applicability domain: where a model's predictions may be trusted.

A model fitted on data is a statement about the region that data covered. Ask
it about a point far outside that region and it will still answer, confidently
and without any signal that it has left the ground it stands on. The
applicability domain makes that boundary explicit.

This is not a new idea and not a soft one. It is OECD validation principle 3
for QSAR models used in regulatory submissions: a model without a defined
applicability domain is not accepted. The concept is standard in
cheminformatics and almost absent from the single-cell perturbation literature,
which is one reason this module exists.

What it catches, and what it does not
-------------------------------------
Input novelty detects **extrapolation**: the query sits outside the region the
training data covered. It does **not** detect **misspecification**: a model
whose functional form is simply wrong is wrong everywhere, including at points
comfortably inside its domain. These are different diseases and only one of
them is visible from the inputs.

Notebook 10 measures exactly this split: novelty score should track error for a
learned model, whose failure is covariate shift, and not for a misspecified
mechanistic model, whose failure is not.

Estimators
----------
Let :math:`X \in \mathbb{R}^{n \times p}` be the standardised training design
matrix (each column centred and scaled by the training mean and standard
deviation), and :math:`x` a standardised query.

**Leverage (Williams plot).** The hat-matrix diagonal

.. math:: h(x) = x^\top (X^\top X)^{-1} x

with the conventional warning threshold :math:`h^* = 3p/n`. Measures distance
from the training centroid in the metric of the training covariance, so it is
sensitive to correlations between features. Classical, cheap, and assumes the
training set is roughly ellipsoidal.

**k-nearest-neighbour distance.** The mean Euclidean distance from the query to
its :math:`k` nearest training points. Makes no shape assumption, so it handles
clustered or non-convex training sets that leverage misjudges.

**Range (bounding box).** The largest per-feature excursion outside the
training min-max box, zero inside it. Crude, but it is the exact failure
condition for a tree ensemble: outside the training range of a feature, a tree
can only repeat the nearest value it saw.

Trust region
------------
A novelty score alone is not a decision. The trust region is

.. math:: \mathcal{D}_\tau = \{x : s(x) \le \tau\}

where :math:`\tau` is chosen so that the error of points inside it stays within
a tolerance you declare in advance. ``calibrate_threshold`` picks that
:math:`\tau` from held-out scores and errors. Declaring the tolerance first is
the whole discipline: a threshold tuned after seeing which points you wanted to
keep is not a trust region, it is a rationalisation.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "LeverageDomain",
    "KNNDomain",
    "RangeDomain",
    "calibrate_threshold",
    "coverage_error_curve",
]


class _Standardiser:
    def fit(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        # a feature with no training variation carries no information about
        # novelty; scaling it by zero would make every query infinitely novel
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return (X - self.mean_) / self.scale_


class _Base(_Standardiser):
    """Shared threshold logic. ``fit`` is inherited from the standardiser and
    extended by each subclass; only ``score`` is genuinely abstract."""

    threshold_: float

    def score(self, X):
        """Novelty score, higher meaning further outside the training region."""
        raise NotImplementedError

    def in_domain(self, X, threshold: float | None = None):
        tau = self.threshold_ if threshold is None else float(threshold)
        return self.score(X) <= tau


class LeverageDomain(_Base):
    r"""Hat-matrix leverage, :math:`h(x) = x^\top (X^\top X)^{-1} x`.

    ``threshold_`` is set to the conventional :math:`h^* = 3p/n`. That number is
    a convention from the QSAR literature, not a derived optimum: calibrate it
    against error when you can.
    """

    def __init__(self, ridge: float = 1e-8):
        self.ridge = float(ridge)

    def fit(self, X):
        super().fit(X)
        Z = self.transform(X)
        n, p = Z.shape
        self.inv_ = np.linalg.pinv(Z.T @ Z + self.ridge * np.eye(p))
        self.threshold_ = 3.0 * p / n
        self.n_, self.p_ = n, p
        return self

    def score(self, X):
        Z = self.transform(X)
        return np.einsum("ij,jk,ik->i", Z, self.inv_, Z)


class KNNDomain(_Base):
    """Mean Euclidean distance to the k nearest training points.

    ``threshold_`` defaults to the 95th percentile of the training set's own
    scores, so about 5% of training points are nominally out of domain. That is
    a starting value, not a result.
    """

    def __init__(self, k: int = 5, percentile: float = 95.0):
        self.k = int(k)
        self.percentile = float(percentile)

    def fit(self, X):
        super().fit(X)
        self.train_ = self.transform(X)
        if self.k >= self.train_.shape[0]:
            raise ValueError(f"k={self.k} needs more than {self.train_.shape[0]} training points")
        # exclude self-distance when scoring the training set
        d = np.linalg.norm(self.train_[:, None, :] - self.train_[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        own = np.sort(d, axis=1)[:, : self.k].mean(axis=1)
        self.threshold_ = float(np.percentile(own, self.percentile))
        return self

    def score(self, X):
        Z = self.transform(X)
        d = np.linalg.norm(Z[:, None, :] - self.train_[None, :, :], axis=2)
        return np.sort(d, axis=1)[:, : self.k].mean(axis=1)


class RangeDomain(_Base):
    """Largest per-feature excursion outside the training bounding box.

    Zero inside the box. This is the exact condition under which a tree
    ensemble's prediction stops changing, so it is the right detector for that
    specific failure and a poor one for anything else.
    """

    def fit(self, X):
        super().fit(X)
        Z = self.transform(X)
        self.lo_, self.hi_ = Z.min(axis=0), Z.max(axis=0)
        self.threshold_ = 0.0
        return self

    def score(self, X):
        Z = self.transform(X)
        below = np.clip(self.lo_ - Z, 0.0, None)
        above = np.clip(Z - self.hi_, 0.0, None)
        return np.maximum(below, above).max(axis=1)


def calibrate_threshold(scores, errors, tolerance: float, min_coverage: float = 0.05) -> float:
    """Largest novelty threshold whose retained points stay within ``tolerance``.

    Walks candidate thresholds from strictest to loosest and returns the
    loosest one at which the mean error of the retained points is still at or
    below ``tolerance``, provided at least ``min_coverage`` of points are
    retained. Returns ``nan`` when no threshold qualifies, which is itself the
    answer: on this data, at this tolerance, there is no trustworthy region.

    Declare ``tolerance`` before you look at the curve.
    """
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if scores.shape != errors.shape:
        raise ValueError(f"shape mismatch: {scores.shape} vs {errors.shape}")

    order = np.argsort(scores)
    s, e = scores[order], errors[order]
    running = np.cumsum(e) / np.arange(1, e.size + 1)
    n_min = max(1, int(np.ceil(min_coverage * e.size)))

    ok = np.flatnonzero(running <= tolerance)
    ok = ok[ok >= n_min - 1]
    return float(s[ok[-1]]) if ok.size else float("nan")


def coverage_error_curve(scores, errors, n_points: int = 25):
    """Error against coverage as the novelty threshold is loosened.

    Returns ``(coverage, mean_error)``. A useful novelty score produces a curve
    that rises: keep only the points you trust most and the error should fall.
    A flat curve means the score carries no information about error, however
    sound its theory.
    """
    scores = np.asarray(scores, dtype=float)
    errors = np.asarray(errors, dtype=float)
    order = np.argsort(scores)
    e = errors[order]
    ks = np.unique(np.linspace(1, e.size, n_points).astype(int))
    return ks / e.size, np.array([e[:k].mean() for k in ks])
