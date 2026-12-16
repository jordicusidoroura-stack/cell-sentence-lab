"""The baselines a new model has to beat.

Published benchmarks have repeatedly found that foundation models fail to
beat these. Build them first, make them strong, and treat any model that
cannot clear them as not yet working.

Every baseline implements the same two methods, so they drop into the same
evaluation loop as a real model:

    fit(perturbations, deltas)  ->  self
    predict(perturbation)       ->  delta vector
"""
from __future__ import annotations

import numpy as np

__all__ = ["ControlBaseline", "MeanShiftBaseline", "AdditiveBaseline", "RetrievalBaseline"]


class _Base:
    def fit(self, perturbations, deltas):
        raise NotImplementedError

    def predict(self, perturbation):
        raise NotImplementedError

    def predict_many(self, perturbations):
        return np.vstack([self.predict(p) for p in perturbations])


class ControlBaseline(_Base):
    """Predict no change at all. The floor.

    If a model cannot beat this, it has learned nothing about perturbation.
    Note that on a metric like MAE this baseline is surprisingly hard to
    beat, because most genes really do not change.
    """

    def fit(self, perturbations, deltas):
        self.n_genes_ = np.asarray(deltas).shape[1]
        return self

    def predict(self, perturbation):
        return np.zeros(self.n_genes_, dtype=float)


class MeanShiftBaseline(_Base):
    """Predict the average response across all training perturbations.

    The one to watch. It ignores which drug you gave the cell, so any model
    that fails to beat it is, in effect, also ignoring the drug.
    """

    def fit(self, perturbations, deltas):
        self.mean_delta_ = np.asarray(deltas, dtype=float).mean(axis=0)
        return self

    def predict(self, perturbation):
        return self.mean_delta_.copy()


class AdditiveBaseline(_Base):
    """For combinations: the sum of the single-perturbation effects.

    Expects perturbations given as tuples of component names. For a
    combination it returns the sum of its components' measured mean effects;
    for anything unseen it falls back to the global mean.

    In the published double-perturbation benchmark, no deep model beat this.
    """

    def fit(self, perturbations, deltas):
        deltas = np.asarray(deltas, dtype=float)
        singles: dict = {}
        for p, d in zip(perturbations, deltas):
            comps = (p,) if isinstance(p, str) else tuple(p)
            if len(comps) == 1:
                singles.setdefault(comps[0], []).append(d)
        self.single_ = {k: np.mean(v, axis=0) for k, v in singles.items()}
        self.mean_delta_ = deltas.mean(axis=0)
        return self

    def predict(self, perturbation):
        comps = (perturbation,) if isinstance(perturbation, str) else tuple(perturbation)
        known = [self.single_[c] for c in comps if c in self.single_]
        if not known:
            return self.mean_delta_.copy()
        return np.sum(known, axis=0)


class RetrievalBaseline(_Base):
    """Transfer measured responses from similar perturbations.

    Weights every training perturbation by a similarity kernel over a
    user-supplied feature space (a gene network embedding, a molecular
    fingerprint) and returns the weighted average of their measured deltas.

    This is the baseline that matters most. Modular pipelines built on
    exactly this idea won Arc's 2026 Virtual Cell Challenge, and a recent
    preprint reports that a retrieval model of about half a million
    parameters matches or beats much larger pretrained models. If your
    cell-sentence model cannot beat this, you have not shown that
    pretraining bought you anything.

    Parameters
    ----------
    featurizer : callable mapping a perturbation to a 1-D float vector
    temperature : kernel width; smaller means only near neighbours count
    top_k : if set, average only the k nearest neighbours
    """

    def __init__(self, featurizer, temperature: float = 1.0, top_k: int | None = None):
        self.featurizer = featurizer
        self.temperature = float(temperature)
        self.top_k = top_k

    def fit(self, perturbations, deltas):
        self.deltas_ = np.asarray(deltas, dtype=float)
        self.features_ = np.vstack([np.asarray(self.featurizer(p), dtype=float) for p in perturbations])
        self.mean_delta_ = self.deltas_.mean(axis=0)
        return self

    def predict(self, perturbation):
        q = np.asarray(self.featurizer(perturbation), dtype=float)
        dist = np.linalg.norm(self.features_ - q, axis=1)
        weights = np.exp(-dist / max(self.temperature, 1e-12))

        if self.top_k is not None and self.top_k < weights.shape[0]:
            cut = np.argsort(-weights, kind="stable")[: self.top_k]
            mask = np.zeros_like(weights, dtype=bool)
            mask[cut] = True
            weights = np.where(mask, weights, 0.0)

        total = weights.sum()
        if not np.isfinite(total) or total <= 0:
            # nothing similar enough; fall back rather than divide by zero
            return self.mean_delta_.copy()
        return (weights[:, None] * self.deltas_).sum(axis=0) / total
