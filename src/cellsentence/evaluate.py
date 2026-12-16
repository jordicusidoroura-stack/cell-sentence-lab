"""Putting a model through an honest evaluation.

Two helpers that remove the two mistakes people make most often:
aggregating replicates before scoring, and reporting one metric.
"""
from __future__ import annotations

import numpy as np

from .metrics import de_overlap, mae, pearson_delta, perturbation_discrimination

__all__ = ["aggregate_profiles", "evaluate"]


def aggregate_profiles(keys, deltas, extra=None):
    """Average replicate observations down to one profile per key.

    Discrimination metrics are meaningless on raw replicates: two replicates
    of the same compound are supposed to be indistinguishable, so scoring
    them as separate conditions measures noise, not skill. Aggregate first.

    Returns ``(names, profiles)`` or ``(names, profiles, extra_per_name)``
    when ``extra`` is given, with names in sorted order.
    """
    deltas = np.asarray(deltas, dtype=float)
    buckets: dict = {}
    firsts: dict = {}
    for i, k in enumerate(keys):
        buckets.setdefault(k, []).append(deltas[i])
        if extra is not None:
            firsts.setdefault(k, extra[i])

    names = sorted(buckets)
    profiles = np.vstack([np.mean(buckets[n], axis=0) for n in names])
    if extra is None:
        return names, profiles
    return names, profiles, [firsts[n] for n in names]


def evaluate(model, inputs, true_deltas, k: int = 50) -> dict:
    """Score a fitted model on four metrics at once.

    Reporting one metric is how rankings get reversed by accident: published
    work has shown the same models changing order on the same data depending
    on which metric was chosen. Report the set.

    Returns a dict. Higher is better for ``pearson_delta`` and
    ``de_overlap``; lower is better for ``mae`` and ``discrimination``,
    where 0 is perfect and 0.5 is chance.
    """
    true_deltas = np.asarray(true_deltas, dtype=float)
    pred = model.predict_many(inputs)
    return {
        "pearson_delta": float(np.mean([pearson_delta(p, t) for p, t in zip(pred, true_deltas)])),
        "mae": mae(pred, true_deltas),
        f"de_overlap@{k}": float(np.mean([de_overlap(p, t, k=k) for p, t in zip(pred, true_deltas)])),
        "discrimination": perturbation_discrimination(pred, true_deltas),
    }
