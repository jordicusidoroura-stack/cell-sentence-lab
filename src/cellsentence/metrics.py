"""Metrics for perturbation prediction.

Read this before you read anything else in the repo. The single most
common way to get a wrong answer in this field is to score a model on a
metric that flatters it, so every function here states what it rewards and
what it ignores.

For competition-grade scoring use Arc Institute's `cell-eval` package.
These implementations are for teaching: short enough to read in one sitting.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "pearson_delta",
    "mae",
    "de_overlap",
    "perturbation_discrimination",
]


def pearson_delta(pred_delta, true_delta) -> float:
    """Correlation between predicted and observed change from control.

    Rewards getting the *shape* of the response right. Ignores amplitude
    entirely: a prediction scaled by 0.1 scores identically to one scaled by
    10. That blind spot is exactly why a model can post a respectable
    Pearson delta while being useless for deciding a dose.

    Returns 0.0 when either vector is constant, since correlation is
    undefined there.
    """
    p = np.asarray(pred_delta, dtype=float).ravel()
    t = np.asarray(true_delta, dtype=float).ravel()
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    if p.std() == 0 or t.std() == 0:
        return 0.0
    return float(np.corrcoef(p, t)[0, 1])


def mae(pred, true) -> float:
    """Mean absolute error. Penalizes amplitude, unlike `pearson_delta`.

    Dominated by highly expressed genes, so a model can win on MAE by
    getting housekeeping genes right and every interesting gene wrong.
    """
    p = np.asarray(pred, dtype=float).ravel()
    t = np.asarray(true, dtype=float).ravel()
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    return float(np.abs(p - t).mean())


def de_overlap(pred_delta, true_delta, k: int = 100) -> float:
    """Jaccard overlap of the top-k most-changed genes, by absolute change.

    Asks the question a biologist actually asks: did we identify the right
    genes? Direction-blind by default, because it ranks on absolute change.

    Returns a value in [0, 1]. With k >= n_genes it always returns 1.0,
    which is a good reason to keep k well below the gene count.
    """
    p = np.abs(np.asarray(pred_delta, dtype=float).ravel())
    t = np.abs(np.asarray(true_delta, dtype=float).ravel())
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {t.shape}")
    k = min(k, p.shape[0])
    top_p = set(np.argsort(-p, kind="stable")[:k].tolist())
    top_t = set(np.argsort(-t, kind="stable")[:k].tolist())
    union = top_p | top_t
    return len(top_p & top_t) / len(union) if union else 0.0


def perturbation_discrimination(pred_deltas, true_deltas) -> float:
    """Can the predictions tell perturbations apart?

    For each perturbation, rank every true profile by L1 distance to the
    prediction, and record the normalized rank of the correct one. Returns
    the mean over perturbations, where **0.0 is perfect** and 0.5 is chance.

    This is the metric that exposes the failure mode benchmarks keep
    reporting: a model that predicts nearly the same response for every
    perturbation can score well on correlation while scoring at chance here.
    Always report it alongside `pearson_delta`.

    This is a teaching reimplementation of the idea behind Arc's
    Perturbation Discrimination Score, not that score itself.
    """
    pred = np.atleast_2d(np.asarray(pred_deltas, dtype=float))
    true = np.atleast_2d(np.asarray(true_deltas, dtype=float))
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {true.shape}")
    n = pred.shape[0]
    if n < 2:
        raise ValueError("need at least 2 perturbations to discriminate between them")

    ranks = []
    for i in range(n):
        dist = np.abs(true - pred[i]).sum(axis=1)
        closer = int((dist < dist[i]).sum())
        # Ties count as half. Without this, a model that predicts the SAME
        # profile for every perturbation ties everywhere, scores 0 closer,
        # and so appears perfect: the exact failure this metric must catch.
        tied = int((dist == dist[i]).sum()) - 1
        ranks.append((closer + 0.5 * tied) / (n - 1))
    return float(np.mean(ranks))
