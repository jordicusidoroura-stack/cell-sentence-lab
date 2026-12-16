"""Turning expression vectors into 'cell sentences' and back.

A cell sentence is the central trick of this model family: a cell's
expression profile is reduced to a rank-ordered list of gene symbols, so a
language model can read it. Rank is kept; magnitude is thrown away.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "to_cell_sentence",
    "mean_shift_profile",
    "parse_residual_tokens",
    "reconstruct_from_ranks",
]


def to_cell_sentence(expression, gene_names, top_k: int = 1000) -> str:
    """Build a cell sentence from one cell's expression vector.

    Follows the published recipe: drop genes at or below zero, sort
    descending by expression, uppercase the symbols, keep the top ``top_k``,
    join with single spaces.

    Parameters
    ----------
    expression : array of shape (n_genes,)
    gene_names : sequence of str, same length
    top_k : how many genes to keep

    Returns
    -------
    A space-joined string of uppercase gene symbols, highest expressed first.

    Notes
    -----
    Ties are broken by the order genes appear in ``gene_names``. Real data
    has many ties at low counts, so the tail of a long sentence is partly
    arbitrary. This matters when you compare sentences directly.
    """
    expression = np.asarray(expression, dtype=float)
    gene_names = np.asarray(gene_names, dtype=object)
    if expression.shape[0] != gene_names.shape[0]:
        raise ValueError(
            f"expression has {expression.shape[0]} genes but gene_names has "
            f"{gene_names.shape[0]}"
        )
    keep = expression > 0
    if not keep.any():
        return ""
    idx = np.flatnonzero(keep)
    # stable sort on the negated values gives descending order, ties in
    # original gene order
    order = idx[np.argsort(-expression[idx], kind="stable")][:top_k]
    return " ".join(str(g).upper() for g in gene_names[order])


def mean_shift_profile(control_expression, mean_delta_global):
    """The baseline every serious model has to beat.

    Predicts the dataset-wide average response applied to this cell, floored
    at zero: ``max(0, control + mean_delta_global)``.

    This is not a strawman. Published benchmarks repeatedly find that deep
    models fail to beat it, and CellGemma puts it inside its own prompt so
    the network only has to predict the residual from it.
    """
    control_expression = np.asarray(control_expression, dtype=float)
    mean_delta_global = np.asarray(mean_delta_global, dtype=float)
    return np.maximum(0.0, control_expression + mean_delta_global)


def parse_residual_tokens(output: str):
    """Parse a ``+GENE -GENE`` output string into two ordered lists.

    Returns ``(up, down)``, each a list of gene symbols in the order the
    model emitted them, which is its claimed ranking by effect magnitude.
    Tokens without a leading sign are ignored, as are duplicates after the
    first occurrence.
    """
    up, down, seen = [], [], set()
    for tok in output.split():
        if len(tok) < 2 or tok[0] not in "+-":
            continue
        sign, gene = tok[0], tok[1:].upper()
        if gene in seen:
            continue
        seen.add(gene)
        (up if sign == "+" else down).append(gene)
    return up, down


def reconstruct_from_ranks(up, down, gene_names, control_expression, scale: float = 1.0):
    """A deliberately crude stand-in for the learned ExpressionDecoder.

    Assigns each named gene a residual that decays linearly with its rank,
    positive for ``up`` and negative for ``down``, and zero for every gene
    the model did not name. Clipped so predicted expression stays at or
    above zero.

    This exists so the pipeline is runnable and inspectable end to end
    without the real decoder weights. It is NOT the published decoder, which
    is a trained MLP, and it will score worse. Swap it out before quoting
    any number.
    """
    gene_names = np.asarray(gene_names, dtype=object)
    control_expression = np.asarray(control_expression, dtype=float)
    index = {str(g).upper(): i for i, g in enumerate(gene_names)}
    residual = np.zeros(gene_names.shape[0], dtype=float)

    for genes, sign in ((up, 1.0), (down, -1.0)):
        n = len(genes)
        for rank, gene in enumerate(genes):
            i = index.get(gene)
            if i is not None:
                residual[i] = sign * scale * (1.0 - rank / max(n, 1))

    predicted = np.maximum(0.0, control_expression + residual)
    return predicted, predicted - control_expression
