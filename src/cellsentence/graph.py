"""Two models that read the molecule as a graph, as a positive control.

The battery's job is to tell apart a model that has a molecular representation
from one that reads characters. So far it has only been shown to *fail* things:
CellGemma, and two of the three synthetic references in ``mocks``. A test that
has only ever failed is not obviously a test — it could be failing everything.

These two pass, and they pass for a reason you can state in advance rather than
discover by running them.

``fingerprint_reader``
    Features come from the molecular graph: a Morgan fingerprint, computed
    after the SMILES is parsed. Two spellings of one molecule parse to the same
    graph, so they give the same fingerprint. The invariance is in the
    *features*.

``gnn_reader``
    A small message-passing network over the atoms, with fixed random weights
    and a sum readout. Permuting the atoms permutes the hidden states, and a
    sum does not care about order. The invariance is in the *architecture*.

**What a pass does not mean.** ``gnn_reader`` has random weights. It has never
been trained on anything and knows nothing about biology, chemistry or cells.
It passes the battery completely. That is the point: the battery tests whether
a model *has a molecular representation*, which is a necessary condition and
nothing more. A model can pass it and be useless. A model that fails it cannot
generalize to a compound it has not seen spelled that way, whatever else it can
do.

Neither of these is offered as a model anyone should use. They are controls.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

__all__ = ["GENES", "fingerprint_reader", "gnn_reader", "atom_features",
           "graph_of", "readout"]

#: The same vocabulary the synthetic references rank, so scores are comparable.
GENES: tuple[str, ...] = tuple(f"GENE{i:04d}" for i in range(2000))

_SMILES = re.compile(r"^SMILES: (.+)$", re.M)
_CONC = re.compile(r"^Concentration: ([0-9.]+)", re.M)


def _parse(prompt: str) -> tuple[str, float]:
    m = _SMILES.search(prompt)
    c = _CONC.search(prompt)
    return (m.group(1) if m else prompt), (float(c.group(1)) if c else 0.0)


def _mol(smiles: str):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles)


# --------------------------------------------------------------------------
# features from the graph
# --------------------------------------------------------------------------

def atom_features(mol) -> np.ndarray:
    """Per-atom features, all read off the graph rather than the string."""
    rows = []
    for a in mol.GetAtoms():
        rows.append([
            a.GetAtomicNum() / 100.0,
            a.GetDegree() / 4.0,
            float(a.GetIsAromatic()),
            a.GetFormalCharge() / 2.0,
            float(a.IsInRing()),
            a.GetTotalNumHs() / 4.0,
        ])
    return np.asarray(rows, dtype=np.float64)


def graph_of(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Atom features and adjacency. Returns None if the SMILES will not parse."""
    mol = _mol(smiles)
    if mol is None:
        return None
    n = mol.GetNumAtoms()
    adj = np.zeros((n, n), dtype=np.float64)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i, j] = adj[j, i] = 1.0
    return atom_features(mol), adj


# --------------------------------------------------------------------------
# the fingerprint reader: invariance in the features
# --------------------------------------------------------------------------

@lru_cache(maxsize=512)
def _fingerprint(smiles: str, bits: int = 2048) -> tuple[int, ...] | None:
    from rdkit import DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    mol = _mol(smiles)
    if mol is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    arr = np.zeros((bits,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), arr)
    return tuple(int(x) for x in arr)


def _projection(rows: int, cols: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, cols))


def fingerprint_reader(prompt: str, n: int = 200) -> Sequence[str]:
    """Rank genes from a Morgan fingerprint of the parsed molecule.

    The fingerprint is a function of the graph, so every valid spelling of one
    molecule gives the same vector, and different molecules give different
    ones. Nothing here is learned.
    """
    smiles, conc = _parse(prompt)
    fp = _fingerprint(smiles)
    if fp is None:
        return list(GENES[:n])
    vec = np.asarray(fp, dtype=np.float64)
    scores = vec @ _projection(len(vec), len(GENES), seed=11)
    scores = scores + conc * _projection(1, len(GENES), seed=12)[0]
    return [GENES[i] for i in np.argsort(-scores)[:n]]


# --------------------------------------------------------------------------
# the message-passing reader: invariance in the architecture
# --------------------------------------------------------------------------

def readout(x: np.ndarray, adj: np.ndarray, *, width: int = 64,
            depth: int = 3, seed: int = 7) -> np.ndarray:
    """Message passing with fixed random weights, then a sum over atoms.

    Permuting the atoms sends x to Px and adj to P adj P-transpose, so every
    hidden state is permuted the same way and the sum is unchanged. The
    invariance is structural: no training can remove it and none is needed to
    get it.

    Floating-point addition is not associative, so the sum of a permuted
    sequence can differ in the last bits. The ranking that follows is robust to
    that, which the tests check rather than assume.
    """
    w_in = _projection(x.shape[1], width, seed)
    w_self = _projection(width, width, seed + 1)
    w_neigh = _projection(width, width, seed + 2)
    h = np.tanh(x @ w_in)
    for _ in range(depth):
        h = np.tanh(h @ w_self + adj @ h @ w_neigh)
    return h.sum(axis=0)


def gnn_reader(prompt: str, n: int = 200) -> Sequence[str]:
    """Rank genes from a sum-pooled message-passing embedding of the graph.

    Untrained. It knows nothing. It passes the battery, which is exactly what
    makes it a control: the battery asks whether a model reads molecules, not
    whether it is any good.
    """
    smiles, conc = _parse(prompt)
    g = graph_of(smiles)
    if g is None:
        return list(GENES[:n])
    x, adj = g
    emb = readout(x, adj)
    scores = emb @ _projection(len(emb), len(GENES), seed=13)
    scores = scores + conc * _projection(1, len(GENES), seed=14)[0]
    return [GENES[i] for i in np.argsort(-scores)[:n]]
