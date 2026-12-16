"""Train/test splits, which decide whether your result means anything.

The ordering of difficulty, easiest first:

1. random cells          - leaks almost everything, nearly meaningless
2. unseen perturbation   - the usual claim
3. unseen cell line      - harder
4. unseen scaffold       - the honest test of whether chemistry was learned
5. cross-study           - hardest, and where published margins shrink most

A random split over compounds leaks chemistry, because close analogues of
your test compound sit in training. Published work found that retrieval
scored well under random splits and fell *below* the mean baseline under
scaffold splits. Same model, same data, opposite conclusion.
"""
from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["murcko_scaffold", "scaffold_split", "grouped_split", "RDKIT_AVAILABLE"]

try:  # pragma: no cover - depends on the environment
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except Exception:  # pragma: no cover
    RDKIT_AVAILABLE = False


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold of a molecule, as a canonical SMILES string.

    Needs RDKit. Without it, raises, because the alternative, hashing the
    SMILES string, would silently produce a split that looks like a scaffold
    split and is not one. Install with ``pip install rdkit``.

    Returns the empty string for molecules RDKit cannot parse, and for
    acyclic molecules, which have no ring scaffold. Group those separately
    rather than letting them merge into one bucket by accident.
    """
    if not RDKIT_AVAILABLE:
        raise ImportError(
            "murcko_scaffold needs RDKit. Install it with `pip install rdkit`. "
            "Do not substitute a string hash: it will not group analogues."
        )
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def grouped_split(groups, test_fraction: float = 0.2, seed: int = 0):
    """Split indices so that no group appears on both sides.

    Groups are assigned to the test set in a deterministic, seed-dependent
    order until the target fraction is reached. Returns ``(train_idx,
    test_idx)`` as integer arrays.

    Items with an empty-string group are each treated as their own group, so
    unparsed or acyclic molecules never pool together.
    """
    groups = list(groups)
    n = len(groups)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    keyed = [g if g else f"__singleton_{i}" for i, g in enumerate(groups)]
    members: dict = {}
    for i, g in enumerate(keyed):
        members.setdefault(g, []).append(i)

    # deterministic order that does not depend on dict insertion
    names = sorted(members)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)

    target = int(round(test_fraction * n))
    test: list = []
    for name in names:
        if len(test) >= target:
            break
        test.extend(members[name])

    test_idx = np.array(sorted(test), dtype=int)
    train_idx = np.array(sorted(set(range(n)) - set(test)), dtype=int)
    return train_idx, test_idx


def scaffold_split(smiles_list, test_fraction: float = 0.2, seed: int = 0):
    """Split compounds so that no Bemis-Murcko scaffold spans train and test.

    This is the split to report. It is harder than a random split, and that
    difficulty is the point: it is what distinguishes a model that learned
    chemistry from one that memorized molecules.
    """
    scaffolds = [murcko_scaffold(s) for s in smiles_list]
    return grouped_split(scaffolds, test_fraction=test_fraction, seed=seed)


def _stable_hash(text: str) -> int:
    """Deterministic hash, unlike Python's salted `hash` for str."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
