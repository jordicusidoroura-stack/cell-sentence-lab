import numpy as np
import pytest

from cellsentence.splits import RDKIT_AVAILABLE, grouped_split, murcko_scaffold, scaffold_split


def test_grouped_split_keeps_groups_whole():
    groups = ["x", "x", "y", "y", "z", "z", "w", "w"]
    tr, te = grouped_split(groups, test_fraction=0.25, seed=1)
    assert set(tr).isdisjoint(set(te))
    assert len(tr) + len(te) == len(groups)
    tr_groups = {groups[i] for i in tr}
    te_groups = {groups[i] for i in te}
    assert tr_groups.isdisjoint(te_groups)


def test_grouped_split_is_deterministic():
    g = ["a"] * 5 + ["b"] * 5 + ["c"] * 5
    assert np.array_equal(grouped_split(g, seed=7)[1], grouped_split(g, seed=7)[1])


def test_empty_groups_become_singletons():
    tr, te = grouped_split(["", "", "", ""], test_fraction=0.5, seed=0)
    assert len(te) == 2 and len(tr) == 2


def test_empty_input():
    tr, te = grouped_split([])
    assert len(tr) == 0 and len(te) == 0


@pytest.mark.skipif(not RDKIT_AVAILABLE, reason="RDKit not installed")
def test_scaffold_groups_analogues_together():
    # same benzimidazole core, different decoration
    a = murcko_scaffold("Cc1nc2ccccc2[nH]1")
    b = murcko_scaffold("CCc1nc2ccccc2[nH]1")
    assert a == b and a != ""


@pytest.mark.skipif(not RDKIT_AVAILABLE, reason="RDKit not installed")
def test_scaffold_split_separates_scaffolds():
    smis = ["Cc1nc2ccccc2[nH]1", "CCc1nc2ccccc2[nH]1", "c1ccc2ncccc2c1", "Cc1ccc2ncccc2c1"]
    tr, te = scaffold_split(smis, test_fraction=0.5, seed=0)
    tr_s = {murcko_scaffold(smis[i]) for i in tr}
    te_s = {murcko_scaffold(smis[i]) for i in te}
    assert tr_s.isdisjoint(te_s)


@pytest.mark.skipif(RDKIT_AVAILABLE, reason="RDKit is installed")
def test_murcko_raises_without_rdkit():
    with pytest.raises(ImportError):
        murcko_scaffold("CCO")
