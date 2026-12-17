"""The ablation design, checked without loading any weights.

``CellGemmaRunner.__init__`` downloads 16 GB, so these tests build an instance
with ``__new__`` and call the prompt-building methods unbound. Nothing here
touches a GPU or the network.
"""

import numpy as np
import pytest

from cellsentence.cellgemma import (ABLATION_ARMS, DECOY_SMILES, STRUCTURE_VS_PHARMACOLOGY,
                                    CellGemmaRunner)




def test_ablation_has_a_noise_floor_arm():
    """Without a null arm the ablation cannot be read.

    On a Colab T4 the three original arms scored Jaccard 0.013-0.039 against
    the true arm, which reads as a large chemistry effect. Greedy decoding
    diverges that much for a cosmetic prompt change too, so the comparison was
    meaningless until a semantically identical arm set the floor.
    """
    keys = {arm.key for arm in ABLATION_ARMS}
    assert "null" in keys, "the ablation needs a noise-floor arm"
    assert "name_only" in keys, "name and structure must be separable"


def test_null_arm_is_semantically_identical_to_true():
    """Same molecule, same name, same concentration: only the spelling differs."""
    runner = CellGemmaRunner.__new__(CellGemmaRunner)  # no weights needed
    rng = np.random.default_rng(0)
    genes = np.array([f"GENE{i:03d}" for i in range(50)], dtype=object)
    expr = rng.gamma(2.0, 1.5, size=50)
    prompts = CellGemmaRunner.ablation_prompts(
        runner,
        drug_name="Panobinostat",
        smiles="CCO",
        concentration_um=0.5,
        control_expression=expr,
        mean_global_expression=expr,
        gene_names=genes,
        top_k=20,
    )
    assert prompts["null"] != prompts["true"], "the null arm must differ textually"
    # ... but only in the concentration's formatting.
    assert prompts["null"].replace("0.50", "0.5") == prompts["true"]
    # The name-only arm keeps the real name and swaps the molecule.
    assert "Panobinostat" in prompts["name_only"]
    assert DECOY_SMILES in prompts["name_only"]
    assert "Panobinostat" not in prompts["decoy"]


def test_the_series_separates_structure_from_pharmacology():
    """A graded series only grades. This one discriminates.

    The acid analogue is structurally almost identical to panobinostat and has
    lost the pharmacophore; vorinostat is structurally remote and has kept it.
    So "reads the string" and "reads the pharmacology" predict opposite
    orderings, and the experiment can come out against one of them.
    """
    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    acid, voro, aspirin = (by_key["pharmacophore_removed"],
                           by_key["same_class_other_scaffold"],
                           by_key["unrelated"])
    assert acid.tanimoto_to_reference > voro.tanimoto_to_reference
    assert not acid.has_pharmacophore and voro.has_pharmacophore
    # Vorinostat must be nearly as structurally remote as the unrelated floor,
    # or the two hypotheses stop making opposite predictions.
    assert voro.tanimoto_to_reference - aspirin.tanimoto_to_reference < 0.10


def test_every_series_smiles_parses_and_matches_its_recorded_chemistry():
    rdkit = pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator, DataStructs

    hydroxamic = Chem.MolFromSmarts("[CX3](=O)[NX3][OX2H1]")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = {}
    for c in STRUCTURE_VS_PHARMACOLOGY:
        m = Chem.MolFromSmiles(c.smiles)
        assert m is not None, f"{c.key}: SMILES does not parse"
        assert bool(m.HasSubstructMatch(hydroxamic)) == c.has_pharmacophore, c.key
        mols[c.key] = m
    ref = gen.GetFingerprint(mols["reference"])
    for c in STRUCTURE_VS_PHARMACOLOGY:
        t = DataStructs.TanimotoSimilarity(ref, gen.GetFingerprint(mols[c.key]))
        assert abs(t - c.tanimoto_to_reference) < 0.005, f"{c.key}: {t:.3f}"


def test_the_acid_analogue_is_a_matched_pair_with_the_reference():
    """It must differ from panobinostat only at the zinc-binding group."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    ref = Chem.MolFromSmiles(by_key["reference"].smiles)
    acid = Chem.MolFromSmiles(by_key["pharmacophore_removed"].smiles)
    assert ref.GetNumHeavyAtoms() - acid.GetNumHeavyAtoms() == 1
    indole = Chem.MolFromSmarts("c1cc2[nH]ccc2cc1")
    assert acid.HasSubstructMatch(indole), "the scaffold must survive the edit"
    # Assert the CIP label, not RDKit's internal stereo enum: that enum is
    # spelled STEREOE in some versions and STEREOTRANS in others, and only the
    # CIP label is a statement about the molecule.
    from rdkit.Chem import rdCIPLabeler
    for m in (ref, acid):
        rdCIPLabeler.AssignCIPLabels(m)
    labels = [b.GetPropsAsDict().get("_CIPCode") for b in acid.GetBonds()
              if b.HasProp("_CIPCode")]
    assert labels == ["E"], f"the E-alkene must survive the edit, got {labels}"
    assert labels == [b.GetPropsAsDict().get("_CIPCode") for b in ref.GetBonds()
                      if b.HasProp("_CIPCode")], "and match the reference"


def test_the_rewritten_arm_is_literally_the_same_molecule():
    """The control that settles the question, checked by InChIKey.

    If this arm is not byte-for-byte the same compound as the reference, the
    whole experiment is uninterpretable, because a difference in the output
    could then be a difference in the molecule.
    """
    pytest.importorskip("rdkit")
    from rdkit import Chem
    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    ref = Chem.MolFromSmiles(by_key["reference"].smiles)
    alt = Chem.MolFromSmiles(by_key["same_molecule_rewritten"].smiles)
    assert alt is not None, "the rewritten SMILES must parse"
    assert Chem.MolToInchiKey(alt) == Chem.MolToInchiKey(ref) == "FPOHNWQLNRZRFC-ZHACJKMWSA-N"
    assert by_key["same_molecule_rewritten"].smiles != by_key["reference"].smiles


def test_both_rewritten_arms_sit_below_the_unrelated_floor_as_text():
    """Identical chemistry, and a string more different than the control's.

    What a rewritten arm must satisfy is not "least similar of all" -- there
    are two of them now, and they compete -- but "less similar than aspirin".
    Aspirin is the arm whose score means 'unrelated compound'. A rewrite that
    is textually further from the reference than aspirin is cannot have earned
    a high score from character overlap, which is the whole point of it.
    """
    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    floor = by_key["unrelated"].text_overlap_to_reference
    for key in ("same_molecule_rewritten", "same_class_no_shared_fragment"):
        assert by_key[key].text_overlap_to_reference < floor, key


def test_text_overlap_cannot_explain_a_vorinostat_aspirin_gap():
    """Pinned because it changed the reading of the first run.

    Vorinostat and aspirin are within 0.01 of each other in character overlap,
    so the six-fold gap measured between them on a T4 is not string similarity.
    A reparameterization that separates them textually would destroy that
    argument, and should fail here rather than pass quietly.
    """
    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    gap = abs(by_key["same_class_other_scaffold"].text_overlap_to_reference
              - by_key["unrelated"].text_overlap_to_reference)
    assert gap < 0.02, f"text overlap gap {gap:.3f} is too large to ignore"


def test_recorded_text_overlaps_match_the_smiles():
    """Recompute the confound from the strings themselves."""
    def overlap(a, b):
        A = {a[i:i + 4] for i in range(len(a) - 3)}
        B = {b[i:i + 4] for i in range(len(b) - 3)}
        return len(A & B) / len(A | B)

    ref = STRUCTURE_VS_PHARMACOLOGY[0].smiles
    for c in STRUCTURE_VS_PHARMACOLOGY:
        got = overlap(c.smiles, ref)
        assert abs(got - c.text_overlap_to_reference) < 0.005, f"{c.key}: {got:.3f}"


def test_the_vorinostat_pair_isolates_one_four_gram():
    """The two vorinostat arms are the same molecule, one 4-gram apart.

    `=O)N` is a hydroxamic acid in panobinostat and an anilide in vorinostat:
    the same four characters standing for different chemistry. The pair tests
    whether that coincidence carried the whole vorinostat-aspirin gap.
    """
    pytest.importorskip("rdkit")
    from rdkit import Chem
    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    a, b = by_key["same_class_other_scaffold"], by_key["same_class_no_shared_fragment"]
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(a.smiles)) == \
           Chem.MolToInchiKey(Chem.MolFromSmiles(b.smiles))
    assert a.tanimoto_to_reference == b.tanimoto_to_reference
    assert "=O)N" in a.smiles and "=O)N" not in b.smiles


def test_the_rewritten_vorinostat_shares_only_what_aspirin_shares():
    """Otherwise the arm does not isolate the fragment it was built to isolate."""
    def grams(s, n=4):
        return {s[i:i + n] for i in range(len(s) - n + 1)}

    by_key = {c.key: c for c in STRUCTURE_VS_PHARMACOLOGY}
    ref = grams(by_key["reference"].smiles)
    assert ref & grams(by_key["same_class_no_shared_fragment"].smiles) == \
           ref & grams(by_key["unrelated"].smiles)
