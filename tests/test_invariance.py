"""Tests for the battery, which mostly means testing that it can fail.

A battery that approves everything passes any test written by looking at its
output. So these tests fix the three outcomes it must tell apart, using the
reference models whose behaviour is known by construction.
"""
from __future__ import annotations

import pytest

from cellsentence.invariance import (  # noqa: F401
    format_report,
    PAIRS, BatteryReport, PairResult, build_prompt, character_ngrams,
    inchikey, jaccard, ngram_overlap, run_battery, tanimoto, validate_pairs,
)
from cellsentence.mocks import character_reader, constant_model, identity_reader

CONTEXT = "Control cell: ACTB TUBB GAPDH EEF1A1 MYC"


# --- the table's ground truth is checked, not asserted ---------------------

def test_the_pair_table_agrees_with_rdkit():
    """A typo in a SMILES must not quietly redefine what is being tested."""
    pytest.importorskip("rdkit")
    assert validate_pairs() == []


def test_the_two_panobinostat_spellings_really_are_one_molecule():
    pytest.importorskip("rdkit")
    pair = next(p for p in PAIRS if p.label_b == "panobinostat, rewritten")
    assert inchikey(pair.smiles_a) == inchikey(pair.smiles_b)
    assert tanimoto(pair.smiles_a, pair.smiles_b) == pytest.approx(1.0)


def test_the_rewritten_spellings_share_little_text():
    """Otherwise the invariance probe would be trivially passed by a text model."""
    for pair in PAIRS:
        if pair.probe == "invariance":
            assert ngram_overlap(pair.smiles_a, pair.smiles_b) < 0.5, pair.label_b


def test_the_acid_analogue_is_a_different_molecule_that_looks_the_same():
    """The probe only works if text overlap is high and chemistry differs."""
    pytest.importorskip("rdkit")
    pair = next(p for p in PAIRS if p.label_b == "its carboxylic acid")
    assert inchikey(pair.smiles_a) != inchikey(pair.smiles_b)
    assert ngram_overlap(pair.smiles_a, pair.smiles_b) > 0.6


# --- the three outcomes ----------------------------------------------------

def test_a_model_that_reads_identity_passes():
    pytest.importorskip("rdkit")
    r = run_battery(identity_reader, context=CONTEXT)
    assert r.is_invariant
    assert r.discriminates
    assert r.usable_downstream
    assert r.verdict.startswith("PASSES")


def test_a_model_that_reads_characters_fails_invariance():
    """The failure CellGemma showed on a T4, reproduced by construction."""
    pytest.importorskip("rdkit")
    r = run_battery(character_reader, context=CONTEXT)
    assert not r.is_invariant
    assert r.discriminates, "it does distinguish molecules -- just for the wrong reason"
    assert r.reads_characters
    assert not r.usable_downstream
    assert "READS CHARACTERS" in r.verdict


def test_a_model_that_says_one_thing_fails_discrimination():
    """This is why invariance alone proves nothing."""
    pytest.importorskip("rdkit")
    r = run_battery(constant_model, context=CONTEXT)
    assert r.is_invariant, "it is perfectly invariant"
    assert not r.discriminates
    assert not r.usable_downstream
    assert "SAYS ONE THING" in r.verdict


def test_the_verdict_is_computed_and_not_stored():
    """Lesson 2: a verdict written by the step that decides it cannot be wrong."""
    r = BatteryReport()
    assert not hasattr(r, "_verdict")
    assert isinstance(type(r).verdict, property)
    assert isinstance(type(r).is_invariant, property)


# --- the floor -------------------------------------------------------------

def test_without_a_floor_nothing_is_interpretable():
    pairs = tuple(p for p in PAIRS if p.probe != "floor")
    r = run_battery(identity_reader, context=CONTEXT, pairs=pairs)
    import math
    assert math.isnan(r.floor)
    assert any("floor" in n for n in r.notes)
    assert not r.is_invariant, "no floor means no bar to clear"


def test_the_floor_pair_differs_only_in_the_concentration_text():
    pair = next(p for p in PAIRS if p.probe == "floor")
    assert pair.smiles_a == pair.smiles_b
    assert pair.name_a == pair.name_b
    a = build_prompt(name=pair.name_a, smiles=pair.smiles_a,
                     concentration="0.5", context=CONTEXT)
    b = build_prompt(name=pair.name_b, smiles=pair.smiles_b,
                     concentration="0.50", context=CONTEXT)
    assert a != b
    assert a.replace("0.5 uM", "X") == b.replace("0.50 uM", "X")


# --- the pieces ------------------------------------------------------------

def test_jaccard_edges():
    assert jaccard([], []) == 1.0
    assert jaccard(["A"], ["A"]) == 1.0
    assert jaccard(["A"], ["B"]) == 0.0
    assert jaccard(["A", "B"], ["B", "C"]) == pytest.approx(1 / 3)
    assert jaccard(["A", "B", "C"], ["A", "Z"], k=1) == 1.0


def test_ngram_overlap_is_about_text_not_molecules():
    assert ngram_overlap("abcdef", "abcdef") == 1.0
    assert ngram_overlap("abcdef", "zzzzzz") == 0.0
    assert len(character_ngrams("abcde", 4)) == 2


def test_a_battery_run_records_both_confounds_for_every_pair():
    pytest.importorskip("rdkit")
    r = run_battery(identity_reader, context=CONTEXT)
    assert len(r.results) == len(PAIRS)
    for res in r.results:
        assert isinstance(res, PairResult)
        assert 0.0 <= res.ngram_overlap <= 1.0
        assert res.tanimoto is not None and 0.0 <= res.tanimoto <= 1.0


def test_same_molecule_is_taken_from_rdkit_not_from_the_table():
    pytest.importorskip("rdkit")
    r = run_battery(identity_reader, context=CONTEXT)
    for res in r.results:
        assert res.same_molecule == (inchikey(res.pair.smiles_a)
                                     == inchikey(res.pair.smiles_b))


# --- the positive control: models that read the graph ----------------------

def test_graph_models_pass_the_battery():
    """Until now the battery had only ever failed things.

    A test that has only failed is not obviously a test: it could be failing
    everything. These two pass, for reasons that can be stated before running
    them rather than discovered afterwards.
    """
    pytest.importorskip("rdkit")
    from cellsentence.graph import fingerprint_reader, gnn_reader

    for model in (fingerprint_reader, gnn_reader):
        r = run_battery(model, context=CONTEXT)
        assert r.is_invariant, model.__name__
        assert r.discriminates, model.__name__
        assert r.usable_downstream, model.__name__
        assert not r.reads_characters, model.__name__
        assert r.verdict.startswith("PASSES"), model.__name__


@pytest.mark.parametrize("smiles", [
    "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
    "CC(=O)Oc1ccccc1C(=O)O",
])
def test_graph_models_give_one_answer_for_one_molecule(smiles):
    """Across many valid spellings, the ranking must not move at all."""
    pytest.importorskip("rdkit")
    from rdkit import Chem, RDLogger

    from cellsentence.graph import fingerprint_reader, gnn_reader

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    spellings = [Chem.MolToSmiles(mol, canonical=False, doRandom=True)
                 for _ in range(40)]
    for model in (fingerprint_reader, gnn_reader):
        ref = list(model(build_prompt(name=None, smiles=smiles,
                                      concentration="0.5", context=CONTEXT)))
        for s in spellings:
            got = list(model(build_prompt(name=None, smiles=s,
                                          concentration="0.5", context=CONTEXT)))
            assert got == ref, f"{model.__name__} moved on a rewrite"


def test_the_sum_readout_is_invariant_despite_float_addition():
    """Permuting atoms changes the order of a sum, and floats are not associative.

    The embedding does move, by about 1e-14. The ranking built from it does
    not. This pins both halves: if the embedding ever becomes bit-identical the
    first assertion fails and tells us the test stopped being meaningful, and
    if the ranking ever moves the second catches it.
    """
    pytest.importorskip("rdkit")
    import numpy as np
    from rdkit import Chem, RDLogger

    from cellsentence.graph import gnn_reader, graph_of, readout

    RDLogger.DisableLog("rdApp.*")
    smiles = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
    mol = Chem.MolFromSmiles(smiles)
    base = readout(*graph_of(smiles))
    moved = False
    for _ in range(20):
        alt = Chem.MolToSmiles(mol, canonical=False, doRandom=True)
        emb = readout(*graph_of(alt))
        drift = float(np.max(np.abs(emb - base)))
        assert drift < 1e-9, "the readout is not invariant at all"
        moved = moved or drift > 0.0
    assert moved, "no float drift seen; this test is no longer checking anything"


def test_a_model_can_pass_and_still_know_nothing():
    """The battery's pass is necessary, not sufficient, and this proves it.

    gnn_reader has random weights and has never been trained on anything. It
    passes every probe. Anyone reading a PASSES verdict as "this model is good"
    is reading it wrong.
    """
    pytest.importorskip("rdkit")
    from cellsentence.graph import gnn_reader

    assert run_battery(gnn_reader, context=CONTEXT).usable_downstream
    assert "trained" in __import__("cellsentence.graph", fromlist=["x"]).__doc__


def test_the_identity_reader_does_not_read_chemistry_and_is_not_named_as_if_it_did():
    """It recognizes the passport, not the face, and the name has to say so.

    Hashing an InChIKey gives two different molecules unrelated answers however
    close they are chemically. Over the pairs here it orders them *backwards*
    against Morgan similarity. It is the weakest thing that should pass the
    battery, and calling it a molecule reader invited the opposite reading.
    """
    pytest.importorskip("rdkit")
    import cellsentence.mocks as m

    assert not hasattr(m, "molecule_reader"), (
        "that name claimed chemistry; this model only knows identity"
    )
    r = run_battery(identity_reader, context=CONTEXT)
    pairs = [(x.tanimoto, x.similarity) for x in r.results
             if x.probe in ("discrimination", "confound")]
    nearest_chemically = max(pairs, key=lambda p: p[0])
    assert nearest_chemically != max(pairs, key=lambda p: p[1]), (
        "the identity reader must NOT rank the chemically nearest pair highest; "
        "if it does it has become a chemistry model and graph.py is redundant"
    )


def test_discrimination_order_cannot_separate_text_from_chemistry_here():
    """Why the invariance probe is the decisive one, measured rather than argued.

    Over this pair set, text overlap and Morgan similarity happen to agree, so
    the character reader orders the pairs just as well as the graph models do
    (r ~ 0.998 against Morgan). Nothing in the discrimination scores tells them
    apart. Only the rewrite does.
    """
    pytest.importorskip("rdkit")
    import numpy as np

    from cellsentence.graph import gnn_reader

    def order_corr(model):
        r = run_battery(model, context=CONTEXT)
        sub = [x for x in r.results if x.probe in ("discrimination", "confound")]
        return float(np.corrcoef([x.tanimoto for x in sub],
                                 [x.similarity for x in sub])[0, 1])

    assert order_corr(character_reader) > 0.9, "the confound is doing its job"
    assert order_corr(gnn_reader) > 0.7
    assert not run_battery(character_reader, context=CONTEXT).is_invariant
    assert run_battery(gnn_reader, context=CONTEXT).is_invariant


def test_a_degenerate_floor_is_flagged_in_the_report():
    """A verdict that rests on a weak bar must say so where the verdict is.

    A model that ignores the prompt's text answers the floor pair identically,
    so the floor is 1.0 and `discriminates` collapses to "not exactly
    identical". That caveat belongs next to the verdict, not only in the
    lessons file where nobody reading output will see it.
    """
    pytest.importorskip("rdkit")
    from cellsentence.graph import gnn_reader

    r = run_battery(gnn_reader, context=CONTEXT)
    assert r.floor_is_degenerate
    assert r.discriminates
    assert 0.0 < r.closest_different_pair < 1.0
    assert "CAVEAT" in format_report(r)
    assert f"{r.closest_different_pair:.3f}" in format_report(r)


def test_a_real_floor_is_not_flagged():
    """With a model that does react to the text, the floor is a real scale."""
    pytest.importorskip("rdkit")

    def twitchy(prompt, n=200):
        # Reacts to the whole prompt, text included, as CellGemma did.
        return character_reader(prompt + prompt.count("0") * " ", n)

    r = run_battery(twitchy, context=CONTEXT)
    if r.floor < 1.0:
        assert not r.floor_is_degenerate
        assert "CAVEAT" not in format_report(r)
