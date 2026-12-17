"""Tests for the battery, which mostly means testing that it can fail.

A battery that approves everything passes any test written by looking at its
output. So these tests fix the three outcomes it must tell apart, using the
reference models whose behaviour is known by construction.
"""
from __future__ import annotations

import pytest

from cellsentence.invariance import (
    PAIRS, BatteryReport, PairResult, build_prompt, character_ngrams,
    inchikey, jaccard, ngram_overlap, run_battery, tanimoto, validate_pairs,
)
from cellsentence.mocks import character_reader, constant_model, molecule_reader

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

def test_a_model_that_reads_molecules_passes():
    pytest.importorskip("rdkit")
    r = run_battery(molecule_reader, context=CONTEXT)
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
    r = run_battery(molecule_reader, context=CONTEXT, pairs=pairs)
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
    r = run_battery(molecule_reader, context=CONTEXT)
    assert len(r.results) == len(PAIRS)
    for res in r.results:
        assert isinstance(res, PairResult)
        assert 0.0 <= res.ngram_overlap <= 1.0
        assert res.tanimoto is not None and 0.0 <= res.tanimoto <= 1.0


def test_same_molecule_is_taken_from_rdkit_not_from_the_table():
    pytest.importorskip("rdkit")
    r = run_battery(molecule_reader, context=CONTEXT)
    for res in r.results:
        assert res.same_molecule == (inchikey(res.pair.smiles_a)
                                     == inchikey(res.pair.smiles_b))
