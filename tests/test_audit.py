"""Tests for the compound exposure check.

The failure these guard against is a verdict that sounds measured and is not:
a decoy that is secretly the query, a number built on a molecule too small to
carry 4-grams, or spellings that are quietly different molecules.
"""
from __future__ import annotations

import pytest

from cellsentence.audit import (DECOYS, ExposureReport, audit_compound,
                                format_exposure, spellings)
from cellsentence.invariance import inchikey, tanimoto

PANO = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
METFORMIN = "CN(C)C(=N)NC(=N)N"


def test_every_spelling_is_the_same_molecule():
    key = inchikey(PANO)
    spel = spellings(PANO, n=120)
    assert len(spel) > 50
    assert all(inchikey(s) == key for s in spel)
    assert all(abs(tanimoto(PANO, s) - 1.0) < 1e-9 for s in spel)


def test_spellings_are_distinct():
    spel = spellings(PANO, n=120)
    assert len(set(spel)) == len(spel)


def test_spellings_are_reproducible_under_seed():
    # A number a researcher cites must come back the same next year.
    assert spellings(PANO, n=60, seed=7) == spellings(PANO, n=60, seed=7)
    assert spellings(PANO, n=60, seed=7) != spellings(PANO, n=60, seed=8)


def test_a_decoy_that_is_the_query_is_excluded():
    # Metformin is in the default panel. Without the guard it scores 1.000
    # against "a different molecule" and inverts the verdict.
    r = audit_compound(METFORMIN, name="metformin", n=60)
    assert r.decoy_max < 1.0, "the query matched itself in the decoy panel"
    assert any(inchikey(d) == r.inchikey for _, d in DECOYS), \
        "this test is vacuous unless the query really is in the panel"


def test_small_molecules_refuse_to_report():
    r = audit_compound("CCO", name="ethanol", n=20)
    assert r.too_short_for_ngrams
    assert r.verdict == "TOO SMALL TO MEASURE"
    out = format_exposure(r)
    assert "EXPOSURE" not in out.replace("TOO SMALL TO MEASURE", "")


def test_fraction_is_a_fraction():
    r = audit_compound(PANO, n=120)
    assert 0.0 <= r.fraction_below_decoy <= 1.0


def test_verdict_follows_the_fraction():
    r = audit_compound(PANO, n=120)
    f = r.fraction_below_decoy
    expected = ("HIGH EXPOSURE" if f >= 0.25 else
                "MODERATE EXPOSURE" if f >= 0.05 else "LOW EXPOSURE")
    assert r.verdict == expected


def test_report_never_claims_more_than_it_measured():
    # The verdict is about the compound. Any wording that reads as a clearance
    # for a model is the one thing this report must not do.
    out = format_exposure(audit_compound(PANO, n=120))
    assert "LOW EXPOSURE is not a clearance" in out
    assert "measures the compound, not" in out


def test_low_exposure_prose_matches_the_printed_numbers():
    # The earlier draft said "more alike than any decoy" while printing a worst
    # pair below the best decoy: a verdict contradicting its own table.
    r = audit_compound(PANO, n=120)
    out = format_exposure(r)
    if r.verdict == "LOW EXPOSURE" and r.within_min <= r.decoy_max:
        assert "more alike than any decoy" not in out


def test_unparseable_smiles_is_rejected():
    with pytest.raises(ValueError):
        spellings("not a molecule", n=5)
