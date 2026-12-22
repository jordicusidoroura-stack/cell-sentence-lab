"""Pre-flight check: how exposed is one compound to the way it is written?

A researcher with a compound wants to know whether a cell-sentence model will
give them the same answer tomorrow, written another way. That question splits in
two, and the split decides what this module can honestly report.

**Is the model reading characters or structure?** A property of the model, not
of the compound. Only `invariance.run_battery` answers it, and it needs the
model. Nothing here substitutes for it.

**Given a model that reads characters, how far will this compound's answer
move?** A property of the compound alone, and that is what this module measures,
on a CPU, in a second, with no model loaded.

The measurement: generate many valid spellings of one molecule, confirm by
InChIKey that they are the same molecule, and compare the character overlap
*among those spellings* with the overlap *between the compound and unrelated
decoys*. If a compound's own spellings are no more alike than a different
compound is, then character similarity cannot identify that molecule at all, and
no model keying on characters can be invariant for it. That is a conclusion
about the compound, available before any GPU time is spent.

One warning this module exists to print: canonicalising every input hides the
problem rather than fixing it. Canonical forms agree by construction, so the
answers look stable, and the stability belongs to the canonicalisation algorithm
and not to the model.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .invariance import inchikey, ngram_overlap, tanimoto

# Unrelated reference compounds. They set the scale: the question is never
# "is this overlap high" but "is it higher than for a different molecule".
DECOYS: tuple[tuple[str, str], ...] = (
    ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    ("metformin", "CN(C)C(=N)NC(=N)N"),
    ("ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
)

MAX_PAIRS = 4000  # pairwise comparison is quadratic; sample beyond this


def spellings(smiles: str, n: int = 300, seed: int = 0) -> list[str]:
    """Distinct valid SMILES for one molecule, every one re-parsed and checked.

    RDKit's randomised output is not guaranteed distinct, so the result is
    deduplicated: a small or symmetric molecule simply has fewer spellings, and
    reporting that honestly matters more than padding the list.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {smiles!r}")
    target = inchikey(smiles)
    rng = random.Random(seed)
    order = list(range(mol.GetNumAtoms()))
    out: dict[str, None] = {}
    # RDKit's own doRandom draws on a global seed, which would make this report
    # irreproducible between sessions. Permuting the atoms here instead keeps
    # the whole audit a function of `seed` alone, so a number in a paper can be
    # regenerated. Writing from each atom in turn is the same walk by another
    # name, so both routes feed one deduplicated set.
    for _ in range(n * 6):
        if len(out) >= n:
            break
        rng.shuffle(order)
        s = Chem.MolToSmiles(Chem.RenumberAtoms(mol, order), canonical=False)
        # A spelling that re-parses to another molecule would silently corrupt
        # every number below, so it is rejected rather than counted.
        if s not in out and inchikey(s) == target:
            out[s] = None
    return list(out)


def _pairs(values: Sequence[str], seed: int = 0) -> list[tuple[str, str]]:
    all_pairs = [(a, b) for i, a in enumerate(values) for b in values[i + 1:]]
    if len(all_pairs) <= MAX_PAIRS:
        return all_pairs
    return random.Random(seed).sample(all_pairs, MAX_PAIRS)


@dataclass(frozen=True)
class ExposureReport:
    """What the spellings of one compound look like to a character reader."""

    name: str
    smiles: str
    inchikey: str
    n_requested: int
    within: tuple[float, ...]
    decoy: tuple[float, ...]
    canonical_vs_random: tuple[float, ...]
    all_tanimoto_one: bool

    @staticmethod
    def _med(xs: Sequence[float]) -> float:
        if not xs:
            return float("nan")
        s = sorted(xs)
        h = len(s) // 2
        return s[h] if len(s) % 2 else (s[h - 1] + s[h]) / 2

    @property
    def n_spellings(self) -> int:
        return self.n_requested

    @property
    def within_median(self) -> float:
        return self._med(self.within)

    @property
    def within_min(self) -> float:
        return min(self.within) if self.within else float("nan")

    @property
    def decoy_median(self) -> float:
        return self._med(self.decoy)

    @property
    def decoy_max(self) -> float:
        return max(self.decoy) if self.decoy else float("nan")

    @property
    def canonical_median(self) -> float:
        return self._med(self.canonical_vs_random)

    @property
    def too_short_for_ngrams(self) -> bool:
        """Is the molecule too small for 4-gram overlap to mean anything?

        A SMILES of a dozen characters holds a handful of 4-grams, so any two
        spellings share almost none and every overlap collapses to zero. The
        resulting "high exposure" is an artifact of the measure, not a property
        of the compound, and must be reported as a refusal to measure.
        """
        return len(self.smiles) < 16

    @property
    def fraction_below_decoy(self) -> float:
        """Share of this compound's own spelling pairs that look, to a
        character reader, less alike than a different drug does.

        The graded number the verdict rests on. `within_min` alone is a single
        worst case and across hundreds of spellings there is always one, so it
        separates nothing; this is how often it happens.
        """
        if not self.within or not self.decoy:
            return float("nan")
        ref = self.decoy_median
        return sum(1 for w in self.within if w <= ref) / len(self.within)

    @property
    def canonicalisation_injects_structure(self) -> bool:
        """Do canonical forms of DIFFERENT molecules overlap more than this
        compound's own random spellings typically do?"""
        if not self.canonical_vs_random or not self.within:
            return False
        return self._med(self.canonical_vs_random) > self.within_median

    @property
    def text_identifies_molecule(self) -> bool:
        """Does the worst same-molecule pair still beat every decoy?

        The strict reading, and the only one that would let a character-keyed
        model be relied on: if any two spellings of this compound are less alike
        than the compound is to something unrelated, the characters cannot tell
        them apart.
        """
        if not self.within or not self.decoy:
            return False
        return self.within_min > self.decoy_max

    @property
    def separable(self) -> bool:
        """The weak reading: same-molecule pairs are typically more alike."""
        if not self.within or not self.decoy:
            return False
        return self.within_median > self.decoy_median

    @property
    def verdict(self) -> str:
        if self.n_spellings < 2:
            return "ONE SPELLING ONLY"
        if self.too_short_for_ngrams:
            return "TOO SMALL TO MEASURE"
        f = self.fraction_below_decoy
        if self.text_identifies_molecule:
            return "LOW EXPOSURE"
        if f >= 0.25:
            return "HIGH EXPOSURE"
        if f >= 0.05:
            return "MODERATE EXPOSURE"
        return "LOW EXPOSURE"


def audit_compound(smiles: str, name: str = "query", n: int = 300,
                   decoys: Sequence[tuple[str, str]] = DECOYS,
                   seed: int = 0) -> ExposureReport:
    """Measure one compound's exposure to its own notation. No model needed."""
    from rdkit import Chem

    spel = spellings(smiles, n=n, seed=seed)
    key = inchikey(smiles)

    within = tuple(ngram_overlap(a, b) for a, b in _pairs(spel, seed))

    decoy_scores: list[float] = []
    sample = spel[:40]
    # A query that is itself in the decoy panel would score 1.000 against
    # "a different molecule" and quietly invert every verdict below.
    usable = [(dn, d) for dn, d in decoys if inchikey(d) != key]
    for _, d in usable:
        for s in sample:
            decoy_scores.append(ngram_overlap(s, d))

    # Canonicalising two spellings of ONE molecule returns the identical
    # string, so measuring that would always give 1.000 and mean nothing. The
    # question worth asking is whether canonicalisation pulls DIFFERENT
    # molecules together: if canonical forms of unrelated drugs overlap more
    # than random spellings of them do, the algorithm is injecting shared
    # structure into the text, and a character reader will appear to understand
    # chemistry that it never learned.
    canon = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    canon_scores = tuple(
        ngram_overlap(canon, Chem.MolToSmiles(Chem.MolFromSmiles(d)))
        for _, d in usable)

    # Every spelling is the same molecule, so structural similarity must be 1.
    # If it is not, the spelling generator is broken and nothing else holds.
    tani = all(abs(tanimoto(smiles, s) - 1.0) < 1e-9 for s in sample)

    return ExposureReport(name=name, smiles=smiles, inchikey=key,
                          n_requested=len(spel), within=within,
                          decoy=tuple(decoy_scores),
                          canonical_vs_random=canon_scores,
                          all_tanimoto_one=tani)


def format_exposure(r: ExposureReport) -> str:
    """The report a researcher reads before spending any GPU time."""
    pct = r.fraction_below_decoy * 100
    L = [
        f"compound           : {r.name}",
        f"SMILES             : {r.smiles}",
        f"InChIKey           : {r.inchikey}",
        f"distinct spellings : {r.n_spellings}",
        f"same molecule?     : {'yes, Tanimoto 1.000 throughout' if r.all_tanimoto_one else 'NO -- generator is broken, stop here'}",
    ]
    if r.verdict == "TOO SMALL TO MEASURE":
        return "\n".join(L + [
            "",
            "VERDICT: TOO SMALL TO MEASURE",
            "",
            f"  This SMILES is {len(r.smiles)} characters. Four-gram overlap needs more text than",
            "  that to carry any signal: almost every pair scores zero, and a verdict",
            "  built on it would describe the measure rather than the compound. Nothing",
            "  is reported. For a molecule this small, compare the model's outputs",
            "  directly across spellings instead -- there are few enough to enumerate.",
        ])
    L += [
        "",
        "character 4-gram overlap",
        f"  among its own spellings   median {r.within_median:.3f}   worst {r.within_min:.3f}",
        f"  against unrelated decoys  median {r.decoy_median:.3f}   best  {r.decoy_max:.3f}",
        "",
        f"  {pct:.1f}% of its own spelling pairs are no more alike than a TYPICAL unrelated drug",
        "",
        f"VERDICT: {r.verdict}",
        "",
    ]
    if r.verdict == "HIGH EXPOSURE":
        L += [
            f"  More than a quarter of the ways of writing this compound ({pct:.1f}%) look, to a",
            "  character reader, no closer to each other than to an unrelated drug. At the",
            "  character level there is little here to recognise, so a model keying on",
            "  characters cannot be invariant for this compound. That conclusion needs no",
            "  GPU, and it is the one direction this check can settle.",
        ]
    elif r.verdict == "MODERATE EXPOSURE":
        L += [
            f"  {pct:.1f}% of spelling pairs fall to decoy level. Most ways of writing this",
            "  compound are mutually recognisable at the character level, a minority are",
            "  not. Fix one spelling and record it alongside your results.",
        ]
    else:
        L += [
            f"  Only {pct:.1f}% of spelling pairs fall to decoy level: the typical pair ({r.within_median:.3f})",
            f"  stands well above a typical decoy ({r.decoy_median:.3f}), though the worst pair ({r.within_min:.3f})",
            f"  still sits below the closest decoy ({r.decoy_max:.3f}).",
        ]
    L += [
        "",
        "  READ THIS BEFORE USING THE VERDICT. This check measures the compound, not",
        "  the model. It can tell you that a character reader COULD NOT identify your",
        "  molecule rewritten; it cannot tell you that one WILL. The two are not",
        "  symmetric, and the gap is not hypothetical: panobinostat scores LOW EXPOSURE",
        "  here, and in this repository's own CellGemma run the rewritten panobinostat",
        "  scored 0.026 against a noise floor of 0.429 -- the model failed on a compound",
        "  this check calls safe. So HIGH EXPOSURE is a reason not to bother with the",
        "  GPU. LOW EXPOSURE is not a clearance. Only the battery in notebook 17,",
        "  against the model you mean to use, answers that.",
        "",
        "  Note on canonicalisation: canonicalising every input makes two spellings of",
        "  one molecule the identical string, so the output is stable by construction.",
        "  That stability is the algorithm's and not the model's, and reporting it as",
        "  evidence of invariance is the error this repository exists to prevent.",
    ]
    if r.canonicalisation_injects_structure:
        L += [
            "",
            "  It does more than that here: canonical forms of DIFFERENT drugs overlap",
            f"  {r.canonical_median:.3f}, above this compound's own typical spelling pair ({r.within_median:.3f}).",
            "  Canonicalisation is injecting shared structure into the text, so a model",
            "  reading characters will appear to understand chemistry it never learned.",
        ]
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m cellsentence.audit",
        description="How exposed is a compound to the way it is written?")
    p.add_argument("smiles", help="SMILES of the compound")
    p.add_argument("--name", default="query")
    p.add_argument("-n", type=int, default=300, help="spellings to attempt")
    a = p.parse_args(argv)
    print(format_exposure(audit_compound(a.smiles, name=a.name, n=a.n)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
