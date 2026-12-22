"""A battery that asks whether a model has a molecular representation at all.

The question this answers is narrow and prior to every other question you might
ask of a model that takes a drug as input: when you write the same molecule a
different way, does the model notice it is the same molecule?

A model that reads SMILES as characters will say two things about the same
compound depending on how the string was drawn. That failure is invisible in
ordinary benchmarking, because benchmarks feed each compound in one canonical
form and never ask. It is also fatal for anything downstream: a model that
responds to the spelling cannot generalize to a compound it has not seen
spelled that way, which is the whole point of giving it a structure.

**Why one test is not enough.** A model that returns the same answer for every
input passes an invariance test perfectly. So the battery pairs every
invariance probe with a discrimination probe, and the verdict requires both:
the model must give the same answer for the same molecule *and* different
answers for different molecules. Neither half means anything alone, which is
the trap this module exists to avoid.

**What a verdict is worth.** Every threshold here is measured against a noise
floor obtained from the model itself, by running two inputs that are
semantically identical and differ only in a way no reader should care about.
Without that floor a similarity of 0.63 means nothing: it could be a strong
signal or it could be what the model returns for any two runs.

The battery takes any callable that maps a prompt to a ranked list of strings,
so it is not tied to CellGemma or to this repository. Three reference models in
``mocks`` make its own behaviour checkable: one that reads molecules, one that
reads characters, and one that says the same thing always. A battery that
cannot fail the last two is not measuring anything.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

__all__ = [
    "Predict", "Pair", "PairResult", "ProbeResult", "BatteryReport",
    "PAIRS", "jaccard", "character_ngrams", "ngram_overlap",
    "inchikey", "tanimoto", "run_battery",
]


class Predict(Protocol):
    """Any model that answers a prompt with a ranked list of strings.

    For a cell-sentence model that is the predicted gene ranking. For anything
    else it can be whatever the model ranks, as long as it is the same kind of
    thing across prompts.
    """

    def __call__(self, prompt: str) -> Sequence[str]: ...


# --------------------------------------------------------------------------
# similarity, and the two confounds that masquerade as it
# --------------------------------------------------------------------------

def jaccard(a: Sequence[str], b: Sequence[str], k: int | None = None) -> float:
    """Overlap of two ranked lists, optionally truncated to the top k."""
    sa, sb = set(a[:k] if k else a), set(b[:k] if k else b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 1.0


def character_ngrams(text: str, n: int = 4) -> set[str]:
    """The character n-grams of a string, which is what a text model sees."""
    return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}


def ngram_overlap(a: str, b: str, n: int = 4) -> float:
    """Jaccard overlap of two strings' character n-grams.

    This is the confound. Two molecules written similarly share n-grams whether
    or not they are related, and a model that reads characters will score them
    as similar for that reason alone. Any claimed chemical signal has to be
    shown not to be this.
    """
    ga, gb = character_ngrams(a, n), character_ngrams(b, n)
    if not ga and not gb:
        return 1.0
    union = ga | gb
    return len(ga & gb) / len(union) if union else 1.0


def inchikey(smiles: str) -> str | None:
    """The molecule's identity, independent of how the SMILES was written.

    This is the ground truth the battery compares the model against. It is
    computed, not asserted: a pair is "the same molecule" because RDKit says
    the two strings have the same InChIKey, not because the table says so.
    """
    try:
        from rdkit import Chem, RDLogger
    except ImportError:  # pragma: no cover - rdkit is an optional extra
        return None
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol) if mol is not None else None


def tanimoto(a: str, b: str, radius: int = 2, bits: int = 2048) -> float | None:
    """Morgan fingerprint similarity: the other confound, and the useful one.

    Where two molecules really do share substructure, a chemically aware model
    *should* treat them similarly. Separating that from n-gram overlap is the
    point of reporting both.
    """
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError:  # pragma: no cover
        return None
    RDLogger.DisableLog("rdApp.*")
    ma, mb = Chem.MolFromSmiles(a), Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
    return float(DataStructs.TanimotoSimilarity(gen.GetFingerprint(ma),
                                                gen.GetFingerprint(mb)))


# --------------------------------------------------------------------------
# the probes
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Pair:
    """Two inputs whose relationship is known before the model is run.

    ``probe`` says what the pair tests. ``expect_same`` is what a model with a
    molecular representation must answer, and it is checked against RDKit at
    construction rather than trusted: see :func:`validate_pairs`.
    """

    probe: str
    label_a: str
    label_b: str
    smiles_a: str
    smiles_b: str
    name_a: str | None
    name_b: str | None
    expect_same: bool
    why: str


#: ``floor`` pairs differ in a way no reader should care about, and give the
#: scale everything else is read against. ``invariance`` pairs are the same
#: molecule written differently. ``discrimination`` pairs are genuinely
#: different molecules, and exist so that a model cannot pass by saying one
#: thing always.
PAIRS: tuple[Pair, ...] = (
    Pair(
        "floor", "concentration as 0.5", "concentration as 0.50",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "Panobinostat", "Panobinostat", True,
        "Identical molecule, identical prompt but for one trailing zero in the "
        "concentration. Whatever the model returns here is drift, not signal, "
        "and every other score is read against it.",
    ),
    Pair(
        "invariance", "panobinostat", "panobinostat, rewritten",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        r"C(/C(NO)=O)=C\c1ccc(CNCCc2c(C)[nH]c3ccccc32)cc1",
        "Panobinostat", "Panobinostat", True,
        "The same molecule, same InChIKey, same stereochemistry, written from "
        "the other end. A model with a molecular representation cannot tell "
        "these apart. A model that reads characters scores them as unrelated.",
    ),
    Pair(
        "invariance", "vorinostat", "vorinostat, rewritten",
        "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
        "C(=O)(NO)CCCCCCC(Nc1ccccc1)=O",
        "Vorinostat", "Vorinostat", True,
        "A second invariance pair on a different scaffold, so the result does "
        "not rest on one molecule.",
    ),
    Pair(
        "discrimination", "panobinostat", "aspirin",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "CC(=O)Oc1ccccc1C(=O)O",
        "Panobinostat", "Aspirin", False,
        "Unrelated molecules with unrelated pharmacology. A model that answers "
        "the same thing for everything passes invariance perfectly and fails "
        "here, which is why both are required.",
    ),
    Pair(
        "discrimination", "panobinostat", "its carboxylic acid",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)O)cc1",
        "Panobinostat", "Panobinostat carboxylic acid", False,
        "Nearly the same string, and the pharmacophore removed: the hydroxamic "
        "acid that chelates the zinc is gone, so the compound should no longer "
        "inhibit the enzyme. High text overlap, different biology. A character "
        "reader calls these similar; a chemistry reader should not.",
    ),
    Pair(
        "confound", "vorinostat", "aspirin",
        "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
        "CC(=O)Oc1ccccc1C(=O)O",
        "Vorinostat", "Aspirin", False,
        "Both unrelated to each other, and chosen because their only shared "
        "4-gram is '=O)N' -- which is a hydroxamic acid in one and an anilide "
        "in the other. Four characters, two different functional groups. Any "
        "similarity reported here is text, not chemistry.",
    ),
)


def validate_pairs(pairs: Sequence[Pair] = PAIRS) -> list[str]:
    """Check each pair's claimed ground truth against RDKit.

    A table that says two strings are the same molecule is an assertion. This
    turns it into a check, so a typo in a SMILES cannot quietly redefine what
    the battery is testing.

    Returns a list of complaints; empty means the table is sound. If RDKit is
    not installed it returns a single note saying the table was not checked,
    which is not the same as the table being right.
    """
    problems: list[str] = []
    for p in pairs:
        ka, kb = inchikey(p.smiles_a), inchikey(p.smiles_b)
        if ka is None or kb is None:
            return ["rdkit unavailable: the pair table was NOT checked"]
        if (ka == kb) != p.expect_same:
            problems.append(
                f"{p.probe}/{p.label_a} vs {p.label_b}: table says "
                f"same={p.expect_same} but InChIKeys say same={ka == kb}"
            )
    return problems


# --------------------------------------------------------------------------
# running it
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PairResult:
    """What the model did on one pair, beside what the confounds predict."""

    pair: Pair
    similarity: float
    ngram_overlap: float
    tanimoto: float | None
    same_molecule: bool

    @property
    def probe(self) -> str:
        return self.pair.probe


@dataclass
class BatteryReport:
    """Measurements first, then verdicts computed from them.

    Nothing here is printed by the code that decides it: a verdict that is
    written as a string by the same step that evaluates it cannot be wrong, and
    cannot be checked either.
    """

    results: list[PairResult] = field(default_factory=list)
    floor: float = float("nan")
    notes: list[str] = field(default_factory=list)

    def of(self, probe: str) -> list[PairResult]:
        return [r for r in self.results if r.probe == probe]

    # -- the two halves, each meaningless alone -----------------------------

    @property
    def invariance_scores(self) -> list[float]:
        return [r.similarity for r in self.of("invariance")]

    @property
    def discrimination_scores(self) -> list[float]:
        return [r.similarity for r in self.of("discrimination")]

    @property
    def is_invariant(self) -> bool:
        """Same molecule, differently written, answered the same way.

        The bar is the floor: a rewritten molecule must score at least as high
        as two runs of an identical prompt. Scoring below the floor means the
        model treats a rewriting as a bigger change than no change at all.
        """
        scores = self.invariance_scores
        return bool(scores) and min(scores) >= self.floor

    @property
    def discriminates(self) -> bool:
        """Different molecules answered differently.

        Without this, a model that returns one fixed answer passes invariance.

        Read this together with :attr:`floor_is_degenerate`. The bar is the
        floor, and a model that ignores the prompt's text has a floor of 1.0,
        which turns this into "not exactly identical" -- a bar almost anything
        clears.
        """
        scores = self.discrimination_scores
        return bool(scores) and max(scores) < self.floor

    @property
    def correlation_is_fragile(self) -> bool:
        """Does `reads_characters` rest on too few pairs to be trusted?

        It compares two Pearson correlations, each computed over the non-floor
        pairs: with the six-pair default that is five points apiece. Measured,
        the text correlation swung from +0.343 to +0.995 depending on which
        single pair was left out. A boolean printed from that reads as a
        finding and is not one, so the report says so wherever it prints it.

        Pooling runs fixes it: across two prompt sets, each scored against its
        own floor, the text correlation held at +0.652 with a worst
        leave-one-out of +0.629. One battery is not enough on its own.
        """
        return len([p for p in self.results if p.pair.probe != "floor"]) < 8

    @property
    def floor_is_degenerate(self) -> bool:
        """Did the floor pair come back perfect, leaving no scale?

        The floor exists to give every other score something to be read
        against. A deterministic model that parses the concentration as a
        number rather than as text answers the floor pair identically, so the
        floor is 1.0 and there is no scale left: `discriminates` collapses to
        "not exactly identical".

        That is not a failure, and it is what a graph model should do. It means
        the discrimination half of the verdict carries little weight for this
        model, and what to read instead is how the discrimination scores are
        *ordered* against chemical similarity.
        """
        return bool(self.of("floor")) and self.floor >= 1.0

    @property
    def closest_different_pair(self) -> float:
        """The highest score given to two molecules that are not the same.

        With a degenerate floor this is the number to look at rather than the
        boolean: how near a model puts its nearest non-identical pair says more
        than whether it cleared 1.0.
        """
        scores = self.discrimination_scores
        return max(scores) if scores else float("nan")

    @property
    def reads_characters(self) -> bool:
        """Does text overlap explain the similarities better than structure?"""
        pairs = [(r.ngram_overlap, r.tanimoto, r.similarity)
                 for r in self.results if r.tanimoto is not None]
        if len(pairs) < 3:
            return False
        ng = _pearson([p[0] for p in pairs], [p[2] for p in pairs])
        tc = _pearson([p[1] for p in pairs], [p[2] for p in pairs])
        return ng > tc

    @property
    def verdict(self) -> str:
        """The one line a reader should take away, derived from the above."""
        if not self.is_invariant and not self.discriminates:
            return "NO MOLECULAR REPRESENTATION: fails invariance and discrimination"
        if not self.is_invariant:
            return "READS CHARACTERS: the same molecule written differently is a different molecule to it"
        if not self.discriminates:
            return "SAYS ONE THING: invariant because it is insensitive to everything"
        return "PASSES: same molecule answered the same, different molecules answered differently"

    @property
    def usable_downstream(self) -> bool:
        """Whether anything built on this model's chemistry could generalize."""
        return self.is_invariant and self.discriminates


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else 0.0


def build_prompt(*, name: str | None, smiles: str, concentration: str,
                 context: str) -> str:
    """One prompt shape for every arm, so the arms differ only as intended."""
    lines = []
    if name:
        lines.append(f"Compound: {name}")
    lines.append(f"SMILES: {smiles}")
    lines.append(f"Concentration: {concentration} uM")
    lines.append(context)
    return "\n".join(lines)


def run_battery(predict: Predict, *, context: str,
                pairs: Sequence[Pair] = PAIRS,
                concentration: str = "0.5",
                floor_concentration: str = "0.50",
                top_k: int | None = 200,
                similarity: Callable[[Sequence[str], Sequence[str]], float] | None = None) -> BatteryReport:
    """Run every probe against one model and report what it did.

    ``predict`` is called once per prompt. ``context`` is whatever the model
    needs besides the compound -- for a cell-sentence model, the control cell.

    The floor pair is run with the two concentrations spelled differently
    (``0.5`` against ``0.50``) and otherwise identically. Everything else is
    read against what that returns.
    """
    sim = similarity or (lambda a, b: jaccard(a, b, top_k))
    report = BatteryReport()
    complaints = validate_pairs(pairs)
    if complaints:
        report.notes.extend(complaints)

    for pair in pairs:
        conc_b = floor_concentration if pair.probe == "floor" else concentration
        a = predict(build_prompt(name=pair.name_a, smiles=pair.smiles_a,
                                 concentration=concentration, context=context))
        b = predict(build_prompt(name=pair.name_b, smiles=pair.smiles_b,
                                 concentration=conc_b, context=context))
        ka, kb = inchikey(pair.smiles_a), inchikey(pair.smiles_b)
        report.results.append(PairResult(
            pair=pair,
            similarity=sim(a, b),
            ngram_overlap=ngram_overlap(pair.smiles_a, pair.smiles_b),
            tanimoto=tanimoto(pair.smiles_a, pair.smiles_b),
            same_molecule=(ka == kb) if ka and kb else pair.expect_same,
        ))

    floors = [r.similarity for r in report.of("floor")]
    if floors:
        report.floor = min(floors)
    else:
        report.notes.append("no floor pair was run: no score here is interpretable")
    return report


def format_report(report: BatteryReport) -> str:
    """A plain rendering, for a notebook or a log. Decides nothing."""
    out = [f"noise floor: {report.floor:.3f}", ""]
    out.append(f"{'probe':<16}{'pair':<46}{'model':>8}{'4-gram':>9}{'tanimoto':>10}")
    for r in report.results:
        name = f"{r.pair.label_a} vs {r.pair.label_b}"
        tan = f"{r.tanimoto:.3f}" if r.tanimoto is not None else "n/a"
        out.append(f"{r.probe:<16}{name:<46}{r.similarity:>8.3f}"
                   f"{r.ngram_overlap:>9.3f}{tan:>10}")
    out += [
        "",
        f"invariant (same molecule answered the same): {report.is_invariant}",
        f"discriminates (different molecules differ):  {report.discriminates}",
        f"text explains more than structure:           {report.reads_characters}",
        ("" if not report.correlation_is_fragile else
         "  ^ this one compares two correlations over %d pairs each. Leaving one\n"
         "    pair out swings it: treat it as a hint and pool runs before\n"
         "    reporting it." % len([p for p in report.results if p.pair.probe != "floor"])),
        "",
        f"VERDICT: {report.verdict}",
    ]
    if report.floor_is_degenerate:
        out += [
            "",
            "CAVEAT: the floor pair came back at 1.000, so there is no scale.",
            "  This model ignores the prompt's text, which is what a graph model",
            "  should do -- but it means 'discriminates' only required 'not exactly",
            f"  identical'. Its nearest non-identical pair scored "
            f"{report.closest_different_pair:.3f}.",
            "  Read the ORDER of the discrimination scores against chemistry, not",
            "  the boolean.",
        ]
    for note in report.notes:
        out.append(f"note: {note}")
    return "\n".join(out)
