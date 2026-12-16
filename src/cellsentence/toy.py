"""A synthetic perturbation dataset, so the lessons run with no downloads.

Real single-cell data is large and slow, which puts a day of plumbing
between a student and the first idea worth having. This module generates
data with the same shape and the same traps, in under a second, on a CPU.

What the generator builds in, deliberately:

* a large shared mean response, so the mean-shift baseline is genuinely
  strong, exactly as in real data;
* a smaller compound-specific response determined by scaffold family, so a
  model that reads chemistry *can* beat the mean, and one that reads only
  the compound name cannot generalize to a held-out scaffold;
* cell-line modulation, so unseen-cell-line splits are harder;
* count noise, so nothing is perfectly recoverable.

The signal-to-noise ratio is tunable. At the default it is more favourable
than real data: results here are an upper bound on what you would see on
Tahoe or Replogle, not an estimate of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ToyDataset", "make_toy_dataset", "make_combination_dataset", "SCAFFOLD_SMILES"]

# Six real, simple scaffolds. Chemically unremarkable on purpose: they are
# here to be grouped by RDKit, not to model any actual pharmacology.
SCAFFOLD_SMILES = {
    "benzimidazole": "c1ccc2[nH]cnc2c1",
    "quinoline": "c1ccc2ncccc2c1",
    "indole": "c1ccc2[nH]ccc2c1",
    "pyrimidine": "c1cncnc1",
    "piperazine": "C1CNCCN1",
    "naphthalene": "c1ccc2ccccc2c1",
}


@dataclass
class ToyDataset:
    """Container for a synthetic perturbation experiment."""

    gene_names: np.ndarray
    compounds: list
    smiles: list
    scaffolds: list
    cell_lines: list
    control: np.ndarray        # (n_obs, n_genes)
    perturbed: np.ndarray      # (n_obs, n_genes)
    doses: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def delta(self) -> np.ndarray:
        """Observed change from control, the quantity models predict."""
        return self.perturbed - self.control

    def __len__(self) -> int:
        return self.perturbed.shape[0]

    def summary(self) -> str:
        return (
            f"{len(self)} observations, {self.perturbed.shape[1]} genes, "
            f"{len(set(self.compounds))} compounds, "
            f"{len(set(self.scaffolds))} scaffolds, "
            f"{len(set(self.cell_lines))} cell lines"
        )


def make_toy_dataset(
    n_genes: int = 500,
    n_compounds: int = 60,
    n_cell_lines: int = 3,
    replicates: int = 4,
    shared_effect: float = 1.0,
    chemistry_effect: float = 0.6,
    cellline_effect: float = 0.3,
    noise: float = 0.35,
    seed: int = 0,
) -> ToyDataset:
    """Generate a synthetic experiment.

    Raise ``chemistry_effect`` to make chemistry easier to detect, or set it
    to 0.0 to build a world where no model can beat the mean-shift baseline
    on a held-out scaffold. Doing that deliberately, and watching your
    pipeline correctly report failure, is the single best test that your
    evaluation code is honest.
    """
    rng = np.random.default_rng(seed)

    gene_names = np.array([f"GENE{i:04d}" for i in range(n_genes)], dtype=object)
    scaffold_names = list(SCAFFOLD_SMILES)

    # Response shared by every compound: the thing the mean-shift baseline captures.
    shared = rng.normal(0.0, shared_effect, size=n_genes)
    # One response direction per scaffold family.
    per_scaffold = {s: rng.normal(0.0, chemistry_effect, size=n_genes) for s in scaffold_names}
    # Per-cell-line modulation.
    lines = [f"LINE{i}" for i in range(n_cell_lines)]
    per_line = {c: rng.normal(0.0, cellline_effect, size=n_genes) for c in lines}

    compounds, smiles, scaffolds, cell_lines = [], [], [], []
    controls, perturbeds = [], []

    for ci in range(n_compounds):
        scaf = scaffold_names[ci % len(scaffold_names)]
        name = f"CMPD{ci:03d}"
        # decorate the scaffold so molecules within a family differ but share it
        smi = SCAFFOLD_SMILES[scaf] + "C" * (1 + ci // len(scaffold_names))
        # within-family variation: analogues behave alike but not identically
        analogue = per_scaffold[scaf] + rng.normal(0.0, chemistry_effect * 0.25, size=n_genes)

        for line in lines:
            for _ in range(replicates):
                basal = rng.gamma(shape=2.0, scale=1.5, size=n_genes)
                true_delta = shared + analogue + per_line[line]
                observed = basal + true_delta + rng.normal(0.0, noise, size=n_genes)

                compounds.append(name)
                smiles.append(smi)
                scaffolds.append(scaf)
                cell_lines.append(line)
                controls.append(basal)
                perturbeds.append(np.maximum(0.0, observed))

    return ToyDataset(
        gene_names=gene_names,
        compounds=compounds,
        smiles=smiles,
        scaffolds=scaffolds,
        cell_lines=cell_lines,
        control=np.vstack(controls),
        perturbed=np.vstack(perturbeds),
        meta={
            "seed": seed,
            "shared_effect": shared_effect,
            "chemistry_effect": chemistry_effect,
            "cellline_effect": cellline_effect,
            "noise": noise,
            "note": "synthetic data; signal-to-noise is friendlier than real experiments",
        },
    )


def make_combination_dataset(
    n_genes: int = 300,
    n_singles: int = 12,
    n_combinations: int = 18,
    n_cell_lines: int = 2,
    replicates: int = 3,
    shared_effect: float = 1.0,
    chemistry_effect: float = 0.8,
    interaction: float = 0.25,
    noise: float = 0.3,
    seed: int = 0,
) -> ToyDataset:
    """Generate single and paired perturbations, for the additive baseline.

    Each combination's true effect is the sum of its two singles plus an
    interaction term scaled by ``interaction``. Set ``interaction=0`` for a
    perfectly additive world, in which the additive baseline is exactly right
    and nothing can beat it. That is the setting in which published deep models
    were found to lose to simple addition, so reproducing it is worth doing.

    ``compounds`` holds a string for a single and a 2-tuple for a combination,
    which is the form ``AdditiveBaseline`` expects.
    """
    rng = np.random.default_rng(seed)
    gene_names = np.array([f"GENE{i:04d}" for i in range(n_genes)], dtype=object)
    lines = [f"LINE{i}" for i in range(n_cell_lines)]

    shared = rng.normal(0.0, shared_effect, size=n_genes)
    single_names = [f"PERT{i:02d}" for i in range(n_singles)]
    single_effect = {s: rng.normal(0.0, chemistry_effect, size=n_genes) for s in single_names}
    per_line = {c: rng.normal(0.0, 0.25, size=n_genes) for c in lines}

    pairs = []
    while len(pairs) < n_combinations and n_singles >= 2:
        a, b = rng.choice(n_singles, size=2, replace=False)
        pair = (single_names[a], single_names[b])
        if pair not in pairs and pair[::-1] not in pairs:
            pairs.append(pair)
    interactions = {p: rng.normal(0.0, interaction, size=n_genes) for p in pairs}

    compounds, smiles, scaffolds, cell_lines, controls, perturbeds = [], [], [], [], [], []
    scaffold_names = list(SCAFFOLD_SMILES)

    conditions = [(s,) for s in single_names] + [tuple(p) for p in pairs]
    for cond in conditions:
        effect = shared + sum(single_effect[c] for c in cond)
        if len(cond) == 2:
            effect = effect + interactions[cond]
        scaf = scaffold_names[hash(cond[0]) % len(scaffold_names)]
        for line in lines:
            for _ in range(replicates):
                basal = rng.gamma(shape=2.0, scale=1.5, size=n_genes)
                observed = basal + effect + per_line[line] + rng.normal(0.0, noise, size=n_genes)
                compounds.append(cond[0] if len(cond) == 1 else cond)
                smiles.append(SCAFFOLD_SMILES[scaf])
                scaffolds.append(scaf)
                cell_lines.append(line)
                controls.append(basal)
                perturbeds.append(np.maximum(0.0, observed))

    return ToyDataset(
        gene_names=gene_names, compounds=compounds, smiles=smiles,
        scaffolds=scaffolds, cell_lines=cell_lines,
        control=np.vstack(controls), perturbed=np.vstack(perturbeds),
        meta={"seed": seed, "interaction": interaction, "n_singles": n_singles,
              "n_combinations": len(pairs),
              "note": "synthetic combinations; set interaction=0 for a perfectly additive world"},
    )
