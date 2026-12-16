r"""The toll: separating the generic cost of a drug from its specific effect.

Background, from the literature
-------------------------------
When a cell meets a xenobiotic, part of what you measure is not the drug acting
on its target. It is the cell paying to deal with the drug: detoxification,
oxidative stress, the integrated stress response.

This is well documented. In LUHMES neurons exposed to seven mechanistically
diverse toxicants, the responses were dominated by a shared ATF4/NRF2 stress
programme that the authors describe as unspecific; NRF2 targets rose with every
treatment but one (Suciu et al. 2023, https://doi.org/10.3390/antiox13010049).
In hepatocytes, ER stress and NRF2 antioxidant signalling were the two major
pathways for diclofenac and carbamazepine, as for most of about eighty
compounds tested (Fredriksson et al. 2014, https://doi.org/10.1093/toxsci/kfu072).
NRF2 itself governs a large battery of phase II conjugating enzymes and phase
III transporters, while its effect on phase I CYP genes is minimal
(Wu, Cui & Klaassen 2012, https://doi.org/10.1371/journal.pone.0039006).

The modelling consequence
-------------------------
If a large, shared, stress-driven component sits in every drug response, then
the dataset-wide mean response is not merely a statistical nuisance that models
fail to beat. It is partly a real biological programme.

That reframes the baseline problem of notebook 02. It also predicts something
testable: **chemical structure should be informative about the toll and
uninformative about the target**, because structure predicts metabolic
liability (which is what QSAR has always done) and predicts target engagement
poorly.

The second half of that prediction now has direct evidence. BioPert reports
that compound representations built from measured biological response reach a
prediction correlation of 0.79 on Tahoe-100M, about 0.34 above the next best,
while molecular fingerprints and chemical-structure embeddings "provide limited
improvements over random controls" (Kaufmann et al. 2026, preprint,
https://doi.org/10.64898/2026.09.28.755146).

What this module does
---------------------
Generates a response with the two components kept separate and labelled, so
that a metric can be computed on each. It is a simulation built to illustrate a
published pattern, not evidence for it.

    response = toll(chemistry, dose) + target(compound) + noise

The toll acts on a declared stress gene set, is shared in direction across
compounds, saturates with dose, and has a magnitude set by a chemical property.
The target acts on a few compound-specific genes and is **by construction
unpredictable from chemistry**.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TollDataset", "make_toll_dataset", "GENE_CLASSES"]

GENE_CLASSES = ("stress", "target", "other")


@dataclass
class TollDataset:
    gene_names: np.ndarray
    gene_class: np.ndarray          # one of GENE_CLASSES per gene
    compounds: list
    reactivity: np.ndarray          # the chemical property driving the toll
    dose: np.ndarray
    delta: np.ndarray               # observed response
    toll_component: np.ndarray      # ground truth, not observable in real data
    target_component: np.ndarray
    meta: dict

    def mask(self, cls: str) -> np.ndarray:
        if cls not in GENE_CLASSES:
            raise ValueError(f"unknown gene class {cls!r}; expected one of {GENE_CLASSES}")
        return self.gene_class == cls

    def summary(self) -> str:
        counts = {c: int((self.gene_class == c).sum()) for c in GENE_CLASSES}
        return (f"{self.delta.shape[0]} observations, {self.delta.shape[1]} genes "
                f"({counts}), {len(set(self.compounds))} compounds")


def make_toll_dataset(
    n_genes: int = 400,
    n_stress: int = 80,
    n_target_block: int = 80,
    n_target_per_compound: int = 8,
    n_compounds: int = 60,
    doses: tuple = (0.1, 0.3, 1.0, 3.0, 10.0),
    replicates: int = 3,
    toll_scale: float = 1.0,
    target_scale: float = 0.8,
    dose_ec50: float = 2.0,
    noise: float = 0.25,
    seed: int = 0,
) -> TollDataset:
    """Simulate responses with a chemistry-driven toll and a chemistry-blind target.

    Genes are laid out in blocks: stress first, then a target block compounds draw
    from, then the rest. ``reactivity`` stands in for whatever chemical property
    drives metabolic liability. It is drawn per compound and is the only compound feature a
    chemistry-based model would have access to, so any model given it can learn
    the toll and cannot learn the target.

    The dose response of the toll is an Emax curve with half-maximal effect at
    ``dose_ec50``, so it saturates, matching the pharmacology and matching the
    saturable elimination modelled in `pk.py`.
    """
    if n_stress + n_target_block > n_genes:
        raise ValueError(
            f"n_stress ({n_stress}) + n_target_block ({n_target_block}) exceeds "
            f"n_genes ({n_genes}); the gene blocks must fit")
    if n_target_per_compound > n_target_block:
        raise ValueError(
            f"n_target_per_compound ({n_target_per_compound}) exceeds the target "
            f"block ({n_target_block})")

    rng = np.random.default_rng(seed)

    gene_names = np.array([f"GENE{i:04d}" for i in range(n_genes)], dtype=object)
    gene_class = np.array(["other"] * n_genes, dtype=object)
    gene_class[:n_stress] = "stress"

    # a single shared stress direction: this is the programme every compound triggers
    toll_direction = np.zeros(n_genes)
    toll_direction[:n_stress] = np.abs(rng.normal(1.0, 0.3, n_stress))   # mostly upregulated

    compounds = [f"CMPD{i:03d}" for i in range(n_compounds)]
    reactivity = rng.uniform(0.1, 1.0, n_compounds)

    # Compounds draw their own genes from a dedicated block, so that "target" stays
    # a minority class. Drawing from the whole genome would label almost every gene
    # a target once there are many compounds, which makes the comparison meaningless.
    target_pool = np.arange(n_stress, n_stress + n_target_block)
    target_dirs = {}
    target_idx = set()
    for i, c in enumerate(compounds):
        idx = rng.choice(target_pool, size=n_target_per_compound, replace=False)
        v = np.zeros(n_genes)
        v[idx] = rng.normal(0.0, 1.0, n_target_per_compound)
        target_dirs[c] = v
        target_idx.update(idx.tolist())
    gene_class[sorted(target_idx)] = "target"

    rows_delta, rows_toll, rows_tgt, obs_c, obs_d = [], [], [], [], []
    for i, c in enumerate(compounds):
        for d in doses:
            # Emax dose response: saturates, like the elimination it reflects
            dose_factor = d / (dose_ec50 + d)
            for _ in range(replicates):
                toll = toll_scale * reactivity[i] * dose_factor * toll_direction
                tgt = target_scale * dose_factor * target_dirs[c]
                obs = toll + tgt + rng.normal(0.0, noise, n_genes)
                rows_delta.append(obs); rows_toll.append(toll); rows_tgt.append(tgt)
                obs_c.append(c); obs_d.append(d)

    return TollDataset(
        gene_names=gene_names, gene_class=gene_class, compounds=obs_c,
        reactivity=np.array([reactivity[compounds.index(c)] for c in obs_c]),
        dose=np.array(obs_d), delta=np.vstack(rows_delta),
        toll_component=np.vstack(rows_toll), target_component=np.vstack(rows_tgt),
        meta={"seed": seed, "toll_scale": toll_scale, "target_scale": target_scale,
              "dose_ec50": dose_ec50, "noise": noise,
              "note": "simulation illustrating a published pattern, not evidence for it"},
    )
