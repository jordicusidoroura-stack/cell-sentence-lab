# Further reading

Papers behind the claims in this repository. Preprints are marked; several key
results here are recent and not yet peer reviewed.

## The approach

- Levine et al. 2023, *Cell2Sentence: teaching large language models the
  language of biology*. https://doi.org/10.1101/2023.09.11.557287 (preprint)
- Rizvi et al. 2025, *Scaling large language models for next-generation
  single-cell analysis* (C2S-Scale).
  https://doi.org/10.1101/2025.04.14.648850 (preprint)
- CellGemma model card and inference documentation, Google DeepMind, December
  2026. https://deepmind.google/models/gemma/cellgemma/

## The baseline problem

- Ahlmann-Eltze, Huber & Anders 2025, *Deep-learning-based gene perturbation
  effect prediction does not yet outperform simple linear baselines*, Nature
  Methods. https://doi.org/10.1038/s41592-025-02772-6
- Csendes et al. 2025, *Benchmarking foundation cell models for
  post-perturbation RNA-seq prediction*, BMC Genomics.
  https://doi.org/10.1186/s12864-025-11600-2
- Wenteler et al. 2024, *PertEval-scFM: benchmarking single-cell foundation
  models for perturbation effect prediction*.
  https://doi.org/10.1101/2024.10.02.616248 (preprint)
- Souza & Mehta 2026, *Simple models outperform single-cell foundation models
  on downstream benchmarks*. https://arxiv.org/abs/2602.16696 (preprint)

## Competitions and evaluation

- Roohani et al. 2025, *Virtual Cell Challenge: toward a Turing test for the
  virtual cell*, Cell. https://doi.org/10.1016/j.cell.2025.06.008
- Arc Institute, Virtual Cell Challenge wrap-ups, 2025 and 2026.
  https://arcinstitute.org/news/virtual-cell-challenge-2026-wrap-up
- Bisht & Agarwal 2026, *The metric picks the winner: evaluation choice flips
  model rankings for drug-response prediction in unseen chemistry*.
  https://arxiv.org/abs/2606.12639 (preprint)
- `cell-eval`, Arc Institute. https://github.com/ArcInstitute/cell-eval

## Models and chemistry

- Adduri et al. 2026, *Predicting cellular responses to perturbation across
  diverse contexts with State*, Cell.
  https://doi.org/10.1016/j.cell.2026.07.052
- Qi et al. 2024, *Predicting transcriptional responses to novel chemical
  perturbations using a deep generative model for drug discovery* (PRnet),
  Nature Communications. https://doi.org/10.1038/s41467-024-53457-1
- Brilli & Georgila 2026, *Retrieval, not pretraining: Zo-1 sets the state of
  the art in single-cell perturbation prediction*.
  https://arxiv.org/abs/2612.04139 (preprint)

## Phenytoin (notebook 11)

- Grasela TH, Sheiner LB, Rambeck B, et al. 1983, *Steady-state pharmacokinetics
  of phenytoin from routinely collected patient data*, Clin Pharmacokinet.
  https://doi.org/10.2165/00003088-198308040-00006 (Vmax, Km, weight scaling)
- Richens A. 1979, *Clinical pharmacokinetics of phenytoin*, Clin Pharmacokinet.
  https://doi.org/10.2165/00003088-197904030-00001 (volume of distribution,
  protein binding)
- Jun H, Rong Y, Yih C, et al. 2020, *Comparisons of four protein-binding models
  characterizing the pharmacokinetics of unbound phenytoin in adult patients*,
  Drugs R&D. https://doi.org/10.1007/s40268-020-00323-2
- Caudle KE, Rettie AE, Whirl-Carrillo M, et al. 2014, *CPIC guidelines for
  CYP2C9 and HLA-B genotypes and phenytoin dosing*, Clin Pharmacol Ther.
  https://doi.org/10.1038/clpt.2014.159

## Data

- Tahoe-100M: a giga-scale single-cell perturbation atlas.
  https://doi.org/10.1101/2025.02.20.639398 (preprint)
- Peidli et al. 2024, *scPerturb: harmonized single-cell perturbation data*,
  Nature Methods. https://doi.org/10.1038/s41592-023-02144-y
- Roohani et al. 2024, *Predicting transcriptional outcomes of novel multigene
  perturbations with GEARS*, Nature Biotechnology.
  https://doi.org/10.1038/s41587-023-01905-6

## Adjacent: DNA sequence models

For students who want the genotype side rather than the transcriptome side.

- Avsec et al. 2026, *Advancing regulatory variant effect prediction with
  AlphaGenome*, Nature. https://doi.org/10.1038/s41586-025-10014-0

Note that nothing published yet joins sequence-to-function models with
perturbation-response models. That gap is an open research direction.
