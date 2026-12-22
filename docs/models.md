# Model cards

Every model in this repository, and every model it depends on, with its
training data named, its intended domain stated, and its known biases listed.
A model whose training set is not named cannot be audited, and a model whose
applicability domain is not stated cannot be used responsibly.

Models are listed in dependency order. Section headings give the module or
external identifier.

---

## 1. `cellsentence.toy.make_toy_dataset` — synthetic transcriptomics

**Type.** Generative simulation, not a fitted model. No training data.

**Specification.** For gene vector of length *G*, compound *c* with scaffold
*s*, cell line *l*:

```
delta(c, l) = shared + analogue(s) + line(l)
observed    = basal + delta(c, l) + noise
```

with `shared ~ N(0, sigma_shared^2 I)`, `analogue(s) = per_scaffold(s) + N(0, (0.25 sigma_chem)^2 I)`,
`line(l) ~ N(0, sigma_line^2 I)`, `basal ~ Gamma(k=2, theta=1.5)`,
`noise ~ N(0, sigma_noise^2 I)`, and the result clipped at zero.

**Intended domain.** Teaching the baseline problem and the split problem.

**Known biases, all deliberate.**

- Signal-to-noise is friendlier than real scRNA-seq. Results are upper bounds.
- Effects are additive across scaffold, cell line and compound by construction,
  so no method that assumes additivity can be penalised for it here.
- Gene-gene correlation structure is absent. Real transcriptomes are strongly
  correlated; this generator's genes are independent, which makes
  dimensionality-reduction and covariance methods look better than they are.
- Six scaffolds only, evenly populated. Real screening libraries are heavily
  imbalanced across chemotypes.

---

## 2. `cellsentence.baselines.RetrievalBaseline`

**Type.** Kernel-weighted transfer of measured responses. No parameters fitted
beyond the kernel width and neighbour count.

**Training data.** The measured perturbation responses it is given.

**Specification.** For query *q* with features *f(q)*:

```
w_j     = exp(-||f(x_j) - f(q)|| / T)
delta_hat(q) = sum_j w_j delta_j / sum_j w_j
```

optionally restricted to the *k* nearest neighbours. Falls back to the mean
response when all weights underflow.

**Known biases.**

- **Degenerates to the mean when nothing is similar.** Under a scaffold split
  this is most of the test set, which is why it scores well on random splits
  and poorly on scaffold splits.
- Entirely dependent on the featuriser. With Morgan fingerprints it inherits
  their blindness to stereochemistry and conformation.

---

## 3. CellGemma (external) — `google/cellgemma-e4b`

**Type.** Gemma 4 E4B, 42-layer decoder-only transformer, about 8B parameters
total and 4.5B effective, 16K context, roughly 282K vocabulary extended with
about 20,000 human protein-coding gene tokens. Apache 2.0.

**Training data, as published by the vendor.** Pretraining on unperturbed
single-cell RNA-seq from CELLxGENE, the Human Cell Atlas and scBaseCount, plus
WikiCrow literature-derived gene summaries. Fine-tuning on ten perturbation
datasets: Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000, Norman CRISPRa,
Nadig and Replogle Perturb-seq, Virtual Cell Challenge, Parse 10M PBMC, Dong
PBMC, and TISCH2 clinical cohorts. Preprocessing: pseudobulking, protein-coding
subsetting, library-size normalisation, log1p.

**Reported evaluation.** Pearson delta above a mean-shift baseline on all 32
held-out splits. Margins range from about 0.34 against 0.08 to about 0.53
against 0.50.

**Known biases.** These follow from the training data and matter for anyone
using it.

- **Cancer cell lines dominate.** Tahoe-100M alone is 50 cancer lines. Primary
  tissue, non-malignant physiology and *in vivo* context are heavily
  underrepresented.
- **Human only.** No cross-species transfer should be assumed.
- **Pseudobulked.** The published numbers are not single-cell predictions in
  the strict sense. Cell-to-cell heterogeneity within a condition is averaged
  away before training.
- **Decoders are dataset-specific and do not transfer** across assays with
  different normalisation or sequencing technology; the vendor states they must
  be retrained.
- **Ancestry and donor diversity are not characterised** in the published
  material for the clinical cohorts. For any clinical claim this is a material
  gap.
- **Weakest margins are on unseen cell lines** (L1000: 0.15 against 0.13),
  which is the generalisation axis that matters most for selecting a treatment
  for a particular patient.

**Status in this repository.** `cellsentence.cellgemma` was written from the
published model card and inference documentation and has **not** been executed
against the real weights by this repository's author.

---

## 4. Reporting standard for anything added here

Any new model in this repository must come with:

1. its type and exact hyperparameters;
2. the dataset it was trained on, named, with a version or accession;
3. the equations or algorithm, written out;
4. its intended applicability domain;
5. at least three known biases or limitations, stated as limitations rather
   than as future work;
6. the validation that was actually run, and its numbers.

A pull request that omits any of these will be asked for it.
