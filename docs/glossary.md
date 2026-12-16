# Glossary

For students meeting this field for the first time. Terms are grouped by what
they are about, not alphabetically, because the groupings are the point.

## The measurements

**Transcriptome** — how strongly each gene is expressed in a cell, as RNA
abundance. This is what single-cell RNA sequencing measures, and it is the only
layer cell-sentence models read.

**Epigenome** — the chemical and structural annotation on DNA: cytosine
methylation, chromatin accessibility, histone modifications, transcription
factor occupancy. Measured by bisulfite sequencing, ATAC-seq, ChIP-seq and
Hi-C. **Not** the same as gene expression, though it is one of its causes.
Confusing the two is the most common mistake newcomers make here, and it sends
people looking for the wrong datasets.

**scRNA-seq** — single-cell RNA sequencing. Gives one expression vector per
cell rather than an average over a tissue.

**Perturb-seq** — scRNA-seq combined with CRISPR perturbation, so each cell
carries a known genetic edit and a measured response.

**Pseudobulk** — averaging cells within a condition back into one profile.
Reduces noise, and discards the cell-to-cell heterogeneity that was the reason
for working at single-cell resolution.

## The modelling

**Cell sentence** — a cell's expression written as text: its most-expressed
genes listed in descending order. Keeps rank, discards magnitude.

**Perturbation** — anything done to a cell: a drug, a CRISPR knockdown or
knockout, a cytokine, a combination.

**Delta / log-fold-change** — the difference between perturbed and control
expression. What models actually predict.

**Residual modelling** — predicting only how a cell departs from an average
response that is supplied separately, rather than predicting the whole
response. CellGemma does this by putting the mean-shift baseline in its prompt.

**Foundation model** — a large model pretrained on unlabelled data and then
adapted to tasks. In this field, pretrained on cell atlases.

**SMILES** — a text encoding of a molecule's structure, for example `CCO` for
ethanol. How chemistry enters a text prompt.

**Bemis-Murcko scaffold** — a molecule's ring system with its side chains
stripped. Two analogues share a scaffold, which is what makes it useful for
splitting data honestly.

## The evaluation

**Baseline** — a deliberately simple predictor that a real model must beat.
The four that matter: predict no change; predict the dataset average; for
combinations, add the single effects; retrieve and transfer measured responses
from similar perturbations.

**Mean-shift baseline** — predicting the average response across all
perturbations, ignoring which perturbation was applied. The one to watch: a
model that cannot beat it is, in effect, also ignoring the drug.

**Pearson delta** — correlation between predicted and observed change. Rewards
getting the shape right and is completely blind to amplitude.

**Perturbation discrimination** — whether predictions for different
perturbations can be told apart. Catches the failure where a model predicts
nearly the same response for everything.

**Scaffold split** — a train/test split where no molecular scaffold appears on
both sides. The honest test of generalization to new chemistry.

**Distribution shift** — testing on data drawn differently from training data,
for example a new cell line or a new study. Where reported margins shrink most.

## The resources

**Tahoe-100M** — over 100 million single-cell transcriptomes from 50 cancer
cell lines treated with more than 1,100 small molecules. Openly licensed.

**LINCS L1000** — a very large but reduced-representation bulk assay measuring
roughly a thousand landmark genes across many compounds.

**Virtual Cell Challenge** — Arc Institute's open competition on perturbation
prediction, and the field's most useful public report card.

**cell-eval** — Arc Institute's evaluation package. Use it for real scoring;
the metrics in this repository are for teaching.
