# The nine assumptions

Everything the cell-sentence approach claims rests on these, and they stack:
each matters only if the one above it holds. They are ordered
**cheapest-falsification-first**, so that if assumption 2 fails on your data you
have saved yourself the other six.

Each entry states what would falsify it, which notebook tests it, and what is
currently known. "Open" means no published study answers it for CellGemma.

---

## 1. A cell's state survives being written as ranked gene names

Magnitude is discarded; only the ordering of gene symbols is kept.

**Falsified if:** two cells with materially different biology produce the same
sentence, often enough to matter for the task.

**Notebook:** 01. **Hardware:** none.

**Known:** the encoding is lossy by construction and the loss is easy to
demonstrate. Whether the loss costs anything depends entirely on the task, and
that has not been characterised systematically.

---

## 2. There is compound-specific signal above the dataset average

If every compound produces roughly the average response, nothing downstream can
work, whatever the model.

**Falsified if:** no model, including a retrieval baseline given measured
neighbours, beats the mean-shift baseline on a held-out split.

**Notebook:** 02. **Hardware:** none.

**Known:** this is the weakest link, and the most studied. Independent
benchmarks have repeatedly found deep models failing to beat trivial baselines.
Arc's 2026 competition winner reached 0.4399 on a scale where 0 is the cell
context mean and 1 is an independent experimental replicate. Signal exists; most
of it is the average.

---

## 3. The model reads molecular structure, not compound identity

The prompt carries both a SMILES string and a drug name.

**Falsified if:** replacing the SMILES with a decoy, **with the name masked**,
does not change performance under a scaffold split.

**Notebook:** 04. **Hardware:** GPU.

**Known: open.** Nobody appears to have published this ablation for CellGemma.
The name/structure confound means it cannot be tested without masking both.

---

## 4. Dose is used

Concentration is in the prompt in micromolar.

**Falsified if:** Spearman correlation between concentration and predicted
effect magnitude is below 0.3 across compounds, or predictions are unchanged
across a hundredfold concentration range.

**Notebook:** 06. **Hardware:** GPU.

**Known: open.** Cheapest of the GPU tests and needs no measured ground truth:
a model that ignores a field it was given has failed regardless of what is true.

---

## 5. The response is context-specific

Different cells, different answers.

**Falsified if:** between-cell-line variance of predictions is under 10% of
between-compound variance.

**Notebook:** 07. **Hardware:** GPU.

**Known: weak, and this is the one that matters most.** After the 2026 Virtual
Cell Challenge the organizers reported that winning models' predicted responses
were nearly identical across cell lines and that the line-specific signal was
small. Context specificity is the entire product claim, and it is where the
public evidence is thinnest.

---

## 6. Pretraining beats retrieval

A 4.5B-parameter model trained on 564 million cell states should beat a kernel
that transfers measured responses from similar perturbations.

**Falsified if:** the retrieval baseline matches or beats it on a scaffold split.

**Notebook:** 08. **Hardware:** GPU.

**Known: contested, actively.** The 2026 competition's top three entries were
modular transfer pipelines, not end-to-end models, and the organizers concluded
that reference data and careful transfer may matter as much as architecture. A
December 2026 preprint reports a 0.52M-parameter retrieval model fitted in
closed form in seconds matching or beating much larger pretrained models.

---

## 7. The decoder is not the bottleneck

A small per-dataset MLP converts ranked gene tokens into numbers.

**Falsified if:** a crude rank-based decoder performs nearly as well as the
trained one.

**Notebook:** 09. **Hardware:** GPU.

**Known: open, and cheap to settle.** The decoder is retrainable on a laptop, so
if the error lives there the whole system becomes tractable without touching
the large model. Running the *measured* gene ranking through the decoder gives a
ceiling that separates decoding error from the language model being wrong about
which genes move. Published evaluations do not report that separation.

---

## 8. Any of it transfers

Across datasets, assays and sequencing technologies.

**Falsified if:** performance collapses on a held-out study.

**Notebook:** not yet written. **Hardware:** GPU.

**Known: partly answered, unfavourably.** The documentation states that decoders
do not transfer to assays with different normalization or sequencing technology
and must be retrained. CellGemma's own cross-study margin on TISCH is 0.28
against a 0.05 baseline, and its thinnest margins are on unseen cell lines in
L1000 (0.15 against 0.13).

---

## 9. The model knows when it does not know

A confidence or novelty score, computed from the input before any prediction,
identifies the queries the model will get wrong.

**Falsified if:** the mean error of the most-novel third of queries is no
higher than that of the least-novel third, i.e. the novelty ratio is near 1.0.

**Notebook:** 10. **Hardware:** none.

**Known: measured here, and the answer is conditional.** In a noiseless
population an input-novelty detector flags a learned model's extrapolation
failures strongly, with a ratio of 4.56 across five seeds. Under realistic
between-subject variability the ratio falls to 1.22, which is no useful
detection. Input novelty also partially tracks a *misspecified* model's error
(ratio 2.10) whenever that misspecification happens to grow along the same axis
as the novelty, which is a confound rather than a capability: with the error
moved onto an in-domain axis the ratio drops to 1.56.

The concept is standard and regulated elsewhere. It is OECD validation
principle 3 for QSAR models in regulatory submissions, where a model without a
stated applicability domain is not accepted. Importing it into single-cell
perturbation work is open ground.

---

## Assumption 10: a mechanistic model earns its conclusions from its mechanism

**Where it is used.** Notebook 14, the DNA-repair and synthetic-lethality model.

**What is assumed.** That saturable repair capacity, an error-prone backup
pathway and single-hit killing are enough structure to reproduce the
qualitative behaviour of platinum selectivity, PARP-inhibitor synthetic
lethality and resistance by reversion — and that nothing quantitative follows,
because no parameter is fitted to any measurement.

**Falsification.** The model is wrong as a teaching device if any of its three
shapes disappears under a reasonable reparameterization: the interior maximum
of the survival difference, the superadditivity of the platinum/PARPi
combination, or the proportionality between nadir burden and revertant
fraction. `tests/test_repair.py` pins all three, so a parameter change that
destroys one fails the suite rather than passing silently.

**What would make it quantitative.** Clonogenic survival curves for isogenic
HR-proficient and HR-deficient lines across a dose range, a measured misrepair
rate for the backup pathway, and reversion frequencies from sequencing. Even
then assumption 9's applicability-domain argument applies: parameters fitted in
a cell line do not transfer to a tumour.

**What it must never be used for.** Any statement about a patient, a tumour or
a treatment decision. It models DNA repair and nothing else — no drug
distribution, no immune system, no microenvironment. Those are absent, not
simplified.

---

## How to use this list

Pick an assumption, write your prediction and your abandonment criterion
*before* running anything, then run it. Two sentences of pre-registration cost
nothing and are the difference between an experiment and a demonstration.

Report null results. The most useful contributions in this field over the last
two years have been negative, and assumptions 3, 4, 7 and 8 are all cheap
enough to settle on a free Colab GPU.

A note on separability: assumptions 3 and 4 are confounded in the prompt with
compound identity, which is why the ablations mask the name. When you meet an
assumption you cannot isolate, say so and test the pair, rather than pretending
you isolated something you did not.
