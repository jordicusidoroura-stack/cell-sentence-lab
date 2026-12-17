# cell-sentence-lab

A teaching repository on how **cell-sentence models** predict what a drug does
to a cell, and on how to tell whether one of them actually works.

It is organised as a ladder of nine testable hypotheses, ordered so that the
cheapest to falsify come first. Notebooks 01, 02, 05 and 10 run on any laptop
with no downloads; the rest need a GPU, and a free Colab T4 is enough.

Every claim below is either derived from an equation stated here, or produced
by a run that is reproducible from this repository. Where a prediction failed,
it is recorded as failed.

---

## 0. The argument

This repository is not a collection of demonstrations. It makes one argument,
in five steps, and each notebook is a step in it.

> **Perturbation-response models are interpolators. Knowing where they are
> interpolating is harder than it looks. And when they fail, the fix is usually
> not more data but a measurement of the particular system you care about.**

| step | claim | evidence | notebook |
|---|---|---|---|
| 1 | These models interpolate; a test set that lets them interpolate will not reveal it | retrieval scores 0.95 on a random split and 0.64 on a scaffold split | 02 |
| 2 | Outside the envelope, model classes fail in opposite directions, and which is better reverses | mechanistic 7% vs learned 25% at weak saturation; 52% vs 35% at strong | 05 |
| 3 | You can partly detect when you have left the envelope, but not reliably | novelty ratio 4.56 noiseless, 1.22 under realistic noise | 10 |
| 4 | On a real compound this is clinically unsafe, not merely inaccurate | 89% and 71% of truly toxic patients reported as in range | 11 |
| 5 | It is an information problem, not a data problem | 4x the data buys 4.6 points; one measurement buys 19 | 12 |
| 6 | Much of what a drug does to a cell is the generic cost of handling it, and chemistry predicts that part and not the specific one | chemistry tracks toll magnitude at r = 0.99 and target response at r = 0.00 | 13 |
| 7 | Where the mechanism is known, the same lessons fall out of it rather than out of a model's failure | the selectivity metric reverses the best dose; a synergy score peaks in the cell being spared; the nadir is informative and unmeasurable | 14 |
| 8 | A treatment's limit is a ceiling, not a price, and a maintenance agent is worth what its mechanism is worth | a budget alone drives dose to the maximum; PARP maintenance moves relapse by two periods against a clone that enters at 1 in 10,000 and is 99.9% of the tumour by the end of induction | 15 |

The conclusion that follows is a research question rather than a result:
**what is the smallest measurement of a particular system that replaces a large
amount of population data?** For phenytoin it is a plasma level. For a tumour
it is open.

**Everything in steps 2 to 5 is simulated.** The parameters in notebooks 11 and
12 are published and cited, but the patients are not real and no measured
clinical data is used anywhere in this repository. The argument is about
properties of estimation, which hold regardless of parameters; it is not
empirical evidence about any particular biological system.

---

## 1. Hypotheses

Each is tested by one notebook, with a falsification criterion fixed before the
run. Full criteria and the state of the published evidence are in
[docs/assumptions.md](docs/assumptions.md).

| # | Hypothesis | Notebook | Hardware | Status |
|---|---|---|---|---|
| H1 | A cell's state survives being written as ranked gene names | 01 | laptop | lossy by construction; cost untested |
| H2 | There is compound-specific signal above the dataset average | 02 | laptop | signal exists, mostly the average |
| H3 | The model reads molecular structure, not compound identity | 04 | GPU | SMILES carries the signal, name does not (T4) |
| H3b | What it reads is chemistry, not character overlap | 04b | GPU | **answered, negatively**: not invariant to rewriting the same molecule |
| H4 | Dose is used | 06 | GPU | **open** |
| H5 | The response is context-specific | 07 | GPU | **weak** in published evidence |
| H6 | Pretraining beats retrieval | 08 | GPU | **contested** |
| H7 | The decoder is not the bottleneck | 09 | GPU | **open** |
| H8 | Any of it transfers across datasets | — | GPU | partly answered, unfavourably |
| H9 | The model knows when it does not know | 10 | laptop | **measured here: conditional** |

**Notebooks with results** (all run, all reproducible on a laptop): 01, 02,
05, 10, 11, 12, 13, 14, 15, 16. These carry the argument in section 0.

Every notebook ends with a **"Reading this notebook's output"** section: what
counts as working, what counts as broken, and what the result does not license
you to say. Read it before quoting any number.

[docs/lessons.md](docs/lessons.md) collects what the project taught about
method — the nine findings that arrived repeatedly, by different roads, each
pointing at the run that produced it. It is the shortest useful entry point to
this repository.

Two pages open by double-clicking, with no server, no libraries and no
network, each checked numerically against the module it draws. Both are in
Catalan.

[web/llindar-deteccio.ca.html](web/llindar-deteccio.ca.html) is notebook 14's
detection limit: drag the threshold and watch four clearly different tumours
collapse into the same reading.

[web/regim-complet.ca.html](web/regim-complet.ca.html) is notebook 15's whole
course: induction until the platinum allowance is spent, the switch,
maintenance until its own allowance is spent, and then unknown ground. Two
toxicity tracks with a red forbidden band, and the region past the model's
horizon hatched out, because beyond it there is nothing holding the curve up.
Its banner says which agents are derived from the DNA-repair mechanism and
which are phenomenological, since immune-mediated killing does not route
through DNA damage and cannot be derived from it.

**Notebooks that are scaffolds** (written, never executed against the real
model, because they need a GPU the author does not have): 03, 04, 04b, 06, 07,
08, 09. They state a hypothesis, a prediction and an abandonment criterion, and
stop at a `NotImplementedError` or an unrun cell. Treat them as protocols
awaiting a result, not as findings. If you run one, the finding is yours.

Notebook 03 covers mechanics and tests no hypothesis. Notebooks 05, 11 and 12
are cross-cutting rather than tied to one hypothesis.

---

## 2. Equations

### 2.1 Cell sentence

For expression vector `x` over genes `g`, the sentence is the symbols of
`{i : x_i > 0}` sorted by descending `x_i`, uppercased, truncated to the top
*k* (default 1000). Rank is kept; magnitude is discarded.

### 2.2 Mean-shift baseline

```
mu_hat(c) = max(0, c + delta_bar)
```

where `c` is the control profile and `delta_bar` the dataset-wide mean change.
CellGemma supplies this inside its own prompt and predicts only the residual
from it.

### 2.3 Pharmacokinetics

Two-compartment disposition after an IV bolus of dose *D*:

```
dA1/dt = -E(C1) - (Q/V1) A1 + (Q/V2) A2
dA2/dt =          (Q/V1) A1 - (Q/V2) A2
dAe/dt =  E(C1)
C1     =  A1 / V1
```

with linear elimination `E(C) = CL * C` or Michaelis-Menten
`E(C) = Vmax * C / (Km + C)`. The linear one-compartment case has the closed
form

```
C(t) = (D / V) * exp(-(CL / V) * t),    AUC(0, inf) = D / CL
```

Effect follows an Emax/Hill model `E = Emax * C^h / (EC50^h + C^h)`.

Population clearance:

```
CL_i = 5.0 * (GFR_i/90)^0.75 * (W_i/70)^0.75 * (age_i/50)^(-a) * exp(eta_i)
```

with `eta_i ~ N(0, (0.22 b)^2)`, `a = age_effect`, `b = bsv`.

### 2.4 The two contenders

**Mechanistic.** Assumes one-compartment linear kinetics, so `AUC = D / CL`.
Apparent clearance `CL_i = D_i / AUC_i` is regressed in log space:

```
log CL = beta0 + beta1 log(GFR/90) + beta2 log(W/70)
AUC_hat = D / exp(X beta)
```

Exposure is proportional to dose by construction.

**Learned.** Gradient-boosted trees on (dose, weight, GFR, age). A tree
ensemble cannot emit a value outside the range of targets it saw, so its
predictions flatten beyond the training range.

### 2.5 Applicability domain

On the standardised training design matrix `X` and standardised query `x`:

```
leverage   h(x) = x' (X'X)^-1 x,   warning threshold h* = 3p/n
kNN        s(x) = mean distance to the k nearest training rows
range      s(x) = max per-feature excursion outside the training box
```

The trustworthy region is `D(tau) = { x : s(x) <= tau }`, with `tau` chosen so
that the mean error of retained queries stays within a tolerance **declared in
advance**. The novelty ratio is mean error in the most-novel third divided by
the least-novel third; 1.0 means no detection.

### 2.6 Metrics

```
Pearson delta  corr(pred_delta, true_delta)        blind to amplitude
MAE            mean |pred - true|                  dominated by high expressors
DE overlap     Jaccard of top-k most-changed genes
discrimination mean normalised rank of the correct profile by L1 distance
               0 = perfect, 0.5 = chance; ties count as half
```

---

## 3. Validation

What was actually run, not what could be.

| Check | Method | Result |
|---|---|---|
| ODE integrator | compared to closed form `C(t) = (D/V)e^{-kt}` | agrees to `rtol=1e-6` |
| Mass balance | `A1 + A2 + Ae = D` at every time point | holds to `1e-6` |
| Dose proportionality | linear model, 8x dose | AUC ratio 8.000 |
| Saturation | Michaelis-Menten, 8x dose | AUC ratio > 8.5 |
| Covariate recovery | fit on linear-truth population | GFR exponent 0.75 +/- 0.15 |
| Harness null world | correctly specified mechanism | mechanistic wins out of range |
| Additive null world | `interaction=0` combinations | additive beats mean-shift |
| Novelty null | constant error vector | coverage curve flat |
| Tree extrapolation | predict far outside training range | identical predictions |
| Test suite | `pytest` | 68 passed, 1 skipped |
| Notebooks | 01, 02, 05, 10 executed end to end | exit 0 |

Run them with `pytest`. Every row above is a test or a notebook cell, not a
claim.

---

## 4. Results

### 4.1 The split decides the answer

![Mechanism versus learning](docs/mechanism_vs_learning.png)

Same retrieval model, same data, two splits:

| split | Pearson delta | discrimination |
|---|---|---|
| random (leaks analogues) | 0.953 | 0.065 |
| scaffold (honest) | 0.637 | 0.529 |

Under a random split close analogues of each test compound sit in training.
Removing them costs 0.32 of correlation and returns discrimination to chance.

### 4.2 Which model wins out of range reverses

| saturation | mechanistic | learned | winner |
|---|---|---|---|
| weak (Km = 32 mg/L) | 7.4% | 25.1% | mechanistic by 18 points |
| strong (Km = 0.5 mg/L) | 51.7% | 35.5% | learned by 16 points |

Crossover near Km = 3 mg/L. A mechanistic model extrapolates as well as its
mechanism is right; a learned model does not extrapolate at all. **"Cannot
extrapolate" is sometimes a smaller error than "extrapolates wrongly."**

### 4.3 Novelty detection works, conditionally

![Applicability domain](docs/applicability_domain.png)

Novelty ratio, five seeds per condition:

| condition | mechanistic | learned |
|---|---|---|
| extrapolation, noiseless | 2.10 (1.96-2.28) | **4.56** (3.40-5.55) |
| extrapolation, realistic noise | 1.20 (1.11-1.28) | **1.22** (1.01-1.59) |
| in-domain error, noiseless | 1.56 (1.46-1.69) | 3.43 (2.52-4.23) |

Three findings. Input novelty flags a learned model's extrapolation failures
strongly. It *appears* to flag a misspecified model's errors too, but only
because that misspecification grows along the same axis as the novelty; move
the error onto an in-domain axis and the ratio falls to 1.56. And under
realistic between-subject variability it stops working altogether.

**Conclusion.** Input novelty detects extrapolation, not wrongness, and only
when the structural effect exceeds the observation noise. An applicability
domain must be calibrated against measured error, and when the coverage-error
curve is flat the honest output is "no trustworthy region", which
`calibrate_threshold` returns as `nan`.

### 4.4 On a real compound, both models are clinically unsafe

![Phenytoin](docs/phenytoin_dose_response.png)

Phenytoin, with published parameters rather than invented ones. For a 70 kg
patient (Vmax 415 mg/day, Km 5.7 mg/L):

| dose | true steady-state concentration | |
|---|---|---|
| 200 mg/day | 5.3 mg/L | sub-therapeutic |
| 300 mg/day | 14.9 mg/L | therapeutic |
| 350 mg/day | 30.7 mg/L | toxic |
| 400 mg/day | 152 mg/L | grossly toxic |

A 33% dose increase produces a tenfold concentration increase, and only about
40 mg/day separates the top of the therapeutic range from twice it. Trained
below 330 mg/day and asked about higher doses, the linear model reports **89%**
of truly toxic patients as being in range and the learned model **71%**. In the
simulated cohort 104 of 700 patients never reach steady state at all.

Neither model is usable for dosing, and tuning does not fix it, because the
information is not in the training data. For phenytoin the clinical answer is
not a better model but a blood sample. Notebook 11.

---

### 4.5 Where the mechanism is known, the same traps appear anyway

Notebook 14 drops the learned models entirely and builds a mechanistic account
of why a broken repair pathway makes a general poison selective: lesions scale
with dose, repair is saturable, and homologous recombination is the
high-fidelity pathway that is missing in a BRCA2-deficient cell. Parameters are
illustrative and fitted to nothing, so only the shapes are claimable.

Three of them, and two were pre-registered predictions that failed.

**The metric reverses the best dose.** Scored as a ratio, selectivity rises to
38x and keeps rising. Scored as a difference — how much healthy tissue is kept
per unit of tumour killed — it peaks at dose 6.00 and is 0.0000 by the top of
the sweep. Past saturation both cell types die, and selectivity among corpses
is not selectivity.

**A synergy score peaked in the cell being spared.** Bliss excess for adding a
PARP inhibitor came out +0.987 in the HR-proficient cell against +0.252 in the
deficient one, the opposite of the prediction. Bliss independence measures
curvature, and the proficient cell is the one with spare capacity to saturate.
Absolute survival under the combination — 0.2977 against 0.0187 — is the
quantity that matters, and it points the other way.

**The informative number is the unmeasurable one.** The burden at nadir equals
the resistant subclone's fraction to within a constant (0.317 for every run),
so depth of response predicts durability exactly. But revertant fractions of
1e-4, 1e-3 and 1e-2 all bottom out below a detection limit of 0.01 and read as
the same response, while becoming detectable again at intervals 15, 12 and 8.
Notebook 12 found that population data cannot supply an individual parameter;
this finds the individual parameter present, deterministic, and below the
instrument. And progression scored as 1.2x the nadir is 7 for every run, because
a scale-free criterion cannot see a difference in scale.

This notebook models DNA repair and nothing else. It is not clinical
information and predicts nothing about any patient.


### 4.6 The chemistry signal is real, and it is not chemistry

Notebook 04's ablation, run on a Colab T4, put the noise floor at 0.429 (the
true prompt with the concentration written `0.50` instead of `0.5`) and the
decoy-SMILES arm at 0.013. Masking the compound name scored 0.633, *above* the
floor: the name matters less than reformatting a number. So the SMILES field
carries the signal and compound identity does not.

Notebook 04b asks what the model does with that field, and the control arm
answers it.

| arm | Tanimoto | text overlap | same molecule | Jaccard |
|---|---|---|---|---|
| Panobinostat, rewritten | 1.000 | 0.093 | **yes** | **0.026** |
| Panobinostat carboxylic acid | 0.827 | 0.833 | no | 0.127 |
| Vorinostat | 0.190 | 0.113 | no | 0.081 |
| Aspirin | 0.143 | 0.104 | no | 0.013 |

The rewritten arm is panobinostat — identical InChIKey
`FPOHNWQLNRZRFC-ZHACJKMWSA-N`, Tanimoto 1.000, E-alkene intact — written by
traversing the molecular graph from a different starting atom, and chosen from
351 valid rewritings as the one least similar to the reference as a character
string. **It scored 0.026, twice aspirin's and a sixteenth of the noise floor.**
Given the same molecule written another way, the model answers as if it were a
different compound.

The ordering of the other arms points the same way. The acid analogue has lost
the group that makes the drug work and stayed closest; vorinostat kept the
target, the mechanism and the zinc-binding group and fell away. That is what
string matching predicts and what pharmacology does not.

A sharper hypothesis fits all four numbers, generated after the fact and so
needing its own test: the model matches **literal fragments**. Vorinostat and
aspirin have near-identical character overlap (0.113 against 0.104) and differ
six-fold in output, and the single 4-gram vorinostat shares and aspirin does
not is `=O)N`.

That 4-gram is worth looking at closely, because an earlier draft of this
section described it wrongly. It is **not the same functional group in the two
molecules**: in panobinostat it belongs to the hydroxamic acid `C(=O)NO`, the
group that chelates zinc in the HDAC active site; in vorinostat it belongs to
the anilide `C(=O)Nc1ccccc1`, which is not the pharmacophore at all. Two
different pieces of chemistry that happen to be spelled the same way. The
coincidence is orthographic.

The pre-registered test is one more arm, now in the series: **vorinostat
rewritten** — identical InChIKey, sharing with the reference exactly the
4-grams aspirin shares and nothing more (text overlap 0.089, below aspirin's
0.104). If it drops to aspirin's level, one accidental 4-gram carried the whole
gap and the fragment account is complete. If it holds, something non-textual
separates vorinostat from aspirin, and that contradicts the panobinostat
rewrite — in which case both results stand and neither is rounded away.

**What this licenses, and what it does not.** One synthetic cell, five prompts,
4-bit weights, one HDAC series, greedy decoding, one rewriting out of 351. It
does not show that CellGemma has no chemistry. It shows that this model, as
prompted here, is **not invariant to SMILES canonicalization** — and a
representation that changes when the spelling changes is not a representation
of a molecule. For scaffold-split generalization, that is a negative answer, and
negative answers of this kind are cheap to get and rarely reported.


### 4.7 Cross-resistance is a consequence, not an assumption

Notebook 15 adds the three things notebook 14 left out, each one pointed out by
a reader: an acute ceiling on dose, a cumulative exposure budget, and a second
agent for after induction.

The first result is negative and clears the ground. **A budget cannot bound
dose intensity.** Kill is exponential in dose and a budget is linear, so under
a budget alone the optimum runs to the highest dose payable even once: 24 units
for 2 cycles beats 4 units for 12 by seven orders of magnitude in nadir. What
bounds the dose is that a single administration above the tolerated dose is not
given at all. A ceiling, not a price.

The second result is the one worth having. Resistance in this model is
restored homologous recombination — and HR is exactly what a PARP inhibitor's
lesions require. So the revertant clone resists both drugs **for one reason**,
and nothing in the code grants it:

| regimen | sensitive clone | revertant clone |
|---|---|---|
| observation | 1.900 | 1.900 |
| platinum, dose 6.5 | 0.117 | 1.394 |
| PARP inhibitor alone | 0.585 | **1.763** |

Net growth per period. The PARP inhibitor takes the sensitive clone from 1.900
to 0.585 and the revertant from 1.900 to 1.763, which is no control at all.
Maintenance moves relapse from period 15 to period 17.

And induction is what made it so. The revertant clone enters at **1 in 10,000**
and is **99.9% of the tumour** by the time the budget runs out. Induction did
not create resistance; it selected it, almost perfectly. By the time
maintenance starts, the disease it is asked to hold is the disease it cannot
hold.

An agent whose mechanism never routes through HR is not subject to any of this
— weaker per period than platinum, and yet the tumour does not return to
detectability within the horizon, because reversion buys the clone nothing
against it.

**What this does not say.** It is not an argument against maintenance therapy,
which is standard of care in several settings on randomised evidence, and the
notebook's own third result agrees with that. It assumes the revertant clone
already exists; when residual disease is still HR-deficient, a PARP inhibitor
is working on a clone it can kill, and the model never simulates that case. The
argument is narrower and mechanical: **match the maintenance mechanism to what
survived induction.**


### 4.8 Calibration: two shapes survive, one was an artifact

Every parameter in notebooks 13 to 15 was invented. A model with no fitted
parameter cannot be wrong about the world, which also means it cannot be right
about it. Notebook 16 puts published values in front of it.

The anchors come from [Dréan et al. 2017](https://doi.org/10.1158/1535-7163.MCT-17-0098),
*Modeling Therapy Resistance in BRCA1/2-Mutant Cancers*, Mol Cancer Ther
16(9):2022-2034, read in full. Two of its four relevant numbers are unusable
here, and why matters: **in-culture doubling cannot set tumour regrowth** (2.5
days implies 338-fold regrowth per three-week period against the model's 1.9 —
a real number measuring a different quantity), and the co-culture survival
needs a period expressed in days, which the first anchor cannot supply.

**First contact, and the model loses.** Against a published olaparib IC50 ratio
of more than 10-fold between isogenic DLD1 BRCA2 wild-type and null cells, the
notebooks' parameters give **4.09**. Lowering the backup pathway is not the
lever — driving it to zero reaches only 4.52. Reaching the published value
needs homologous-recombination capacity **five times** the invented value.

**What survives at calibrated parameters:**

- The therapeutic window's interior maximum, at the same dose, and the monotone
  selectivity ratio. Notebook 14's metric argument is a property of the
  mechanism.
- Cross-resistance, which strengthens: the revertant clone's growth under the
  PARP inhibitor rises from 1.763 to 1.882 per period. And it has independent
  support in the same paper's xenografts, where olaparib at 50 mg/kg daily gave
  no reduction in tumour growth against a tumour half made of revertant cells —
  which is notebook 15's prediction.

**What does not:** notebook 14's most quotable result. Its failed prediction
P2, that the Bliss excess is larger in the cell being spared, **inverts** under
calibration; the original prediction was right and the finding was an artifact
of too small a repair capacity. The general statistical point stands; the
specific result does not. Notebook 14 now carries that correction at the top.

**Still uncalibrated:** every platinum dose number in the repository. The
cisplatin fold-difference between isogenic BRCA2-null and wild-type cells was
not found in any source reachable here.


## 5. Errors found, and predictions that failed

Recorded because a repository that only reports successes cannot be trusted
about them.

**Two pre-registered predictions were wrong.**

1. *"The learned model will collapse outside its training dose range while the
   mechanistic model stays stable."* It did not collapse (24.4% against 23.1%),
   and the mechanistic model won in range, which was backwards. The real
   result, the sign reversal in 4.2, is better than the prediction.
2. *"Novelty will track error for the learned model and not at all for the
   mechanistic one."* Half right. The mechanistic model's error was partly
   tracked, through a confound rather than a capability.

**Three bugs, each caught by a test or a run.**

- `perturbation_discrimination` scored a model that predicts an identical
  profile for every perturbation as *perfect*, because all distances tied and
  nothing was strictly closer. Ties now count as half. This was the exact
  failure mode the metric exists to detect.
- `_Base.fit` shadowed the standardiser's `fit` through the MRO, so every
  domain estimator raised `NotImplementedError`.
- A dataclass field with a default was placed before fields without one.

**One methodological artifact, now documented and tested.**

- Integrating AUC to 48 h instead of 240 h truncates slow eliminators, biases
  apparent clearance upward for exactly the patients with lowest clearance, and
  attenuates the recovered GFR exponent from 0.75 to 0.60. A reader would have
  read that as weaker renal dependence.

**One experimental design error.** The first novelty experiment used a test set
that was entirely out of domain, which compresses the range of novelty and
understates the effect by more than half (ratio 2.26 against 5.38). A detector
cannot be assessed on a set where everything is novel.

---

### Error 6: the notebooks were malformed and the check could not see it

Every notebook was generated by a script that split cell text on `\n` and
stored the resulting lines **without** re-adding the newline. The `.ipynb`
format requires each element of a cell's `source` array to end in `\n`; without
it, Jupyter concatenates the lines into one, and the first cell of every
notebook raised `SyntaxError: invalid decimal literal` on a real Colab runtime.
133 cells across 15 notebooks were affected.

The verification missed it because it extracted each cell as
`"\n".join(cell["source"])`, which re-adds exactly the character that was
missing, so parsing always succeeded. A check that reconstructs the thing it is
checking cannot fail.

**Fix.** The newlines were restored, and the real check now runs the notebooks
in a kernel rather than parsing a reconstruction of them: `jupyter execute` over
the seven CPU notebooks, in CI (`.github/workflows/tests.yml`). The six GPU
notebooks cannot run without weights, so they are only validated and compiled.


### Error 7: a chemistry ablation with no noise floor, and verdicts that ignored their own numbers

Two failures found by actually running the model on a Colab T4, which is why
this one is worth more than the six above: nothing in the repository's own
tests could have caught either.

**The design was uninterpretable.** The ablation compared the true arm against
a decoy-SMILES arm and a no-SMILES arm, and scored them by Jaccard overlap of
the top-k residual genes. It measured Jaccard 0.013 and 0.039 — nearly disjoint
gene sets, which reads as a decisive chemistry effect. But under greedy
decoding one different token early in the sequence drags the rest with it, so
two outputs drift apart for cosmetic reasons too, and the design had no arm to
measure that drift. A `null` arm now carries the true prompt with the
concentration written `0.50` instead of `0.5`: semantically identical, so
whatever it scores is the floor. Every other arm is read against it, and a
difference that does not clearly exceed it is reported as no evidence. A
`name_only` arm (real name, decoy molecule) was added for a second confound the
original design could not separate: the three original arms masked the compound
name whenever they changed the SMILES, so a positive result could not be
attributed to structure rather than to recall of a memorized name.

**The verdicts were hardcoded strings.** Both the chemistry notebook and the
Colab runner printed a conclusion that did not read the numbers above it. One
printed "the three are close to 1.00, so structure does not change the answer"
over Jaccards of 0.013 and 0.039; another concluded the documented chat
template was wrong when the real cause was a CUDA out-of-memory error. Every
verdict in this repository is now computed from the values it reports, and
`tests/test_cellgemma.py` fails if the noise-floor arm is removed.

**Two fixes fell out of the same run.** `CellGemmaRunner` requested bfloat16
compute for 4-bit weights, which Turing (the free T4, sm_75) does not support;
it now picks float16 there. And generation materialized logits for every prompt
position — length times a vocabulary of ~20k gene tokens, gigabytes — which is
what exhausted the T4 on a 1000-gene cell sentence; it now passes
`logits_to_keep=1`.


## 6. Models and data

Every model here, and every external model it depends on, is named with its
training data, intended domain, equations and known biases in
[docs/models.md](docs/models.md). That includes CellGemma's training corpora
and the biases that follow from them: cancer cell lines dominate, human only,
pseudobulked, decoders that do not transfer across assays, and donor diversity
that is not characterised in the published material.

Any model added to this repository must come with the six items listed at the
end of that file.

---

## 7. Install and use

```bash
git clone https://github.com/YOUR-USERNAME/cell-sentence-lab.git
cd cell-sentence-lab
pip install -e ".[dev]"
pytest
```

To run a notebook in Colab, open it on GitHub and replace `github.com` with
`colab.research.google.com/github`, then point the `YOUR-USERNAME` placeholder
in the first cell at your fork.

**Student track:** 01, then 02, then 05, then 10. No GPU, no downloads, about
three hours. [docs/glossary.md](docs/glossary.md) assumes no background.

| Module | Contents |
|---|---|
| `sentences.py` | Expression vectors to cell sentences and back |
| `prompts.py` | The CellGemma prompt template |
| `baselines.py` | Control, mean-shift, additive and retrieval baselines |
| `metrics.py` | Four metrics, each documented with what it hides |
| `splits.py` | Scaffold splits, and why random splits lie |
| `evaluate.py` | Replicate aggregation and multi-metric scoring |
| `domain.py` | Applicability domain estimators and threshold calibration |
| `toy.py` | Synthetic transcriptomics, single and combination perturbations |
| `toll.py` | Responses split into a chemistry-driven toll and a chemistry-blind target |
| `pk.py` | Pharmacokinetic simulator, verified against its closed form |
| `phenytoin.py` | A real compound, with published and cited parameters |
| `compare.py` | The mechanism-versus-learning harness |
| `cellgemma.py` | Wrapper for the open weights (GPU only) |

---

## 8. Costs

Publishing this costs the author nothing, however many people use it, provided
four rules hold.

1. **No Git LFS.** It is the one GitHub feature that bills the repository owner
   for other people's downloads, and forks and pulls count against the parent
   repository. Free and Pro accounts get 10 GiB of bandwidth a month. Ordinary
   files in a public repository are not metered this way.
2. **No committed data.** Notebooks generate synthetic data locally or stream
   public datasets straight to the reader's machine.
3. **No hosted service and no API keys.**
4. **Colab bills the reader**, on their own Google account.

---

## 9. Limits

- `toy.py` and `pk.py` are synthetic and friendlier than reality. Results there
  are upper bounds, not estimates.
- **`pk.py` is a teaching model, not regulatory-grade PBPK.** Do not use it to
  choose a dose for anybody.
- `cellgemma.py` was written from published documentation and has not been run
  against the real weights by the author. Notebooks 04 and 06 to 09 are unrun.
- `reconstruct_from_ranks` is a crude stand-in for the trained
  ExpressionDecoder. Do not quote numbers from it.
- The metrics are teaching reimplementations. For real scoring use Arc
  Institute's `cell-eval`.

## Licence

MIT. CellGemma itself is Apache 2.0 and is not redistributed here.
Papers behind every claim: [docs/further-reading.md](docs/further-reading.md).
