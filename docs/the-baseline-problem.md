# The baseline problem

The background to notebook 02, in more depth than a notebook cell allows.

## What happened

Starting in 2024, several groups independently asked whether large pretrained
models of single-cell data could predict the effect of perturbations they had
not seen. The answer kept coming back the same way.

A benchmark published in *Nature Methods* in 2025 compared five foundation
models and two other deep-learning models against deliberately simple
baselines, on Norman, Replogle and Adamson Perturb-seq data. For double
perturbations where both singles had been seen, every model had substantially
higher error than a baseline that simply adds the two single effects and
subtracts the control. For unseen single perturbations, no deep model
consistently beat the mean of the training perturbations or a ridge regression.

The diagnosis in that paper matters more than the headline. Most models
predicted very little variation across perturbations at all. Pretraining on a
single-cell atlas gave only a small benefit over random embeddings, while
pretraining on perturbation data did help, which suggests the problem is what
the models were trained on rather than how large they were.

Separate work found that taking the mean of training examples outperformed two
published foundation models on post-perturbation prediction. A benchmarking
framework for zero-shot foundation-model embeddings found limited improvement
over simple baselines, particularly under distribution shift.

## What the competitions added

Arc Institute's Virtual Cell Challenge is the field's open report card. After
the 2025 round, the organizers stated that models were not yet consistently
outperforming naive baselines across all metrics, while noting real gains on
perturbation discrimination and differential expression.

The 2026 round is more informative. Scores were placed on a scale where zero is
the cell-context mean and one is an independent experimental replicate. The
winner reached 0.4399: less than halfway from a trivial guess to simply
repeating the experiment. All three top entries were modular pipelines rather
than end-to-end models, and all three worked the same way: transfer measured
responses from other cell types, adapt them to the new line using its control
cells, then generate cells by modifying that line's own controls.

The organizers' own observations are the ones to remember. Models mostly
predicted what a cross-line average would predict. Predicted responses were
nearly identical across cell lines. The line-specific signal was small. Models
over-called differentially expressed genes. Their conclusion was that reference
data, and how carefully it is transferred, may matter at least as much as model
architecture.

## Where it stands now

CellGemma, released in December 2026, reports beating a mean-shift baseline on
all 32 of its held-out evaluations across seven generalization regimes. That is
real progress, because beating the average had itself been an open problem. The
margins vary enormously: around 0.34 against 0.08 on one split, and 0.16
against 0.11 or 0.15 against 0.13 on the hardest ones. "Never worse than the
average" is not the same as "accurate".

Running the other way, a December 2026 preprint reports that a model of about
half a million parameters, with no pretraining corpus and an operator fitted in
closed form in seconds on a CPU, reaches state of the art on the tasks its
authors tested, by retrieving and rescaling measured responses.

## What a student should take from this

Three things.

**Build the baselines first.** Not as a formality at the end, but as the first
code in the repository. If they are weak, every later comparison is worthless.

**Report more than one metric.** Published work has shown model rankings
reversing on the same data depending on the metric chosen. Correlation hides
amplitude errors; error metrics hide discrimination failures.

**Choose the split before you look at results.** The split determines what a
number means, and it is the easiest thing in the world to relax once you have
seen a disappointing result.

Notebook 02 makes all three concrete in about forty minutes.
