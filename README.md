# cell-sentence-lab

A teaching repository on how **cell-sentence models** predict what a drug does
to a cell, and on how to tell whether one of them actually works.

It is organised as a ladder of eight assumptions, ordered so that the cheapest
to falsify come first. Notebooks 01, 02 and 05 run on any laptop with no
downloads; the rest need a GPU, and a free Colab T4 is enough.

| | |
|---|---|
| **Audience** | Researchers and students with Python and basic molecular biology |
| **Hardware** | Laptop for 01, 02, 05. Free Colab T4 for the rest |
| **Cost to publish a fork** | Zero. See [Costs](#costs) |

## The result this repository is built around

![Mechanism versus learning](docs/mechanism_vs_learning.png)

Two models predict the same patient's drug exposure. The mechanistic one
assumes linear kinetics; the learned one assumes nothing. Held out at high
doses, **which one wins reverses depending on how wrong the mechanism is**: at
weak saturation the mechanistic model is at 7% error and the learned model at
31%, and at strong saturation it is 52% against 39% the other way.

A mechanistic model extrapolates as well as its mechanism is right. A learned
model does not extrapolate at all. "Cannot extrapolate" is sometimes a smaller
error than "extrapolates wrongly." Notebook 05 derives this, including the fact
that the prediction written down beforehand was wrong.

## The ladder

Each notebook states a prediction and an abandonment criterion before it runs.
Full falsification criteria are in [docs/assumptions.md](docs/assumptions.md).

| # | Notebook | Assumption tested | Hardware |
|---|---|---|---|
| 01 | [What is a cell sentence?](notebooks/01_cell_sentences.ipynb) | A cell survives being written as ranked gene names | laptop |
| 02 | [The baselines that are hard to beat](notebooks/02_baselines.ipynb) | There is compound-specific signal above the average | laptop |
| 03 | [Running CellGemma](notebooks/03_run_cellgemma.ipynb) | *(mechanics, no assumption)* | GPU |
| 04 | [Does it read the chemistry?](notebooks/04_does_it_read_chemistry.ipynb) | The model reads structure, not compound identity | GPU |
| 05 | [Mechanism versus learning](notebooks/05_mechanism_vs_learning.ipynb) | *(cross-cutting: what each model class can extrapolate)* | laptop |
| 06 | [Is dose used?](notebooks/06_dose.ipynb) | Concentration changes the prediction | GPU |
| 07 | [Is the response context-specific?](notebooks/07_context_specificity.ipynb) | Different cells get different answers | GPU |
| 08 | [Pretraining versus retrieval](notebooks/08_retrieval_vs_pretraining.ipynb) | 4.5B parameters beat a similarity kernel | GPU |
| 09 | [Is the decoder the bottleneck?](notebooks/09_decoder_bottleneck.ipynb) | The language model, not the MLP, limits accuracy | GPU |

Assumptions 3, 4, 5, 6 and 7 are **open**: no published study answers them for
CellGemma. Notebooks 06 to 09 are written but have not been run against the real
weights. Running one and reporting what you find, either way, is a real
contribution.

## Student track

For a first course, in order: **01**, then **02**, then **05**. No GPU, no
downloads, about two hours. By the end a student has seen the same model score
0.95 and 0.64 on the same data depending only on how it was split, and has
watched a confident prediction fail and be replaced by a better one.

[docs/glossary.md](docs/glossary.md) assumes no prior background.

## The honest part

Between 2024 and 2026, independent benchmarks repeatedly found that large
pretrained models of single-cell data **fail to beat very simple baselines** at
predicting perturbation responses. One compared five foundation models and two
other deep models against deliberately simple baselines and found none
consistently better. Another found the mean of the training examples beating two
published foundation models outright. Arc Institute, after running an open
competition, reported that entries were not yet consistently beating naive
baselines.

Newer models do better. CellGemma, released December 2026, reports beating a
mean-shift baseline on all 32 of its held-out evaluations. The margins in the
hardest regimes are small, and "never worse than the average" is not the same as
"accurate".

So this repository teaches the baselines **first**, and treats any model that
cannot beat them as not yet shown to work.

## Install

```bash
git clone https://github.com/YOUR-USERNAME/cell-sentence-lab.git
cd cell-sentence-lab
pip install -e ".[dev]"
pytest
```

To run a notebook in Colab, open it on GitHub and replace `github.com` with
`colab.research.google.com/github` in the address bar, then point the
`YOUR-USERNAME` placeholder in the first cell at your fork.

## What is in `src/cellsentence`

| Module | Contents |
|---|---|
| `sentences.py` | Expression vectors to cell sentences and back |
| `prompts.py` | The CellGemma prompt template |
| `baselines.py` | Control, mean-shift, additive and retrieval baselines |
| `metrics.py` | Four metrics, each documented with what it hides |
| `splits.py` | Scaffold splits, and why random splits lie |
| `evaluate.py` | Replicate aggregation and multi-metric scoring |
| `toy.py` | Synthetic transcriptomics, single and combination perturbations |
| `pk.py` | Pharmacokinetic simulator, checked against its closed-form solution |
| `compare.py` | The mechanism-versus-learning harness |
| `cellgemma.py` | Wrapper for the open weights (GPU only) |

## Costs

Publishing this costs the author nothing, however many people use it, provided
four rules hold. Keep them in your fork.

1. **No Git LFS.** It is the one GitHub feature that bills the repository owner
   for other people's downloads, and forks and pulls count against the parent
   repository. Free and Pro accounts get 10 GiB of bandwidth a month. Ordinary
   files in a public repository are not metered this way. This repository uses
   no LFS.
2. **No committed data.** Notebooks generate synthetic data locally or stream
   public datasets straight to the reader's machine.
3. **No hosted service and no API keys.** Nothing to meter. The weights are
   Apache 2.0 and come from Hugging Face.
4. **Colab bills the reader.** Compute runs on whoever opens the notebook.

## Limits

- `toy.py` and `pk.py` are synthetic and friendlier than reality. Results there
  are upper bounds.
- `pk.py` is a teaching model, not regulatory-grade PBPK. Do not use it to
  choose a dose for anybody.
- `cellgemma.py` was written from published documentation and has not been run
  against the real weights by the author.
- `reconstruct_from_ranks` is a crude stand-in for the trained
  ExpressionDecoder. Do not quote numbers from it.
- The metrics are teaching reimplementations. For real scoring use Arc
  Institute's `cell-eval`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Most wanted: a Tahoe-100M streaming
loader, and results from anyone who runs notebooks 06 to 09.

## Further reading

[docs/further-reading.md](docs/further-reading.md) has the papers behind every
claim here, with DOIs.

## Licence

MIT. CellGemma itself is Apache 2.0 and is not redistributed here.
