# cell-sentence-lab

A teaching repository for biotech and bioinformatics students on how
**cell-sentence models** predict what a drug does to a cell, and on how to tell
whether one of them actually works.

It is built around a result you will reproduce yourself in notebook 02: the
same model, on the same data, scoring either 0.95 or 0.64 depending only on how
you split the data. Learning to see that difference is the point of the course.

| | |
|---|---|
| **Prerequisites** | Python, numpy, and roughly what a transcriptome is |
| **Hardware** | Notebooks 01 and 02 run on any laptop. 03 and 04 need a GPU, and free Colab is enough |
| **Downloads** | None for 01 and 02 |
| **Cost to you** | Zero. See [Costs](#costs) |

## Start here

| Notebook | What it teaches | Hardware | Time |
|---|---|---|---|
| [01 - What is a cell sentence?](notebooks/01_cell_sentences.ipynb) | The core trick, and what it throws away | CPU | 20 min |
| [02 - The baselines that are hard to beat](notebooks/02_baselines.ipynb) | **The most important notebook here.** Why most models in this field fail, and how to catch it | CPU | 45 min |
| [03 - Running CellGemma](notebooks/03_run_cellgemma.ipynb) | Loading an 8B open model and reading its output | GPU | 30 min |
| [04 - Does it read the chemistry?](notebooks/04_does_it_read_chemistry.ipynb) | An open research question you can answer | GPU | 1-2 h |

To run in Colab, open a notebook on GitHub and replace `github.com` with
`colab.research.google.com/github` in the address bar. Then edit the
`YOUR-USERNAME` placeholder in the first cell to point at your fork.

## The idea

Single-cell RNA sequencing gives you, for each cell, how strongly each of about
20,000 genes is expressed. The cell-sentence trick is to write that down as
text: sort the genes by expression and list their names. Now a language model
can read a cell.

Give it a baseline cell plus a description of a drug, and ask it to write the
cell that results. That is the whole proposal, and it is what Cell2Sentence,
C2S-Scale and CellGemma do.

## The honest part

This field has a consistent and uncomfortable result. Between 2024 and 2026,
independent benchmarks repeatedly found that large pretrained models of
single-cell data **fail to beat very simple baselines** at predicting
perturbation responses. One study compared five foundation models and two other
deep models against deliberately simple baselines and found none consistently
better. Another found the mean of the training examples beating two published
foundation models outright. Arc Institute's open competition reported that
entries were not yet consistently beating naive baselines.

Newer models do better. CellGemma, released in December 2026, reports beating a
mean-shift baseline on all 32 of its held-out evaluations, which is real
progress on a problem where beating the average had itself been unsolved. The
margins in the hardest regimes remain small.

So this repository teaches the baselines **first**, and treats any model that
cannot beat them as not yet shown to work. That ordering is the main thing it
has to teach.

## Install

```bash
git clone https://github.com/YOUR-USERNAME/cell-sentence-lab.git
cd cell-sentence-lab
pip install -e ".[chem]"
pytest
```

`[chem]` adds RDKit, needed for scaffold splits. The GPU notebooks additionally
need `transformers`, `accelerate` and `bitsandbytes`.

## What is in `src/cellsentence`

| Module | Contents |
|---|---|
| `sentences.py` | Expression vectors to cell sentences and back |
| `prompts.py` | The CellGemma prompt template |
| `baselines.py` | Control, mean-shift, additive and retrieval baselines |
| `metrics.py` | Four metrics, each documented with what it hides |
| `splits.py` | Scaffold splits, and why random splits lie |
| `evaluate.py` | Replicate aggregation and multi-metric scoring |
| `toy.py` | Synthetic data, so lessons 01 and 02 need no downloads |
| `cellgemma.py` | Wrapper for the open weights (GPU only) |

## Costs

This repository is designed so that **publishing it costs the author nothing,
no matter how many people use it.** If you fork it, keep these four rules and
the same will be true for you.

1. **No Git LFS.** Git LFS is the one GitHub feature that bills the repository
   owner for other people's downloads: downloads count against the owner's
   bandwidth, and forks and pulls count against the parent repository. Free and
   Pro accounts get 10 GiB of bandwidth a month. Ordinary files in a public
   repository are not metered this way. So this repository uses no LFS, and
   every file in it is small text.
2. **No committed data.** Nothing large is stored here. Notebooks generate
   synthetic data locally, or stream public datasets from Hugging Face directly
   to the user's own machine.
3. **No hosted service and no API keys.** There is no server, no inference
   endpoint, nothing to meter. The model weights are Apache 2.0 and come from
   Hugging Face.
4. **Colab runs on the reader's account.** Compute is billed to whoever opens
   the notebook, on their own Google account. A thousand students cost the
   author nothing.

If you add a dataset later, link to it or stream it. The moment you `git lfs
track` a file in a popular public repository, you have taken on an
unpredictable bill.

## Limits of this repository

- The synthetic data in `toy.py` has a friendlier signal-to-noise ratio than
  real experiments. Results there are an upper bound.
- `cellgemma.py` was written from published documentation and has not been run
  against the real weights by the author. Treat your first run as a test of
  this code.
- `reconstruct_from_ranks` is a crude stand-in for the trained ExpressionDecoder
  and will score worse than the real thing. Do not quote numbers from it.
- The metrics here are teaching reimplementations. For competition-grade
  scoring use Arc Institute's `cell-eval`.

## Contributing

Issues and pull requests welcome, particularly: a Tahoe-100M loader for
notebook 04, combination perturbations in `toy.py`, and anyone who runs the
chemistry ablation and reports what they found, either way.

## Further reading

See [docs/further-reading.md](docs/further-reading.md) for the papers behind
every claim above, with DOIs.

## Licence

MIT. See [LICENSE](LICENSE). CellGemma itself is Apache 2.0 and is not
redistributed here.
