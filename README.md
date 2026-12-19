# cell-sentence-lab

**Does a language model, given a cell's gene expression and a drug, predict
what the cell does next?**

The question started as an analogy. Give a language model enough context and it
continues the text: *"En un lugar de la Mancha…"* → *"de cuyo nombre no quiero
acordarme."* A cell's expression profile can be written as text — a list of
gene names in order of how strongly they are expressed. Add a drug. Does the
model continue *that* text correctly?

This repository is the attempt to find out, and so far the answer is no, for
one specific and checkable reason.

---

## The result

`google/cellgemma-e4b`, run on a T4, **does not have a molecular
representation**. Rewrite a compound's SMILES string — the same molecule, same
InChIKey, same stereochemistry, drawn from the other end — and the model's
prediction changes as though you had given it a different compound.

| arm | similarity to the original |
|---|---|
| noise floor (identical prompt, `0.5` vs `0.50`) | **0.429** |
| the same molecule, rewritten | **0.026** |

0.026 is not merely low. It is *below the floor*: the model treated a
rewriting of one compound as a larger change than asking it the same question
twice. Across the arms, its similarity tracked character 4-gram overlap at
r = 0.832.

**What this rules out.** Not "the model is bad." It rules out anything
downstream that needs the model to generalize to a compound it has not seen
spelled that way — which is the reason to give a model a structure at all.

**What it does not rule out.** The model may be useful where the compounds are
fixed and known. The test is narrow on purpose.

---

## The battery

The test above is packaged to run against **any** model, not just this one:
`src/cellsentence/invariance.py`, with notebook `17_invariance_battery.ipynb`.
Anything that maps a prompt to a ranked list of strings can be measured.

It rests on two ideas that are easy to get wrong:

**A noise floor, first.** A similarity of 0.63 means nothing on its own. The
battery runs one pair that is semantically identical and differs only in a
trailing zero, and reads every other score against what that returns. Without
it, the battery refuses to render a verdict rather than printing a number that
cannot be interpreted.

**Two probes, not one.** A model that returns the same answer for everything
passes an invariance test perfectly. So the battery also requires that
different molecules get different answers, and the verdict needs both:

| | invariant | discriminates | verdict |
|---|---|---|---|
| reads molecules | ✓ | ✓ | passes |
| reads characters | ✗ | ✓ | reads characters |
| says one thing | ✓ | ✗ | insensitive to everything |

Three reference models in `src/cellsentence/mocks.py` produce exactly those
three outcomes, and the test suite requires the battery to tell them apart. A
battery that cannot fail is not measuring anything.

And a battery that has only ever failed things is not obviously a battery
either, so `src/cellsentence/graph.py` holds two **positive controls** whose
invariance can be argued for before running them: a Morgan fingerprint computed
from the parsed graph, and message passing with a sum over atoms. Both give
byte-identical rankings across 40 rewrites of each molecule and pass every
probe (notebook 18).

The message-passing control has **random weights and has never been trained on
anything**. It knows nothing and it passes completely. That is what the
battery's verdict is worth: it tests whether a model has a molecular
representation, which is necessary and nothing more.

---

## Layout

```
src/cellsentence/
  sentences.py    expression vectors ↔ rank-ordered gene text
  prompts.py      the documented chat wrapper; do not add a system prompt
  cellgemma.py    the runner, the ablation arms, the graded SMILES series
  invariance.py   the battery
  mocks.py        three reference models, so the battery can fail
  graph.py        two graph-reading controls, so it can also pass
  baselines.py    what to beat before claiming the model learned anything
  evaluate.py     metrics.py  splits.py  toy.py

notebooks/
  01  expression as text, and what the encoding throws away
  02  baselines
  03  running CellGemma            ┐
  04  does it read chemistry?      │ need a GPU
  04b structure versus pharmacology│ and the weights
  06  dose   07 context   08 retrieval   09 decoder bottleneck ┘
  17  the invariance battery  ← runs on a CPU, no model needed
  18  the positive control: two models that read the graph
```

Every notebook ends with a section called **Reading this notebook's output**,
which says what counts as working, what counts as broken, and what counts as
not concludable. They were written before the runs.

```bash
pip install -e ".[dev]"
pytest
jupyter lab notebooks/17_invariance_battery.ipynb
```

No data is committed, no weights, no keys. A fork costs its owner nothing.

---

## The other half

This repository was split out of a larger one. The mechanistic half —
a model of DNA repair, platinum, PARP inhibition and resistance in BRCA2-mutant
cells — now lives in **`dna-repair-lab`**. The two questions needed different
evidence and different ways of being wrong, so they are now separate.

They share one file, kept whole in both: **`docs/lessons.md`**, which is where
the actual output of this project lives. Twenty-three entries, each pointing at
the run that produced it. A sample:

- *The metric decides the answer.* Five separate instances.
- *Nothing is interpretable without a noise floor.*
- *A check that reconstructs what it checks cannot fail.*
- *The confound hides inside the signal.*
- *A model with no fitted parameter cannot be wrong, which is the problem.*
- *A single curve is a claim that the parameters are known.*
- *An honest chart can still produce a false decision.*

Read `docs/lessons.md` before the code.

---

## Not medical information

Nothing here is clinical advice, and nothing here has been validated for any
clinical use. The compounds appear as test inputs for a model's chemistry
handling, not as treatments.

MIT licensed.
