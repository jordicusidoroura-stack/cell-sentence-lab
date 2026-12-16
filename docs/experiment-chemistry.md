# Protocol: does CellGemma read molecular structure?

The full version of notebook 04. At the time of writing this has not been
published for CellGemma, so running it carefully is a real contribution.

## Question

CellGemma's prompt carries both a drug **name** and a **SMILES** string. Does
the model use the structure, or does it recognize the compound by name and
recall what that compound does? The two hypotheses make different predictions
about novel molecules, and nothing in the published evaluation separates them.

## Design

Three arms, identical except for the perturbation block.

| arm | drug name | SMILES |
|---|---|---|
| true | real | real |
| decoy | masked (`Compound`) | valid SMILES for a different molecule |
| none | masked (`Compound`) | line removed |

**Masking the name in the decoy and none arms is the whole experiment.** With
the real name present, the model can identify the drug without reading a single
character of structure, so a null result would be uninterpretable.

Consider adding a fourth arm: real name, decoy SMILES. If that arm tracks the
true arm, the name alone is carrying the prediction.

## Split

Bemis-Murcko scaffold split, so no scaffold appears in both training and test.
A random split leaves close analogues of each test compound in training, and
published work found retrieval scoring well under random splits and falling
below the mean baseline under scaffold splits. Report the scaffold result.

## Data

Tahoe-100M, streamed from Hugging Face rather than downloaded. Select compounds
with enough cells per condition, and record name, SMILES and concentration.
Hold out whole scaffolds.

## Controls you must include

1. **Mean-shift baseline** on the same test set. If no arm beats it, the
   comparison between arms is moot.
2. **A prompt-sanity check**: run the true arm twice with different seeds. The
   seed-to-seed difference is your noise floor. Any arm difference smaller than
   it means nothing.
3. **A positive control**: two compounds with very different known mechanisms.
   If the model cannot separate those, it is not reading structure at any
   resolution worth measuring.

## Scoring

Report all four metrics from `cellsentence.metrics`, per arm. Use a paired test
across compounds, not a comparison of means: the compounds are the unit of
replication, not the cells.

State the precision used. If you ran 4-bit on free Colab, say so. Relative
comparisons across arms survive quantization because every arm is degraded
identically; absolute values are not comparable to published numbers.

## Budget

At 512 output tokens per generation with batching, 80 compounds across 2 cell
lines with 10 control cells each, three arms, is about 4,800 generations and
under two GPU hours. Checkpoint to Drive: free Colab sessions disconnect after
roughly 90 minutes idle.

## Reporting

Both outcomes are publishable.

**True clearly beats decoy and none.** The model reads structure. Quantify how
much, and whether it survives at larger scaffold distances.

**All three alike.** The chemistry in the prompt is decorative and the model is
keying on the name or on nothing. This is the more interesting result and it
belongs in the literature, alongside the existing body of negative findings.

Pre-register which you expect before you look. It costs nothing and it is the
difference between a finding and a story.
