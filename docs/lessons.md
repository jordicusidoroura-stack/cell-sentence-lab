# What this repository actually taught

> **This file is shared, whole, by two repositories.**
>
> `cell-sentence-lab` asks whether a language model given a cell's expression
> and a drug can predict the response. `dna-repair-lab` is a mechanistic model
> of DNA repair, platinum and PARP inhibition. They were one repository until
> the questions turned out to need different evidence.
>
> The lessons are not split between them, because they do not divide that way:
> *the metric decides the answer* was learned on the mechanistic side and
> applies to the other, and *nothing is interpretable without a noise floor*
> was learned on the language-model side and applies to both. Each entry names
> the run that produced it, so a lesson can be traced to whichever repository
> holds that run.

Fourteen notebooks, a GPU afternoon, and four failed predictions later, the same
few lessons keep arriving by different roads. They are collected here because
each one cost something to learn and none of them is specific to this project.

Every claim below points at the run that produced it.

---

## 1. The metric decides the answer, and it decides it silently

This happened five separate times, in five unrelated places.

| where | two defensible metrics | what they said |
|---|---|---|
| notebook 02 | random split vs scaffold split | retrieval scores 0.953 or 0.637 |
| notebook 05 | weak vs strong saturation | mechanistic wins by 18 points, or loses by 16 |
| notebook 13 | Pearson delta vs MAE | chemistry adds nothing, or adds everything |
| notebook 14 | selectivity as ratio vs difference | dose higher is always better, or best at 6.00 |
| notebook 14 | progression at 1.2x nadir vs a fixed threshold | identical for every tumour, or 15 vs 6 |

None of these is a trick. Each metric is the one a competent person would
reach for. The lesson is not "pick the right metric" — it is that **a single
number reported without its alternative is not a result**, and that the
alternative has to be computed, not imagined.

The worst case in the list is the progression criterion, because it is
*scale-free*: exponential regrowth takes the same time to multiply by 1.2
whatever it starts from, so that definition cannot see a difference in scale
even in principle. A metric can be defined so that it is blind, and nothing in
the output says so.

## 2. A verdict must be computed from the numbers, never printed beside them

Two notebooks printed a conclusion that contradicted the data directly above
it. One announced "the three arms are close to 1.00, so structure does not
change the answer" over Jaccards of 0.013 and 0.039. Another blamed the
documented chat template for what was a CUDA out-of-memory error.

Both were hardcoded strings. Both were written while looking at a result that
later changed. Every verdict in this repository is now derived from the values
it reports, and the tests fail if a verdict's premise is removed.

The failure mode is specific and worth naming: **prose written beside an
output does not update when the output does.** If a sentence states a result,
it has to be generated from that result.

## 3. Nothing is interpretable without a noise floor

The chemistry ablation measured Jaccard 0.013 between arms and read as a
decisive effect. It was not interpretable at all, because greedy decoding also
drifts — and nobody had measured how much.

Adding one arm fixed it: the true prompt with the concentration written `0.50`
instead of `0.5`. Semantically identical, so whatever it scores is drift. It
scored **0.429**. Suddenly every other number had a scale: masking the compound
name scored 0.633, *above* the floor, meaning the name mattered less than
reformatting a number.

A control that costs one extra run turned an uninterpretable experiment into an
interpretable one. It should have been there from the first design.

## 4. A check that reconstructs what it checks cannot fail

Three times, in one project.

- Every notebook's `source` array was built by splitting on newlines without
  re-adding them, which the `.ipynb` format requires. The verification
  extracted each cell as `"\n".join(cell["source"])` — re-adding exactly the
  character that was missing. 133 broken cells passed a clean check, and the
  bug surfaced only when a human ran cell 1 on a real Colab runtime.
- A browser-page checker matched `y="4 3"` inside `stroke-dasharray` and
  reported a false failure.
- Fixing that checker deleted the real polyline test instead of the redundant
  one, and it then printed OK while verifying nothing.

The pattern is always the same: **the checker shares an assumption with the
thing it checks.** The only reliable cure is to verify by a different route
than the one that produced the artifact — execute the notebook in a kernel,
compare the browser model against the Python model numerically, run the thing
a user would run.

## 5. The confound hides inside what looks like the signal

The chemistry series was designed to separate structural similarity from
pharmacology. It did. But character overlap — the SMILES as literal text — had
not been measured, and it turned out to track chemical similarity closely
enough to explain most of the result.

Worse, chemistry and spelling collide in a way that is easy to describe
wrongly — and this document's first draft did. The one 4-gram separating
vorinostat from aspirin is `=O)N`, which looks like the pharmacophore. It is
the hydroxamic acid in panobinostat, but in vorinostat the same four characters
are part of the anilide, a different group entirely. The match was never
chemical. Only writing out where the substring actually occurs in each molecule
showed that, and it changed the experiment that follows from it.

Only two contrasts in the whole series were free of it: the same molecule
written another way (identical chemistry, least similar string), and vorinostat
against aspirin (near-identical strings, one shares the target). Those two
carried all the information. The other arms were decoration.

**Measure the confound before you design around it**, not after the result
looks interesting.

## 6. More data cannot supply information that is not in it

Quadrupling the population from 2000 to 8000 patients bought 4.6 points of
error. One measurement from the individual bought 19. Knowing the true
parameter outright bought less than the measurement did.

And the sharper version, from notebook 14: the informative quantity can be
present, deterministic, and **below the instrument**. The burden at nadir
equals the resistant subclone's fraction to within a constant, so depth of
response predicts durability exactly — but three revertant fractions spanning
three orders of magnitude all bottom out below a detection limit of 0.01 and
read as the same complete response.

There was no data problem and no model problem. There was a resolution problem,
and no amount of either would have fixed it.

## 7. Pre-register, and report the failures first

Four pre-registered predictions failed in this repository. Each failure taught
more than the three that held.

- The learned model did not collapse out of range — the winner **reverses**
  with saturation strength, crossing near Km ≈ 3.
- Novelty tracked the mechanistic model's error too, a confound along the dose
  axis.
- Bliss excess was four times larger in the cell being *spared*, because the
  statistic measures curvature and that cell is the one with spare capacity.
- Nadir depth predicted durability perfectly, the opposite of the prediction —
  and then could not be measured, which was the real finding.

A prediction written down beforehand converts a disappointment into a result.
Written afterwards, it converts a result into a story.

## 8. Tests and runs find different things

88 tests were green while two design faults sat in the one notebook that
cannot run without a GPU. Twenty minutes on a borrowed Colab T4 found both: a
bfloat16 compute type on a card that has no bfloat16, and a logits tensor sized
by the full prompt length against a 20,000-token gene vocabulary.

Neither was reachable by a unit test, because both live where the code meets
hardware it has never met. **The part you cannot test is the part to run by
hand**, and the fact that everything else is green is not evidence about it.

## 9. Cost is a design constraint, not an afterthought

The repository has an invariant: a public fork costs its owner nothing. No Git
LFS, no committed data, no keys, no hosted service. That constraint shaped
every decision — synthetic datasets instead of downloads, Colab badges instead
of an inference endpoint, browser-side simulation instead of a server.

The first time it was nearly broken was the proposal to deploy a GPU endpoint,
which would have made every stranger's curiosity a line on the owner's bill.
Writing the invariant down is what made that visible before anything was built.

## 10. A figure that does not say which direction is good will be read backwards

The detection-limit page plots tumour burden over time. Falling is improvement,
rising is relapse. Nothing in the figure said so, and the first person to open
it read the rising limb as the tumour disappearing — and then asked, reasonably,
why a lower dose made it disappear sooner.

The reading was exactly inverted, and the question that followed was the right
question about the wrong picture. Lower dose means a shallower nadir, which
means less ground to recover, which means the tumour is back at full size
*earlier*: interval 15 at dose 4.0 against interval 18 at dose 6.5, for the same
tumour. Worse treatment, faster relapse.

The fix was three marks that cost nothing: a `↓ less tumour is better` cue along
the axis, a shaded band showing where treatment stops, and a line at the
starting burden labelled so that touching it reads as "all the ground is back".

This repository's own figure rules require that cue whenever the axis label
leaves the good direction unclear. The rule was written down and then not
applied, which is the ordinary way rules fail. **A figure is not finished when
it is correct; it is finished when it cannot be read backwards.**

## 11. A continuous model cannot cure anyone, and will not say so

Asked why none of the curves reaches zero, the model has an embarrassing
answer: it multiplies the burden by a fraction every cycle, and a fraction of a
fraction is never zero. Swept hard enough it returns a burden of **1e-110** —
fewer cells than there are atoms in the tumour — without complaint.

The quantity that ends a tumour is **one cell**. Below that there is nothing
left to multiply. A model with no notion of the last cell has no notion of
cure, and every number it prints below that floor is arithmetic rather than
biology.

The page now draws the one-cell line, taking a burden of 1.0 as 10⁹ cells, so
the floor is visible rather than implied. At dose 6.5 the deepest nadir is
549,000 cells — five orders of magnitude above it. At dose 12.0 it is 2 cells,
and eradication becomes conceivable.

What a better model would add is stochastic extinction near that line: when the
expected number of cells falls below a few, the tumour either dies out or does
not, and which one is a coin toss. This model has no coin. It was found by a
reader asking the obvious question, which is the second time in this document
that the obvious question beat the design.

**The sharpest thing the page now shows** was invisible before the question was
asked. At dose 6.5 the resistant clone *grows during treatment*: 0.734
survival times 1.9 regrowth is 1.394 per period. So the nadir arrives before
the cycles end, and adding cycles changes nothing — 6, 9, 12, 18 and 24 cycles
all bottom out at exactly 5.489e-4. Only raising the dose until that product
drops below 1 changes the outcome. A reader who could not follow the time axis
surfaced a mechanism the author had not looked at.

## 12. An abstract placeholder deceives the novice and loses the expert

Asked whether the second agent in notebook 15 should be a generic "something
that maintains" or specifically a PARP inhibitor, the reader who had found the
previous three design faults chose the specific one, and gave the reason:
*a model that abstract becomes unreal — someone without judgement is misled by
it, and someone with judgement says it is a lie.*

That is the better instinct, and the reason is mechanical rather than
aesthetic. A generic agent has free parameters and will behave however the
argument needs. A named one inherits constraints from the mechanism already in
the model, and those constraints can contradict you.

They did. Modelled honestly, the PARP inhibitor cannot control the resistant
clone, because resistance here *is* restored homologous recombination and HR
is what the drug's lesions require. Cross-resistance appeared without being
coded, and the notebook's conclusion became narrower and more useful than the
one a placeholder would have allowed.

**A placeholder can only confirm you.** Naming the thing is what lets the model
disagree.

## 13. Draw where the model stops knowing

The regimen page shades the stretch past the model's horizon rather than
plotting confidently into it, and labels the maintenance agents by whether
they are derived or assumed. Both marks came from the same reader's sentence:
a trajectory ends in *"a certain unknown ground afterwards"*.

That is notebook 10's applicability domain, drawn instead of argued. A curve
that continues past the evidence looks exactly like a curve that does not, and
the reader cannot tell which they are looking at unless the figure says so.

The same applies within a figure, not only past its edge. In this model the
platinum and PARP arms are mechanical consequences of DNA repair; the
immune-independent agent is a number chosen to stand for something whose
mechanism never touches DNA. Drawn in the same style, with the same line
weight, they would read as equally earned. They are not, and the banner says
which is which.

**An extrapolation that is not marked is a claim.**

## 14. An axis without units still makes a claim

Asked whether the x axis was months or cycles, the honest answer was neither:
a period is a step of the model, defined circularly as the interval in which
one cycle is given and the tumour regrows by 1.9.

But unitless is not claim-free. A regrowth of 1.9 per period **implies a
doubling time of 1.08 periods**, and that implication survives having no
units. Anchor the period to a three-week cycle and the model is asserting a
23-day doubling time -- the aggressive end of what is observed in solid
tumours. A reader who takes the axis for months is not misreading the figure;
they are reading an assumption the figure never stated. For a 60-day doubling
time on three-week cycles the regrowth parameter would have to be 1.275, not
1.9.

The parameter had been called illustrative and left there for four notebooks.
Nobody had asked what it implies, which is a cheap arithmetic step and the
first thing a specialist would check.

**Every free parameter implies something testable.** Illustrative is a reason
to work out what it implies, not permission to skip it.

## 15. A model with no fitted parameter cannot be wrong, which is the problem

Three notebooks of mechanistic work carried the label "illustrative parameters"
for days without anyone asking what the label costs. It costs everything: a
model that cannot fail against the world cannot be confirmed by it either, and
every conclusion it produces is a property of the author's arithmetic until
proven otherwise.

Calibration against two usable numbers from one paper settled it. The
therapeutic-window argument and the cross-resistance result turned out to be
properties of the mechanism — they hold at both parameter sets, and the second
has independent support in the same paper's xenografts. But the most quotable
finding, a counterintuitive failed prediction that had its own lesson written
around it, **inverted**. It was an artifact of a repair capacity set five times
too small.

The ratio is worth stating plainly: of five claims checked, three survived, one
inverted and one had rested on an artifact already identified. That is roughly
what should be expected, and it is the reason to calibrate rather than to label.

**The test of a calibration is whether it was allowed to cost you something.**
This one cost a headline.

---

## The one-line version

Measure the floor, compute the verdict, check by a different road than you
built it, write the prediction down first, and say what you cannot conclude.

## 16. Published values disagree with each other, so "the" value is a choice you made

Four papers gave the quantity notebook 16 needed. The fold-difference in
BRCA2-null versus wild-type sensitivity is >10-fold in DLD-1
([Dréan 2017](https://doi.org/10.1158/1535-7163.MCT-17-0098)), 133-fold in
mouse ES cells and >1000-fold in a hamster line
([Farmer 2005](https://doi.org/10.1038/nature03445)). For cisplatin the same
drug is ~3-fold in ES cells (Farmer) and 18–28-fold in DLD-1
([Hunter 2014](https://doi.org/10.1158/1535-7163.MCT-14-0476)).

Two orders of magnitude, set by the cell system rather than by the biology the
model represents. Quoting any one of them as "the measured value" would have
been a choice presented as a fact. *(Found by reading four papers for one
number.)*

## 17. A model can be falsified by a shape, and no fit repairs it

Farmer measured both drugs in the same cells: 133-fold for a PARP inhibitor
against ~3-fold for cisplatin, a ratio of about 44 between the two
selectivities. This model sends both kinds of damage through one repair
capacity, so its IC50 ratio is identical for the two drugs by construction and
that quantity is exactly 1, at every parameter value.

The useful part is that this was found by looking for a *shape* the model must
produce, not by scoring a fit. A fit would have returned a number and a
residual; the question "can it make this shape at all?" returned no. Two drugs
sharing one pathway is the simplification that makes notebooks 14 and 15 a
single argument — and it is the thing the data rejects. *(Notebook 16.)*

## 18. The parameter you cannot measure is usually a mechanism you left out

The revertant-fraction slider was described as a parameter with no measured
value. [Loehr 2023](https://doi.org/10.1016/j.eururo.2022.09.010) found
reversion mutations in 0 of 100 patients before treatment and 39 of 100 after
progression, mostly subclonal.

So the slider has no measurable value because the quantity it names does not
exist in the form the model assumes. The model can only place a revertant clone
at the start; the data say reversions are undetectable then and arise or expand
under treatment. Looking for the number was the wrong search. *(Notebook 16.)*

## 19. "It survives calibration" means nothing until you say over what

Three conclusions were reported as surviving calibration. What that meant was
that they held at the three parameter sets written down along the way — the
invented one and two fitted ones. Two anchors cannot pin four parameters, so
the sets consistent with the data are not three points but a region.

Sweeping 20160 parameter sets leaves 1135 compatible with both anchors. Over
that region: the interior maximum holds at 94%, monotonicity at 85%,
cross-resistance at 81%, and the Bliss direction at 14%. Not one is universal,
and the cross-resistance failures are not a numerical edge — they are the whole
region where killing is weak, which the anchors permit.

And the dose at which the window peaks runs from 0.20 to 44.25, a factor of
221. The shape is robust; the number is not determined at all. A model whose
qualitative claims hold four times in five and whose quantitative claims span
two orders of magnitude is a teaching device, and saying so is the only honest
use of it. *(The sweep that should have been run before the word "survives".)*

## 20. A single curve is a claim that the parameters are known

Both interactive pages drew one curve from `vHr:8, vAlt:2, km:4, lethal:2`.
That set's IC50 ratio is 4.09, outside the 18–28-fold Hunter measures: **the
pages were drawing with parameters the published data reject**, and they had
been doing so since before there were any published values to check against.

Nothing in the drawing said so. A line on a chart carries no error bar by
default, and the reader supplies the confidence the line does not earn. So the
pages now draw the envelope of all 1135 parameter sets the anchors allow, with
the median as the line and the rejected set kept as a thin dashed curve so the
difference is visible rather than described.

The useful part was choosing what "unreliable" means, per page, as something
computed rather than shaded by eye:

- On the regimen page: the first period where the feasible region contains both
  an extinguished tumour and one above its starting size. The model there
  cannot distinguish cure from progression, and depending on the controls that
  happens as early as period 1.
- On the detection page: the first period where the region spans the detection
  threshold — the model cannot say whether the scan would show anything, which
  is that page's whole question. It is period 1 for most settings.

Two different limits, both earlier than the horizon the pages already drew as
unknown ground. The limit that was drawn was not the one that bites. *(The
pages, after the sweep in lesson 19.)*

## 21. An honest chart can still produce a false decision

The regimen page showed the band, the reliability threshold, and the rejected
parameter curve. Everything it displayed was true. A reader with full context,
actively hunting for hype, looked at it and concluded that stopping platinum
after the third round would pay — because the curve dips at period 4 and rises
to period 8.

Every element of that reading was correct. The dip is real, the rise is real,
and the rise is the revertant clone taking over: the platinum has not stopped
working, it has run out of sensitive cells to kill (revertant share 1.2% at
period 2, 59.6% at period 4, 99.95% at period 7).

The conclusion was still wrong, and the model says so loudly when asked
properly. Stopping at three and giving nothing afterwards is worse in **100%**
of compatible parameter sets, at every period. The apparent benefit is not
stopping; it is *switching* to the second agent five periods sooner — which is
a different statement, and one that rests entirely on that agent's assumed
potency: it wins in 74% of sets at a per-period survival of 0.30, 61% at 0.42,
49% at 0.50, 41% at 0.70. Nobody measured that number.

A band communicates uncertainty. A shape communicates a decision, and it does
so faster. So a page that invites a question must answer that question, in
words, rather than leaving it to be read off the curve. *(Found by a reader of
the page, not by its author.)*

## 22. "Optimal" is not a property of the model until you say optimal for what

Asked which number of platinum rounds is best, over the same feasible region,
four reasonable metrics give four different answers:

| metric | best |
|---|---|
| burden at period 24 | 6 rounds |
| burden at period 36 | 8 rounds |
| the lowest point reached | 2 rounds |
| time until visible again | 4 rounds |

This is lesson 1 again, but it matters more here, because this is the question
a reader actually wants answered and fewer rounds is better for the person
receiving them.

So the panel's output is not a winner. It is the **set of choices the data
cannot separate** — by burden at 24 that is {6, 7, 8}, by the lowest point
reached it is all of {1…8}, meaning that metric distinguishes nothing at all —
together with what each costs in toxicity. A reader can then apply their own
preference to a set that is honestly bounded, instead of reading a
recommendation off a line. *(Notebook 15's question, asked across the region.)*

## 23. When a model is unidentifiable, better measurements of the same quantity buy nothing

The obvious response to lesson 19 is to measure the anchor more precisely. It
does not work, and that is worth knowing before spending anything on it.

Narrowing the IC50 anchor from 18–28-fold to 22.9–23.1-fold barely moves the
result: 6 rounds beats 3 in 84.1% of compatible sets at the wide anchor and
80.2% at the narrow one, and three metrics still give three answers at every
width. With a *perfect* anchor — the ratio exactly 23.0 ± 0.05 — `v_hr` still
ranges from 1.87 to 80, `v_alt` across its whole range, `km` from 0.5 to 24.

One number cannot pin four parameters however precisely it is measured. The
constraint has the wrong shape, not insufficient resolution. What would help is
a *different* measurement — a time course, or the shape of a dose-response
curve — that constrains a direction this one leaves free. "Calibrate harder" is
not a plan; "measure the thing that separates these parameters" is. *(The
question behind the whole calibration exercise, finally asked the right way.)*

## 24. A name is a claim, and `CALIBRATED` was claiming too much

The module exported one parameter set called `CALIBRATED`. It was fitted to
Dréan's >10-fold anchor and gives a ratio of **49.4** — which is outside
Hunter's 18–28-fold, so the second anchor *rejects* it. The feasible region the
web pages draw, which requires 18–28, excludes it too.

So the repository held two incompatible notions of "calibrated" and the name
said which was meant nowhere. Anyone reading `CALIBRATED` would take it as
"fitted to the measurements", when it meant "fitted to one of them, and refuted
by the other". The honest fit is a factor of two away: `CALIBRATED_BOTH`, at
24.0.

The fix is only renaming, and that is the point. `CALIBRATED_PARPI_ONLY` and
`CALIBRATED_BOTH` carry the anchor in the name, and a test now asserts that a
bare `CALIBRATED` never comes back. Nothing computed differently afterwards;
what changed is that the reader can no longer be misled by an identifier.

Every lesson here so far has been about a number or a figure that claimed more
than it had. This one is about a *variable name* doing it, which is harder to
notice because names are not where anyone looks for overclaiming. *(Found by a
reader running notebook 16 in Colab and asking why a number labelled
"calibrated" sat outside the published range.)*

## 25. Sweeping a parameter is not the same as sweeping the right parameter

Notebook 14 varied `recovery` across three values and said so plainly: the
plateau "depends on a recovery rate this model does not know". Honest, and it
looked like uncertainty had been handled.

It had not. Across its plausible range, `recovery` moves the healthy-tissue
deficit by about **13 percentage points**. The repair parameters, which the
same cell held fixed, move it by **88** — seven times as much, and they are the
ones nobody measured. Meanwhile the cell reported the tumour kill as a single
figure, 6.6 orders of magnitude, when across the compatible region at the same
dose it runs from 2.5 orders to complete extinction: about two thirds of the
compatible sets wipe the tumour out and about a fifth do worse than the figure
printed.

The parameters it held fixed were the invented set, whose IC50 ratio of 4.09
both anchors reject.

So a sweep is not evidence that uncertainty was taken seriously. It is evidence
about the one axis swept, and it can make a notebook *feel* careful while the
larger uncertainty sits in the parameters that were not varied. The check that
catches it costs one line: compare the span the sweep produces against the span
the unswept parameters produce, and print the ratio. *(Found by a reader running
notebook 14 in Colab and pasting its output.)*

**And a near-miss worth recording.** Measuring that span, the tumour appeared to
vary by 300 orders of magnitude. That was the 1e-300 floating-point floor, not a
result — the same underflow caught in lesson 20, found again one step from being
written down as a finding. With the physical floor of one cell the honest answer
is 2.5 orders to extinction. A lesson learned does not stop the error recurring;
only the floor in the code does.

## 26. A test that has only ever failed is not obviously a test

The invariance battery had been used three times and had failed three things:
CellGemma, and two of the three synthetic references built to be failed. The
one that passed was written by the same hand as the battery, which proves
nothing — a battery and its mock can share a mistake.

So "CellGemma fails the battery" was still compatible with "the battery fails
everything", and nothing distinguished the two.

The fix is a **positive control that is not constructed to pass**: a model
whose invariance you can argue for before running it. Two of them, with the
invariance in different places — a Morgan fingerprint computed from the parsed
graph (in the *features*), and message passing with a sum over atoms (in the
*architecture*). Permuting atoms permutes hidden states, and a sum does not
care about order. Both give byte-identical rankings across 40 rewrites of each
molecule, and both pass every probe.

**And the control exposed two things worth more than the pass.**

The message-passing embedding is not bit-identical across spellings: it drifts
by about 1e-14, because floating-point addition is not associative and
permuting the atoms permutes the summands. The ranking is unaffected. That is
the difference between invariant *in exact arithmetic* and invariant *as
computed*, and a test now pins both halves — including an assertion that the
drift is still non-zero, so that if it ever vanishes we learn the test stopped
checking anything.

And the floor for these models is **1.000**, because they ignore the prompt's
text and parse the concentration as a number. `discriminates` then only
requires "not exactly identical", which is a weak bar. The noise floor is
informative for a stochastic model and degenerate for a deterministic one —
a limitation of the design that only a passing model could have revealed.

**What the pass does not mean.** The message-passing model has random weights
and has never been trained on anything. It knows nothing and it passes
completely. The battery tests whether a model has a molecular representation:
necessary, and nothing more. *(Notebook 18.)*

## 27. The weakest model that passes should be named for how weak it is

The battery's three synthetic references were called `molecule_reader`,
`character_reader` and `constant_model`. The first hashes an InChIKey: the same
compound always gives the same answer, two different compounds give unrelated
answers. It passes the battery correctly.

But measured against Morgan similarity over the pairs it is given, it scores
**r = −0.10**. It orders them *backwards*: the acid analogue, which is the
chemically nearest neighbour at Tanimoto 0.827, gets the lowest score of the
three. A hash of one InChIKey says nothing about a hash of another, so between
different molecules its output is noise.

It recognizes the passport, not the face. And `molecule_reader` said otherwise.
It is now `identity_reader`, with a test asserting the old name never returns
and another asserting it must *not* rank the chemically nearest pair highest —
because if it ever does, it has quietly become a chemistry model and the real
controls in `graph.py` are redundant.

**The same table says something sharper about the battery's design.**
`character_reader` scores **r = 0.998** against Morgan similarity on those same
pairs. Reading characters produces the *right* ordering, for the wrong reason:
over this pair set text overlap and structural similarity happen to agree.

So the discrimination scores cannot separate a text reader from a chemistry
reader. Only the rewrite can. That is the strongest argument for the invariance
probe being the one that decides, and it arrived as a measurement rather than
an argument — from a reader pasting notebook output and asking why a column
looked odd. *(Notebooks 17 and 18.)*

## 28. A caveat belongs where the verdict is, not in the lessons file

Lesson 26 recorded that the noise floor is degenerate for a deterministic
model: it ignores the prompt's text, answers the floor pair identically, and
the floor comes back at 1.000. `discriminates` then only requires "not exactly
identical", which is a bar almost anything clears.

That was written down and the report did not show it. A reader looking at a
`PASSES` verdict saw `discriminates: True` and nothing to say the bar had
collapsed. Recording a limitation in a file nobody reads while the output keeps
printing a clean verdict is not honesty; it is honesty filed where it does no
work.

The report now prints the caveat under the verdict whenever the floor comes
back at 1.000, names the score of the nearest non-identical pair, and says what
to read instead — the *order* of the discrimination scores against chemical
similarity, which is what lesson 27 showed actually separates the models.

**And the number it prints is the useful one.** For the message-passing
control that pair scores **0.896**: panobinostat against its carboxylic acid.
Structurally they are close, Tanimoto 0.827, and the model is right to say so.
Pharmacologically one inhibits the enzyme and the other cannot, because the
hydroxamic acid that chelates the zinc is gone.

So the positive control passes the battery and would still call a dead compound
nearly identical to an active one. That is the clearest statement of what the
battery is worth: it asks whether a model reads molecules, and reading
molecules correctly is not the same as being right about what they do.
*(Found by a reader asking "is it right now?" of an output that was right and
incomplete.)*

## 29. A verdict keyed on the size of a correlation, ignoring its sign

Notebook 06 tested dose with `abs(rho) < 0.3 -> ABANDON`, else "the assumption
survives". The measured run returned rho = -0.727 and the notebook printed that
the assumption survives.

It does not. A negative correlation means more drug gives fewer changed genes.
That is not a dose-response holding up, it is a dose-response inverted, and the
test could not tell the two apart because it threw the sign away before looking.
The p was 0.064 with n = 7, so the trend was not separable from noise either,
and the counts spanned 9.5% of their mean across a 5000-fold concentration
range: flat, with a slight backwards tilt.

A threshold on a magnitude answers "is there a relation". It does not answer "is
it the relation I predicted", and a pre-registered prediction that does not
state the direction is not pre-registered.

## 30. Five points, one of them doing all the work

The same run gave Jaccard against text overlap at Pearson r = +0.942, p = 0.016,
across five compound arms. Reported as it stands that reads as the finding of
the project: output similarity tracks text.

Leaving one arm out at a time: without `pharmacophore_removed` the correlation
falls to +0.557, p = 0.443. One arm, far out along the text axis, carries it.
The Tanimoto correlation behaves the same way, falling to -0.103 without that
same arm. With five points, neither number is a result.

What survives needs no fit and no n. The same molecule rewritten, Tanimoto
1.000, scored 0.024. A different molecule with a functional group removed,
Tanimoto 0.827, scored 0.138. The arm with the higher structural identity gave
the less similar output, and the rewritten molecule landed exactly on the score
of a different drug (0.024). That is one comparison between two measurements
against a shared floor, and no model of the data stands behind it.

Report the ordering. The correlation was the more impressive number and the
weaker evidence.

## 31. A boolean printed from a correlation over five points

The battery's report ends with three lines: `is_invariant`, `discriminates`,
and `text explains more than structure`. The first two are direct comparisons
against the run's own noise floor and are as solid as the floor is. The third
is not the same kind of thing: it compares two Pearson correlations, each over
the five non-floor pairs, and prints the winner as a bare `True`.

Measured, that comparison was +0.497 for text against +0.261 for structure, at
p = 0.394 and p = 0.671. Leaving one pair out moved the text correlation
anywhere from +0.343 to +0.995. Nothing separating those two numbers survives.

Printed in the same column as two findings that do hold, it reads as a third
finding. The report now says, where it prints that line, how many pairs it
rests on and that leaving one out swings it.

Pooling fixes it. Across the two prompt sets run on the same model, each scored
against its own floor, text gave r = +0.652 (p = 0.041) with a worst
leave-one-out of +0.629, and structure +0.379 (p = 0.280), worst +0.200. The
conclusion is the one the single run suggested. It took ten comparisons to earn
it, and the verdict line claimed it on five.

## 32. The noise floor is not a constant of the model

Two runs on the same model, the same weights and the same cosmetic change
(a concentration written `0.5` and `0.50`) gave floors of 0.524 and 0.667.
Twenty-seven per cent apart.

So a floor measured once cannot be carried to another experiment, and a score
from one prompt set cannot be compared with a score from another unless each is
expressed against the floor of its own run. The design already recomputes it
per experiment; this is the measurement showing why that was not optional.
It also means the floor itself is a quantity worth reporting, not plumbing.

## 33. Five figures in the repository, none with code that makes them

Every PNG in `docs/` was produced by a script that was run once and not kept.
No notebook saves a figure; nothing in the repository regenerates any of them.
They could not be checked, reproduced, or corrected when the model changed.

That last one is not hypothetical. `synthetic_lethality.png` was drawn with the
parameter set this repository later rejected: lesson 24 renamed it
`CALIBRATED_PARPI_ONLY` because its ratio of 49.4 falls outside the published
18 to 28. The figure's headline number, a maximum selectivity of 0.78, is not
what the accepted set gives — that is 0.86, at a dose of 1.05 rather than 6.
So the picture in the repository contradicted the calibration section of its
own README, and a reader would have believed the picture.

It also printed the tumour kill as 6.6 orders of magnitude. Across the 1135
compatible sets at the dose the model itself calls most selective, the kill
runs from 2.1 to 54 orders, median 13: 9% of sets do worse than the printed
figure and 40% drive the tumour to the solver's floor.

`scripts/make_figures.py` now draws it from the package, and the panel states
the range. The other four figures are still orphans, and the README says so
rather than passing them off as reproducible.

A figure is a claim. If no committed code produces it, it is a claim with no
method, and it will go on being believed after the method that made it has been
retracted.
