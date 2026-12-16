# Contributing

This is a teaching repository, so clarity counts more than cleverness.

## Most wanted

1. **A Tahoe-100M loader** for notebook 04 that streams rather than downloads.
2. **Combination perturbations** in `toy.py`, so `AdditiveBaseline` can be
   taught properly.
3. **Results from the chemistry ablation** in `docs/experiment-chemistry.md`.
   Positive or null, both are wanted. Open an issue with your split, precision,
   compound count and all four metrics.
4. **Corrections to `cellgemma.py`**, which was written from documentation and
   not run against the real weights by the author.

## Ground rules

- **Never add Git LFS**, and never commit data or weights. The Costs section of
  the README explains why: LFS bills the repository owner for other people's
  downloads. Stream or link instead.
- Every new metric or baseline needs a docstring saying what it *hides*, not
  just what it measures.
- Every new function needs a test. Run `pytest` before opening a pull request.
- Notebook prose should state what a student will be able to do afterwards.
