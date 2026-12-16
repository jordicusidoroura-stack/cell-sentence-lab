"""cell-sentence-lab: a teaching toolkit for cell-sentence perturbation models.

Everything here runs on a laptop CPU with no downloads, except the
`cellgemma` helpers, which need a GPU and the open CellGemma weights.
"""
__version__ = "0.1.0"

from . import baselines, evaluate, metrics, prompts, sentences, splits, toy  # noqa: F401
