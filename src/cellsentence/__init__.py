"""cell-sentence-lab: does a language model given a cell and a drug predict the response?

The short answer, for the one model tested here, is no — and for a reason that
is cheap to check and that standard benchmarks cannot see. Read
``docs/lessons.md`` before the code.

Everything runs on a laptop CPU with no downloads except the ``cellgemma``
helpers, which need a GPU and the open CellGemma weights. The invariance
battery in particular needs neither.

The modules eagerly imported below are the ones with no heavy dependencies.
``cellgemma`` is left out on purpose: importing it pulls torch and transformers,
which most users of this package do not want and do not need.
"""

__version__ = "0.1.0"

from . import (  # noqa: F401
    baselines,
    evaluate,
    graph,
    invariance,
    metrics,
    mocks,
    prompts,
    sentences,
    splits,
    toy,
)

__all__ = [
    "audit",
    "baselines",
    "evaluate",
    "graph",
    "invariance",
    "metrics",
    "mocks",
    "prompts",
    "sentences",
    "splits",
    "toy",
]
