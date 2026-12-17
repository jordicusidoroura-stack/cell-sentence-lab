"""The pages carry a copy of the feasible region, and a copy can drift.

The numbers themselves are checked against the Python model by
``scripts/verify_band_js.py``, which runs the page's own JavaScript. These
tests check the cheaper things that can still go wrong silently: the two pages
disagreeing with each other, the block falling out of step with the script that
generates it, and a future edit quietly going back to drawing one curve as if
it were the answer.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web"
PAGES = ["regim-complet.ca.html", "llindar-deteccio.ca.html"]


def embedded(text: str) -> str:
    m = re.search(r"const FEASIBLE = \[.*?\];", text, re.S)
    assert m, "the page has no feasible-region block"
    return m.group(0)


def test_both_pages_carry_the_same_feasible_region():
    blocks = {p: embedded((WEB / p).read_text()) for p in PAGES}
    first = blocks[PAGES[0]]
    for page, block in blocks.items():
        assert block == first, f"{page} has drifted from {PAGES[0]}"


def test_the_pages_match_the_generated_file():
    generated = WEB / "feasible.js"
    if not generated.exists():
        pytest.skip("web/feasible.js not present in this checkout")
    assert embedded(generated.read_text()) == embedded((WEB / PAGES[0]).read_text()), (
        "regenerate with: python3 scripts/make_feasible.py > web/feasible.js"
    )


@pytest.mark.parametrize("page", PAGES)
def test_the_page_draws_a_band_and_not_a_line(page):
    """No page may present one parameter set's curve as the answer.

    This is the change these tests exist to protect. The anchors leave four
    parameters free, so a single curve is a choice by whoever drew it, and the
    page has to say so.
    """
    text = (WEB / page).read_text()
    assert "FEASIBLE" in text
    assert "P_INVENTAT" in text, "the rejected parameter set must be named as rejected"
    assert "llindarFiabilitat" in text, "the reliability threshold must be computed"
    assert "rebutja" in text, "the page must say the invented parameters are rejected"


@pytest.mark.parametrize("page", PAGES)
def test_most_of_the_grid_is_rejected_by_the_anchors(page):
    text = (WEB / page).read_text()
    sets = re.findall(r"\[[\d.,]+\]", embedded(text))
    assert len(sets) == 1135, f"{page} carries {len(sets)} parameter sets"
    total = int(re.search(r"const FEASIBLE_TOTAL = (\d+);", text).group(1))
    assert len(sets) / total < 0.1, "the anchors should reject most of the grid"


@pytest.mark.parametrize("page", PAGES)
def test_the_band_is_floored_at_one_cell(page):
    """Without the floor the lower edge reaches 1e-118, which is not a cure.

    That number is float underflow, and drawn on a log axis it reads as a
    confident claim of extinction many orders of magnitude below one cell.
    """
    text = (WEB / page).read_text()
    assert "UNA_CELLULA" in text
    assert re.search(r"Math\.max\(c\[i\], UNA_CELLULA\)", text), (
        "the envelope must clamp at one cell"
    )


def test_the_cycles_panel_offers_more_than_one_metric():
    """The panel's point is that the metric decides the winner.

    If a future edit hard-codes one metric, the panel starts answering "how
    many rounds" with a number, which is the thing lesson 22 says it cannot do.
    """
    text = (WEB / "regim-complet.ca.html").read_text()
    assert "METRIQUES" in text
    for key in ("b24", "b36", "nadir", "visible"):
        assert f"{key}:" in text or f'"{key}"' in text, key
    assert "indistingibles" in text, "the indistinguishable set must be computed"


def test_the_cycles_panel_shows_the_toxicity_of_each_choice():
    """Fewer rounds is better for the person receiving them, so the cost is shown."""
    text = (WEB / "regim-complet.ca.html").read_text()
    assert "quota de toxicitat" in text
