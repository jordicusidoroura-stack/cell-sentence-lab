import numpy as np
import pytest

from cellsentence.sentences import (
    mean_shift_profile,
    parse_residual_tokens,
    reconstruct_from_ranks,
    to_cell_sentence,
)

GENES = np.array(["tp53", "myc", "actb", "gapdh"], dtype=object)


def test_sentence_is_descending_and_uppercase():
    s = to_cell_sentence([1.0, 5.0, 0.0, 3.0], GENES)
    assert s == "MYC GAPDH TP53"


def test_zero_and_negative_genes_are_dropped():
    assert to_cell_sentence([0.0, -2.0, 0.0, 0.0], GENES) == ""


def test_top_k_truncates():
    assert to_cell_sentence([1.0, 5.0, 2.0, 3.0], GENES, top_k=2) == "MYC GAPDH"


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        to_cell_sentence([1.0, 2.0], GENES)


def test_mean_shift_floors_at_zero():
    out = mean_shift_profile([1.0, 1.0], [-5.0, 2.0])
    assert np.allclose(out, [0.0, 3.0])


def test_parse_tokens_keeps_order_and_dedupes():
    up, down = parse_residual_tokens("+MYC -TP53 +ACTB +MYC junk -")
    assert up == ["MYC", "ACTB"]
    assert down == ["TP53"]


def test_reconstruct_respects_direction_and_floor():
    ctrl = np.array([0.0, 10.0, 10.0, 10.0])
    pred, lfc = reconstruct_from_ranks(["MYC"], ["TP53"], GENES, ctrl)
    assert pred[1] > ctrl[1]          # MYC up
    assert pred[0] == 0.0             # TP53 down but floored at zero
    assert pred[2] == ctrl[2]         # unnamed gene unchanged
    assert np.allclose(pred - ctrl, lfc)
