import numpy as np
import pytest

from cellsentence.metrics import de_overlap, mae, pearson_delta, perturbation_discrimination


def test_pearson_perfect_and_inverted():
    x = np.array([1.0, -2.0, 3.0, 0.5])
    assert pearson_delta(x, x) == pytest.approx(1.0)
    assert pearson_delta(x, -x) == pytest.approx(-1.0)


def test_pearson_ignores_amplitude():
    x = np.array([1.0, -2.0, 3.0])
    assert pearson_delta(x * 0.01, x) == pytest.approx(pearson_delta(x * 100, x))


def test_pearson_constant_input_is_zero_not_nan():
    assert pearson_delta(np.zeros(5), np.arange(5.0)) == 0.0


def test_mae_basic():
    assert mae([1.0, 2.0], [1.0, 4.0]) == pytest.approx(1.0)


def test_de_overlap_identical_and_disjoint():
    a = np.array([5.0, 4.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 5.0, 4.0])
    assert de_overlap(a, a, k=2) == pytest.approx(1.0)
    assert de_overlap(a, b, k=2) == pytest.approx(0.0)


def test_discrimination_perfect_is_zero():
    true = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert perturbation_discrimination(true, true) == pytest.approx(0.0)


def test_discrimination_identical_predictions_score_at_chance_or_worse():
    true = np.array([[3.0, 0.0], [0.0, 3.0], [-3.0, 0.0], [0.0, -3.0]])
    flat = np.zeros_like(true)          # the classic failure mode
    assert perturbation_discrimination(flat, true) >= 0.4


def test_discrimination_needs_two():
    with pytest.raises(ValueError):
        perturbation_discrimination(np.zeros((1, 3)), np.zeros((1, 3)))
