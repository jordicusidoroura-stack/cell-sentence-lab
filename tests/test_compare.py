import numpy as np
import pytest

from cellsentence.compare import LearnedAUC, MechanisticAUC, dose_split, run_comparison
from cellsentence.pk import make_population


def test_dose_split_separates_by_dose():
    dose = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    tr, te, cut = dose_split(dose, quantile=0.7)
    assert dose[tr].max() < cut <= dose[te].min()
    assert len(tr) + len(te) == len(dose)


def test_mechanistic_recovers_allometric_exponents_in_linear_world():
    """With linear truth the fit should land near the generator's 0.75 exponents."""
    pop = make_population(n=300, seed=2, saturable=False)
    m = MechanisticAUC().fit(pop["dose"], pop["weight"], pop["gfr"], pop["age"], pop["auc"])
    _, gfr_exp, weight_exp = m.coef_
    assert gfr_exp == pytest.approx(0.75, abs=0.15)
    assert weight_exp == pytest.approx(0.75, abs=0.25)


def test_mechanistic_is_linear_in_dose():
    pop = make_population(n=40, seed=0, saturable=False)
    m = MechanisticAUC().fit(pop["dose"], pop["weight"], pop["gfr"], pop["age"], pop["auc"])
    one = m.predict([100.0], [70.0], [90.0], [50.0])
    two = m.predict([200.0], [70.0], [90.0], [50.0])
    assert two[0] == pytest.approx(2.0 * one[0], rel=1e-9)


def test_mechanistic_rejects_nonpositive_auc():
    with pytest.raises(ValueError):
        MechanisticAUC().fit([1.0], [70.0], [90.0], [50.0], [0.0])


def test_learned_cannot_extrapolate_beyond_training_doses():
    """A tree ensemble's prediction flattens outside the training range."""
    pop = make_population(n=120, seed=3, saturable=False, dose_range=(10.0, 100.0))
    m = LearnedAUC().fit(pop["dose"], pop["weight"], pop["gfr"], pop["age"], pop["auc"])
    far = m.predict([100.0, 400.0, 4000.0], [70.0] * 3, [90.0] * 3, [50.0] * 3)
    assert far[1] == pytest.approx(far[2], rel=1e-6)   # identical far outside range


def test_null_world_mechanistic_does_not_lose_on_extrapolation():
    """The harness check: with linear truth the correctly specified model must win."""
    pop = make_population(n=250, seed=7, saturable=False)
    out = run_comparison(pop)
    extrap = {r["model"]: r for r in out["rows"] if r["setting"].startswith("extrapolation")}
    assert extrap["mechanistic"]["mape_%"] < extrap["learned"]["mape_%"], (
        "with a correctly specified mechanism the mechanistic model must win "
        "out of range; if it does not, the harness is wrong"
    )


def test_comparison_returns_four_rows():
    pop = make_population(n=60, seed=0)
    out = run_comparison(pop)
    assert len(out["rows"]) == 4
    assert {r["setting"] for r in out["rows"]} == {
        "interpolation (random doses)", "extrapolation (high doses held out)"}
