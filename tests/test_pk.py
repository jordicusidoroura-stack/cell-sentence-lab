import numpy as np
import pytest

from cellsentence.pk import (
    PKParams,
    auc,
    concentration_analytic,
    emax_effect,
    make_population,
    simulate,
)


def test_numerical_matches_closed_form():
    """The solver must agree with the analytical solution it can be checked against."""
    p = PKParams(CL=5.0, V1=30.0)
    out = simulate(p, dose=100.0, t_end=24.0, n_points=200)
    expected = concentration_analytic(100.0, 5.0, 30.0, out["t"])
    assert np.allclose(out["concentration"], expected, rtol=1e-6, atol=1e-9)


def test_mass_is_conserved():
    p = PKParams(CL=4.0, V1=25.0, Q=3.0, V2=40.0)
    out = simulate(p, dose=250.0, t_end=48.0)
    total = out["amount_central"] + out["amount_peripheral"] + out["amount_eliminated"]
    assert np.allclose(total, 250.0, rtol=1e-6, atol=1e-6)


def test_linear_auc_approaches_dose_over_clearance():
    p = PKParams(CL=5.0, V1=30.0)
    out = simulate(p, dose=100.0, t_end=400.0, n_points=4000)
    assert auc(out["t"], out["concentration"]) == pytest.approx(100.0 / 5.0, rel=1e-3)


def test_saturation_makes_exposure_superlinear():
    """Doubling the dose should more than double AUC once elimination saturates."""
    p = PKParams(CL=5.0, V1=30.0, Vmax=40.0, Km=8.0)
    low = simulate(p, dose=100.0, t_end=400.0, n_points=4000)
    high = simulate(p, dose=800.0, t_end=400.0, n_points=4000)
    ratio = auc(high["t"], high["concentration"]) / auc(low["t"], low["concentration"])
    assert ratio > 8.5, f"expected super-linear exposure, got ratio {ratio:.2f}"


def test_linear_model_is_dose_proportional():
    p = PKParams(CL=5.0, V1=30.0)
    low = simulate(p, dose=100.0, t_end=400.0, n_points=4000)
    high = simulate(p, dose=800.0, t_end=400.0, n_points=4000)
    ratio = auc(high["t"], high["concentration"]) / auc(low["t"], low["concentration"])
    assert ratio == pytest.approx(8.0, rel=1e-3)


def test_emax_saturates_and_is_monotone():
    c = np.array([0.0, 1.0, 2.0, 10.0, 1000.0])
    e = emax_effect(c, emax=100.0, ec50=2.0)
    assert e[0] == 0.0
    assert np.all(np.diff(e) > 0)
    assert e[2] == pytest.approx(50.0)
    assert e[-1] < 100.0 and e[-1] > 99.0


def test_bad_parameters_raise():
    with pytest.raises(ValueError):
        PKParams(CL=-1.0, V1=10.0)
    with pytest.raises(ValueError):
        PKParams(CL=1.0, V1=10.0, Vmax=5.0)        # Km missing
    with pytest.raises(ValueError):
        simulate(PKParams(CL=1.0, V1=10.0), dose=0.0)


def test_population_is_reproducible_and_plausible():
    a = make_population(n=12, seed=4)
    b = make_population(n=12, seed=4)
    assert np.allclose(a["auc"], b["auc"])
    assert (a["auc"] > 0).all() and (a["cmax"] > 0).all()
    assert (a["peak_effect"] <= 100.0).all()


def test_population_saturable_flag_changes_exposure():
    """Saturable truth must give higher exposure than linear truth at the same doses."""
    lin = make_population(n=20, seed=1, saturable=False)
    sat = make_population(n=20, seed=1, saturable=True)
    assert np.allclose(lin["dose"], sat["dose"])
    assert (sat["auc"] > lin["auc"] * 0.99).all()
    assert sat["auc"].mean() > lin["auc"].mean()


def test_truncated_window_biases_apparent_clearance():
    """A documented artifact: short integration windows understate exposure.

    Kept as a test because the capstone's default (t_end=240) exists to avoid
    it, and a future change to that default should break this test loudly.
    """
    short = make_population(n=40, seed=11, saturable=False, t_end=48.0)
    full = make_population(n=40, seed=11, saturable=False, t_end=240.0)
    assert (short["auc"] <= full["auc"] * 1.001).all()
    # apparent clearance is biased upward when the window is too short
    assert np.mean(short["dose"] / short["auc"]) > np.mean(full["dose"] / full["auc"])


def test_age_effect_lowers_clearance_in_the_old():
    """An in-domain misspecification knob: clearance falls with age beyond GFR."""
    flat = make_population(n=200, seed=5, age_effect=0.0)
    aged = make_population(n=200, seed=5, age_effect=0.8)
    old = flat["age"] > np.median(flat["age"])
    assert np.allclose(flat["age"], aged["age"])
    assert aged["cl"][old].mean() < flat["cl"][old].mean()
    assert aged["auc"][old].mean() > flat["auc"][old].mean()
