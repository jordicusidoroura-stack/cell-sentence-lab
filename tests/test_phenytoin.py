import numpy as np
import pytest

from cellsentence.phenytoin import (
    KM_MG_PER_L,
    VMAX_70KG_MG_PER_DAY,
    dose_for_target,
    make_phenytoin_population,
    steady_state_concentration,
    vmax_for_weight,
)


def test_published_constants_unchanged():
    """These are literature values. A change here must be a deliberate citation change."""
    assert VMAX_70KG_MG_PER_DAY == 415.0      # Grasela 1983
    assert KM_MG_PER_L == 5.7                 # Grasela 1983


def test_vmax_scales_allometrically_and_matches_reference_at_70kg():
    assert vmax_for_weight(70.0) == pytest.approx(415.0)
    assert vmax_for_weight(140.0) == pytest.approx(415.0 * 2 ** 0.6)


def test_steady_state_matches_the_closed_form():
    vmax, km, R = 415.0, 5.7, 300.0
    assert steady_state_concentration(R, vmax, km) == pytest.approx(km * R / (vmax - R))


def test_dose_and_concentration_are_inverses():
    vmax = 415.0
    for target in (5.0, 10.0, 15.0, 20.0):
        R = dose_for_target(target, vmax)
        assert steady_state_concentration(R, vmax) == pytest.approx(target, rel=1e-9)
        assert R < vmax                      # every concentration has a dose below Vmax


def test_no_steady_state_at_or_above_vmax():
    assert np.isinf(steady_state_concentration(415.0, 415.0))
    assert np.isinf(steady_state_concentration(500.0, 415.0))


def test_the_clinical_trap_small_dose_rise_large_concentration_rise():
    """The reason phenytoin needs therapeutic drug monitoring."""
    vmax = 415.0
    c300 = steady_state_concentration(300.0, vmax)
    c400 = steady_state_concentration(400.0, vmax)
    assert c300 == pytest.approx(14.9, abs=0.3)          # inside 10-20 mg/L
    assert c400 > 50.0                                    # frankly toxic
    assert (c400 / c300) > 4 * (400.0 / 300.0)            # grossly disproportionate


def test_nearly_linear_well_below_vmax():
    vmax = 415.0
    ratio = steady_state_concentration(100.0, vmax) / steady_state_concentration(50.0, vmax)
    assert 2.0 < ratio < 2.4          # close to proportional, but already not exactly


def test_population_is_reproducible_and_flags_no_steady_state():
    a = make_phenytoin_population(n=120, seed=3)
    b = make_phenytoin_population(n=120, seed=3)
    assert np.allclose(a["css_mg_per_l"], b["css_mg_per_l"], equal_nan=True)
    assert a["n_no_steady_state"] == int(np.isinf(a["css_mg_per_l"]).sum())
    assert a["in_therapeutic_range"].sum() > 0


def test_negative_inputs_raise():
    with pytest.raises(ValueError):
        steady_state_concentration(-1.0, 415.0)
    with pytest.raises(ValueError):
        dose_for_target(-1.0, 415.0)
