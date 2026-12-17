"""The regimen model: ceiling, budget, and what maintenance holds.

As everywhere in this repository, these pin shapes and internal consistency,
not quantities about the world. The parameters are illustrative.
"""

import numpy as np
import pytest

from cellsentence.regimen import (
    REGROWTH_PER_PERIOD,
    Regimen,
    deliverable_cycles,
    run_regimen,
)


def test_the_acute_ceiling_clips_rather_than_charges():
    """Above the maximum tolerated dose is undeliverable, not merely costly."""
    r = Regimen(dose_per_cycle=30.0, max_dose_per_cycle=12.0, cumulative_budget=48.0)
    assert r.delivered_dose == 12.0
    out = run_regimen(1e-4, r)
    assert out["dose_was_clipped"]
    assert out["dose_delivered"] == 12.0
    assert out["cycles_delivered"] == 4


def test_a_higher_dose_buys_fewer_cycles():
    """The budget is the whole reason dose and duration trade against each other."""
    counts = [deliverable_cycles(Regimen(dose_per_cycle=d, cumulative_budget=48.0))
              for d in (4.0, 6.0, 8.0, 12.0)]
    assert counts == sorted(counts, reverse=True)
    assert all(a >= b for a, b in zip(counts, counts[1:]))


def test_exposure_never_exceeds_the_budget():
    for dose in (3.5, 4.0, 5.0, 7.0, 11.0, 12.0):
        out = run_regimen(1e-3, Regimen(dose_per_cycle=dose, cumulative_budget=48.0))
        assert out["exposure_used"] <= 48.0 + 1e-9


def test_cross_resistance_is_not_put_in_by_hand():
    """The revertant resists the PARP inhibitor for the same reason it resists platinum.

    Restoring homologous recombination is what makes platinum survivable, and
    HR is exactly what a PARP inhibitor's lesions require. One cause, two
    resistances. Nothing in the code grants it; it falls out of the repair
    model, and this test fails if that stops being true.
    """
    out = run_regimen(1e-4, Regimen(dose_per_cycle=8.0, maintenance="parp"))
    assert out["growth_revertant_maintenance"] > 1.0, "the revertant grows under PARPi"
    assert out["growth_sensitive_maintenance"] < 1.0, "the sensitive clone does not"
    # And it is barely slowed relative to no treatment at all.
    assert out["growth_revertant_maintenance"] > 0.9 * REGROWTH_PER_PERIOD


def test_parp_maintenance_buys_little_and_hr_independent_buys_much():
    """The notebook's result, pinned.

    A maintenance agent that routes through the pathway the resistant clone
    has repaired cannot control that clone, and relapse is driven entirely by
    it. An agent whose mechanism is independent of HR is not subject to that.
    """
    base = dict(dose_per_cycle=8.0, cumulative_budget=48.0)
    none = run_regimen(1e-4, Regimen(**base, maintenance="none"))
    parp = run_regimen(1e-4, Regimen(**base, maintenance="parp"))
    indep = run_regimen(1e-4, Regimen(**base, maintenance="hr_independent"))

    assert parp["time_to_detectable"] - none["time_to_detectable"] <= 3, \
        "PARPi maintenance should buy very little against a revertant clone"
    assert np.isnan(indep["time_to_detectable"]) or \
        indep["time_to_detectable"] > parp["time_to_detectable"] + 5
    assert indep["nadir"] < parp["nadir"]


def test_induction_selects_the_revertant_clone_almost_completely():
    out = run_regimen(1e-4, Regimen(dose_per_cycle=8.0, maintenance="none"))
    end = out["cycles_delivered"]
    assert out["revertant_share"][0] == pytest.approx(1e-4)
    assert out["revertant_share"][end] > 0.9, "induction selects for what survives it"


def test_burden_is_not_capped():
    """Capping at the starting size made different outcomes look identical."""
    out = run_regimen(1e-1, Regimen(dose_per_cycle=4.0, maintenance="none"), n_periods=36)
    assert out["burden"].max() > 1.0


def test_regimen_validates_its_inputs():
    with pytest.raises(ValueError):
        Regimen(dose_per_cycle=0.0)
    with pytest.raises(ValueError):
        Regimen(dose_per_cycle=8.0, maintenance="homeopathy")
    with pytest.raises(ValueError):
        Regimen(dose_per_cycle=8.0, hr_independent_survival=0.0)
    with pytest.raises(ValueError):
        run_regimen(1.5, Regimen(dose_per_cycle=8.0))


# --- the full trajectory: two allowances, two phases, then unknown ground ---

def test_each_phase_stops_at_its_own_allowance():
    from cellsentence.regimen import PLATINUM_TOXICITY_PER_UNIT_DOSE, trajectory
    t = trajectory(1e-4, Regimen(dose_per_cycle=8.0, maintenance="parp"),
                   platinum_allowance=1.0, maintenance_allowance=1.0,
                   maintenance_toxicity_per_period=0.055)
    assert t["toxicity_platinum"][-1] <= 1.0 + 1e-9
    assert t["toxicity_maintenance"][-1] <= 1.0 + 1e-9
    assert t["induction_periods"] == int(1.0 // (8.0 * PLATINUM_TOXICITY_PER_UNIT_DOSE))
    assert t["maintenance_periods"] == int(1.0 // 0.055)
    assert t["phase"][-1] == "off treatment", "both allowances run out before the horizon"


def test_the_allowances_are_separate_accounts():
    """Finishing induction must not forbid maintenance.

    Platinum toxicity and immune-related toxicity fall on different organs by
    different mechanisms. Sharing one budget would make the model say that a
    completed course of chemotherapy rules out maintenance, which is false and
    would be an artifact of the bookkeeping.
    """
    from cellsentence.regimen import trajectory
    t = trajectory(1e-4, Regimen(dose_per_cycle=12.0, maintenance="parp"),
                   platinum_allowance=1.0, maintenance_allowance=1.0)
    assert t["toxicity_platinum"][-1] > 0.9, "the platinum allowance is spent"
    assert t["maintenance_periods"] > 0, "and maintenance still happens"


def test_a_higher_dose_shortens_induction_through_toxicity():
    from cellsentence.regimen import trajectory
    lengths = [trajectory(1e-4, Regimen(dose_per_cycle=d))["induction_periods"]
               for d in (4.0, 6.0, 8.0, 12.0)]
    assert lengths == sorted(lengths, reverse=True)


def test_zero_maintenance_allowance_means_no_maintenance():
    from cellsentence.regimen import trajectory
    t = trajectory(1e-4, Regimen(dose_per_cycle=8.0, maintenance="parp"),
                   maintenance_allowance=0.0)
    assert t["maintenance_periods"] == 0
    assert "maintenance" not in t["phase"]


def test_the_horizon_is_carried_so_it_can_be_drawn():
    """Beyond it the model extrapolates with nothing behind it (notebook 10)."""
    from cellsentence.regimen import trajectory
    t = trajectory(1e-4, Regimen(dose_per_cycle=8.0), n_periods=36, known_horizon=24)
    assert t["known_horizon"] == 24
    assert len(t["burden"]) == 37
