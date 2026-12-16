"""Invariants of the repair model.

These check the model's internal consistency and the shapes it is built to
reproduce. None of them checks a number against a measurement, because the
parameters are illustrative. A test here failing means the model contradicts
itself or no longer shows the shape the notebook explains.
"""

import numpy as np
import pytest

from cellsentence.repair import (
    RepairParams,
    bliss_excess,
    cumulative_toll,
    lesion_load,
    lethal_lesions,
    repair_flux,
    simulate_reversion,
    survival,
    therapeutic_window,
)


def test_no_dose_no_death():
    assert float(survival(0.0, hr_functional=True)) == 1.0
    assert float(survival(0.0, hr_functional=False)) == 1.0


def test_survival_is_monotone_in_dose():
    doses = np.linspace(0, 30, 200)
    for hr in (True, False):
        s = survival(doses, hr_functional=hr)
        assert np.all(np.diff(s) <= 1e-12), "survival must not rise with dose"


def test_repair_never_exceeds_the_damage():
    """Without the cap, low-dose cells would repair lesions they do not have."""
    lesions = np.linspace(0, 40, 300)
    for hr in (True, False):
        flux, via_backup = repair_flux(lesions, hr_functional=hr)
        assert np.all(flux <= lesions + 1e-12)
        assert np.all(via_backup <= flux + 1e-12)
        assert np.all(flux >= -1e-12)


def test_lethal_lesions_are_never_negative():
    doses = np.linspace(0, 40, 300)
    for hr in (True, False):
        for parp in (False, True):
            assert np.all(lethal_lesions(doses, hr, parp=parp) >= -1e-12)


def test_losing_hr_is_the_only_difference_and_it_always_hurts():
    doses = np.linspace(0.5, 30, 100)
    assert np.all(survival(doses, False) < survival(doses, True))


def test_parp_inhibition_only_adds_lesions():
    assert float(lesion_load(5.0, parp=True)) > float(lesion_load(5.0, parp=False))
    assert float(survival(5.0, True, parp=True)) < float(survival(5.0, True, parp=False))


def test_ratio_rises_but_the_difference_peaks():
    """The two selectivity metrics disagree, and that is the point of panel A.

    The ratio keeps rising until repair saturates in both cell types. The
    difference -- normal tissue kept per unit of tumour killed -- has an
    interior maximum, because at high dose both populations are dead.
    """
    w = therapeutic_window(np.linspace(0, 40, 400))
    assert np.all(np.diff(w["ratio"]) >= -1e-9), "the ratio should not fall"
    i = int(np.argmax(w["difference"]))
    assert 0 < i < len(w["doses"]) - 1, "the difference must peak inside the range"
    assert w["difference"][-1] < 0.5 * w["best_difference"], "and fall away at high dose"


def test_window_is_zero_at_both_ends():
    w = therapeutic_window(np.array([0.0, 200.0]))
    assert w["difference"][0] == pytest.approx(0.0, abs=1e-9)
    assert w["difference"][1] == pytest.approx(0.0, abs=1e-6)


def test_bliss_excess_measures_curvature_not_benefit():
    """A cell with spare capacity shows the larger excess, which is a trap.

    The HR-proficient cell sits on the flat part of the saturation curve, so a
    combination that pushes it past the knee looks strongly synergistic by
    Bliss. The HR-deficient cell is already saturated, so the same addition is
    nearly linear and scores lower -- while dying far more. This test pins the
    counterintuitive direction so nobody "fixes" it, and the notebook explains
    it as a failed prediction.
    """
    deficient = bliss_excess(6.0, hr_functional=False)
    proficient = bliss_excess(6.0, hr_functional=True)
    assert proficient > deficient
    # What actually matters clinically is absolute survival under the combination.
    assert float(survival(6.0, False, parp=True)) < float(survival(6.0, True, parp=True))


def test_parp_alone_is_far_more_lethal_without_hr():
    """Synthetic lethality: the drug is nearly harmless until the pathway is gone."""
    s_prof = float(survival(0.0, hr_functional=True, parp=True))
    s_def = float(survival(0.0, hr_functional=False, parp=True))
    assert s_prof > 0.8, "PARP inhibition alone should barely touch a normal cell"
    assert s_def < 0.5, "and should kill a cell that cannot use HR"


def test_the_true_nadir_tracks_the_revertant_fraction():
    """The prediction this notebook made, and got wrong, in its honest form.

    Pre-registered: nadir depth would not predict durability. In the model it
    predicts it almost exactly -- the surviving burden at nadir IS the
    revertant subclone, to within a constant. Pinned here because it is the
    premise of the next test.
    """
    runs = {f: simulate_reversion(f, dose=8.0) for f in (1e-4, 1e-3, 1e-2, 1e-1)}
    fractions = np.array(list(runs))
    nadirs = np.array([r["nadir"] for r in runs.values()])
    ratios = nadirs / fractions
    assert np.allclose(ratios, ratios[0], rtol=1e-2), "nadir is proportional to the fraction"


def test_below_the_detection_limit_the_nadir_carries_no_information():
    """Panel C, as rescued. The information exists and cannot be measured.

    Revertant fractions spanning three orders of magnitude bottom out below
    anything observable, so they read as the same complete response, while
    their times to progression differ. This is the same wall as notebook 12:
    the quantity that would answer the question is not in the data available.
    """
    runs = {f: simulate_reversion(f, dose=8.0, detection_limit=0.01)
            for f in (1e-4, 1e-3, 1e-2)}
    observed = np.array([r["observed_nadir"] for r in runs.values()])
    ttds = np.array([r["time_to_detectable"] for r in runs.values()])
    assert all(r["below_detection"] for r in runs.values())
    assert np.allclose(observed, observed[0]), "every one reads as the same nadir"
    assert np.nanmax(ttds) - np.nanmin(ttds) >= 2.0, "yet they become detectable later"
    assert ttds[0] >= ttds[-1], "more revertants, detectable sooner"


def test_a_metric_can_be_defined_so_that_it_cannot_see():
    """Progression measured against the nadir is scale-free, so it is blind.

    Exponential regrowth needs the same time to multiply by 1.2 whatever it
    starts from. Measured that way, revertant fractions spanning three orders
    of magnitude progress at the identical interval. Measured against a fixed
    threshold, they separate. Same simulation, same tumours, opposite reading.
    """
    runs = [simulate_reversion(f, dose=8.0) for f in (1e-4, 1e-3, 1e-2)]
    relative = np.array([r["time_to_progression"] for r in runs])
    absolute = np.array([r["time_to_detectable"] for r in runs])
    assert np.allclose(relative, relative[0]), "the relative metric sees nothing"
    assert np.nanmax(absolute) - np.nanmin(absolute) >= 2.0, "the fixed one does"


def test_revertant_subclone_is_selected_for():
    r = simulate_reversion(1e-3, dose=8.0)
    assert r["revertant_share"][-1] > r["revertant_share"][0]
    assert r["survival_revertant"] > r["survival_sensitive"]


def test_reversion_rejects_an_impossible_fraction():
    with pytest.raises(ValueError):
        simulate_reversion(1.5, dose=8.0)


def test_the_toll_accumulates_while_the_tumour_falls_faster():
    t = cumulative_toll(dose=8.0, n_cycles=6)
    assert t["tumour"][-1] < t["normal_tissue"][-1], "the window is real"
    assert t["normal_tissue"][-1] < 1.0, "but healthy tissue still pays"
    assert np.all(np.diff(t["tumour"]) <= 1e-12)


def test_full_recovery_means_no_cumulative_toll():
    t = cumulative_toll(dose=8.0, n_cycles=6, recovery=1.0)
    assert t["normal_tissue"][-1] == pytest.approx(1.0, abs=1e-9)


def test_parameters_are_validated():
    with pytest.raises(ValueError):
        RepairParams(v_hr=-1.0)
    with pytest.raises(ValueError):
        RepairParams(misrepair_fraction=1.5)
    with pytest.raises(ValueError):
        RepairParams(lethal_scale=0.0)
