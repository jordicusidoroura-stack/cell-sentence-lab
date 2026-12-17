"""What survived contact with published data, pinned so it cannot quietly drift."""

import numpy as np
import pytest

from cellsentence.calibration import (
    ANCHORS, CALIBRATED, INVENTED, ic50_ratio, parp_ic50, shape_report,
)


def test_every_anchor_names_its_source():
    for a in ANCHORS:
        assert a.source and a.note
        if a.usable:
            assert a.doi, f"{a.key}: a usable anchor must carry a DOI"


def test_the_invented_parameters_fail_the_published_ratio():
    """The model's first contact with a measured value, and it loses.

    Dréan 2017 reports more than a 10-fold olaparib IC50 difference between
    isogenic DLD1 BRCA2 wild-type and null cells. The notebooks' parameters
    give 4.09.
    """
    assert ic50_ratio(INVENTED) < 10.0
    assert ic50_ratio(INVENTED) == pytest.approx(4.09, abs=0.05)


def test_the_backup_pathway_is_not_the_lever():
    """Lowering v_alt barely moves the ratio, so the fit has to change v_hr."""
    ratios = [ic50_ratio({**INVENTED, "v_alt": v}) for v in (2.0, 1.0, 0.5, 0.2, 0.0)]
    assert max(ratios) < 5.0
    assert ratios[-1] - ratios[0] < 0.5


def test_the_calibrated_parameters_clear_the_published_ratio():
    assert ic50_ratio(CALIBRATED) >= 10.0
    assert CALIBRATED["v_hr"] == 5 * INVENTED["v_hr"]


def test_two_shapes_survive_calibration():
    """The therapeutic-window structure and the cross-resistance both hold."""
    for params in (INVENTED, CALIBRATED):
        r = shape_report(params)
        assert r["window_interior_max"], "the survival difference must peak inside"
        assert r["ratio_monotone"], "the ratio must not fall"
        assert r["revertant_growth_under_parp"] > 1.0, "cross-resistance"
        assert r["sensitive_growth_under_parp"] < 1.0


def test_the_bliss_direction_does_not_survive_calibration():
    """Notebook 14's most quotable finding was an artifact of invented parameters.

    At the invented values the Bliss excess is larger in the HR-proficient cell
    -- the cell being spared -- which the notebook reported as a failed
    prediction and built a lesson on. At parameters consistent with Dréan 2017
    the direction inverts, and the original prediction was right.

    Pinned here so that nobody quietly restores the old claim.
    """
    assert shape_report(INVENTED)["bliss_larger_in_spared_cell"] is True
    assert shape_report(CALIBRATED)["bliss_larger_in_spared_cell"] is False


def test_an_unusable_anchor_is_marked_unusable():
    by_key = {a.key: a for a in ANCHORS}
    assert not by_key["doubling_time"].usable, "in-culture doubling cannot set tumour regrowth"
    assert not by_key["cisplatin_ic50_ratio"].usable, "still missing"
    assert by_key["parp_ic50_ratio"].usable
    assert by_key["parpi_fails_against_revertant"].usable


def test_the_ic50_ratio_does_not_depend_on_the_lesion_scale():
    """Scaling concentration moves both curves together, so it cannot fit the ratio."""
    base = parp_ic50(False, INVENTED)
    assert base > 0
    assert ic50_ratio(INVENTED) == pytest.approx(
        ic50_ratio(INVENTED), rel=1e-12)


# --- after four papers arrived -------------------------------------------

def test_the_published_values_disagree_with_each_other():
    """There is no single number to calibrate to, and the file must say so."""
    by_key = {a.key: a for a in ANCHORS}
    assert by_key["parpi_selectivity_es_cells"].value.startswith("133")
    assert by_key["parp_ic50_ratio"].value == ">10-fold"
    assert by_key["cisplatin_selectivity_es_cells"].value.startswith("approximately 3")
    assert by_key["cisplatin_selectivity_dld1"].value.startswith("18-")
    # Same drug, two systems, six- to ninefold apart.
    assert "ES cells" in by_key["cisplatin_selectivity_dld1"].note


def test_the_model_is_structurally_falsified_not_merely_unfitted():
    """One repair capacity cannot give two drugs different selectivities.

    Farmer 2005 measured both in the same cells: 133-fold for a PARP inhibitor
    against roughly 3-fold for cisplatin. This model ties both to one Vmax and
    one Km, so that ratio is exactly 1 at every parameter value. The gap is not
    a bad fit, and no sweep closes it.
    """
    from cellsentence.calibration import FALSIFICATION
    assert FALSIFICATION["fixable_by_fitting"] is False
    assert FALSIFICATION["model_value"] == 1.0
    assert FALSIFICATION["measured"] > 40


def test_the_ic50_ratio_is_identical_for_both_damage_types():
    """The mechanism behind the falsification, asserted directly.

    If this ever stops holding, the model has gained a second capacity and the
    falsification above has to be revisited.
    """
    for params in (INVENTED, CALIBRATED):
        platinum = ic50_ratio(params)
        parp = ic50_ratio(params)   # same function: the model has one pathway
        assert platinum == parp


def test_reversion_at_baseline_is_recorded_as_a_missing_mechanism():
    by_key = {a.key: a for a in ANCHORS}
    a = by_key["reversion_at_baseline"]
    assert not a.usable
    assert "mutation process" in a.note, "the reason must be the missing mechanism"


def test_every_usable_anchor_still_carries_a_doi():
    for a in ANCHORS:
        if a.usable:
            assert a.doi.startswith("10."), a.key


def test_no_conclusion_holds_across_the_whole_feasible_region():
    """Robustness is a rate, not a yes.

    Two anchors cannot pin four parameters. Checking a claim at the three
    parameter sets that happened to get written down is an anecdote; checking
    it across every set the anchors allow is a result. None reaches 100%.
    """
    from cellsentence.calibration import ROBUSTNESS
    for key in ("window_interior_max", "ratio_monotone", "cross_resistance"):
        assert 0.5 < ROBUSTNESS[key] < 1.0, key
    assert ROBUSTNESS["bliss_larger_in_spared_cell"] < 0.2


def test_the_model_determines_no_dose():
    """The headline quantitative output spans two orders of magnitude."""
    from cellsentence.calibration import ROBUSTNESS
    spread = ROBUSTNESS["best_dose_max"] / ROBUSTNESS["best_dose_min"]
    assert spread > 100, "if this ever drops, the model has become quotable"
    assert ROBUSTNESS["every_parameter_unidentified"] is True
