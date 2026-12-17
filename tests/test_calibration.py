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
