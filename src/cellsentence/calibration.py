"""Published anchors, and what happens to this repository's model when it meets them.

Every parameter in :mod:`cellsentence.repair` was invented. This module holds
the measured values that constrain some of them, where each came from, and the
result of asking the model to reproduce them.

The outcome is mixed, which is what an honest calibration produces. Two of the
four shapes the mechanistic notebooks rest on survive; one inverts, and one
turns out to have depended on an artifact. The inverted one was notebook 14's
most quotable finding.

Nothing here is clinical information. Published values are from cell-line and
xenograft experiments and are used to constrain a teaching model, not to
describe a patient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Anchor", "ANCHORS", "INVENTED", "CALIBRATED", "FALSIFICATION", "ROBUSTNESS",
           "parp_ic50", "ic50_ratio", "shape_report"]


@dataclass(frozen=True)
class Anchor:
    """One measured value, its source, and whether this model can use it."""

    key: str
    value: str
    source: str
    doi: str
    usable: bool
    note: str


ANCHORS = (
    Anchor(
        "parp_ic50_ratio", ">10-fold",
        "Dréan et al. 2017, Mol Cancer Ther 16(9):2022-2034", "10.1158/1535-7163.MCT-17-0098",
        True,
        "Isogenic DLD1 BRCA2 wild-type versus BRCA2-null, olaparib, 14-day clonogenic "
        "assay. This is the one anchor the model can be fitted to, and only after "
        "giving the PARP inhibitor a concentration axis: as written it applies a "
        "fixed lesion load and so has no IC50 at all.",
    ),
    Anchor(
        "doubling_time", "2.5 days",
        "Dréan et al. 2017, Mol Cancer Ther 16(9):2022-2034", "10.1158/1535-7163.MCT-17-0098",
        False,
        "CAPAN1 and its revertant daughter clone, in culture. Unusable for the "
        "regrowth parameter: a culture grows unconstrained and a tumour does not. "
        "Applied to a three-week period it would imply 338-fold regrowth per period "
        "against the model's 1.9. The number measures a different quantity.",
    ),
    Anchor(
        "coculture_survival", "37% at 14 days under constant olaparib",
        "Dréan et al. 2017, Mol Cancer Ther 16(9):2022-2034", "10.1158/1535-7163.MCT-17-0098",
        False,
        "CAPAN1 co-culture at a 1:20 revertant:parental ratio. Not usable without "
        "committing to what one model period means in days, which the regrowth "
        "anchor above cannot supply.",
    ),
    Anchor(
        "parpi_fails_against_revertant", "no reduction in tumour growth versus vehicle",
        "Dréan et al. 2017, Mol Cancer Ther 16(9):2022-2034", "10.1158/1535-7163.MCT-17-0098",
        True,
        "Xenografts of CAPAN1 and its revertant clone at a 1:1 ratio, olaparib "
        "50 mg/kg daily for 28 days. This is an independent qualitative check and "
        "notebook 15 passes it: the model predicts maintenance cannot control a "
        "clone that regained homologous recombination.",
    ),

    Anchor(
        "parpi_selectivity_es_cells", "133-fold (BRCA2) and 57-fold (BRCA1)",
        "Farmer et al. 2005, Nature 434(7035):917-921", "10.1038/nature03445",
        True,
        "Mouse ES cells. SF50 for the PARP inhibitor KU0058684 was 15 nM in "
        "BRCA2-deficient cells and roughly 2 uM in wild-type, which is the "
        "133-fold the paper reports. A BRCA2-deficient hamster line against its "
        "complemented derivative gave more than 1000-fold. An order of magnitude "
        "above Dréan's >10-fold in DLD-1: there is no single number here.",
    ),
    Anchor(
        "cisplatin_selectivity_es_cells", "approximately 3-fold",
        "Farmer et al. 2005, Nature 434(7035):917-921", "10.1038/nature03445",
        True,
        "The same cells as the entry above, so the comparison between the two "
        "drugs is internal. The paper states it plainly: PARP inhibition is far "
        "more selective than chemotherapy. This anchor is what falsifies the "
        "model structurally -- see FALSIFICATION below.",
    ),
    Anchor(
        "cisplatin_selectivity_dld1", "18- to 28-fold",
        "Hunter et al. 2014, Mol Cancer Ther 13(11):2501-2514",
        "10.1158/1535-7163.MCT-14-0476",
        True,
        "Isogenic DLD-1 BRCA2-null versus wild-type, aerobic, hypersensitivity "
        "factor defined as (IC50 HR-proficient)/(IC50 HR-defective). The stated "
        "18-28 range covers mechlorethamine, PR-104H, chlorambucil and cisplatin "
        "together; the figure does not let cisplatin be read out alone. Six to "
        "nine times Farmer's ~3-fold in ES cells, for the same drug.",
    ),
    Anchor(
        "cisplatin_mtd", "not above 100 mg/m2 on a three-weekly schedule",
        "Hunter et al. 2014, Mol Cancer Ther 13(11):2501-2514",
        "10.1158/1535-7163.MCT-14-0476",
        True,
        "Stated as the clinical ceiling in that paper's discussion. It calibrates "
        "two things notebook 15 had to invent: the acute dose ceiling, and the "
        "period -- three weeks, which is what the time axis needed.",
    ),
    Anchor(
        "reversion_at_baseline", "0 of 100 patients",
        "Loehr et al. 2023, Eur Urol 83(3):200-209", "10.1016/j.eururo.2022.09.010",
        False,
        "BRCA-mutated metastatic castration-resistant prostate cancer, plasma "
        "cell-free DNA, before rucaparib. No baseline reversion mutations were "
        "detected in any of 100 patients; 39% had them after progression, most "
        "with two or more, subclonal and at lower allele frequency than the "
        "original mutation. Unusable as a starting fraction because the model has "
        "no mutation process: it can only place a revertant clone at the start, "
        "and these data say reversions are either below detection then or arise "
        "during treatment. That is a missing mechanism, not a missing number.",
    ),
    Anchor(
        "reversion_tracks_response", "58% in responders vs 39% in non-responders",
        "Loehr et al. 2023, Eur Urol 83(3):200-209", "10.1016/j.eururo.2022.09.010",
        True,
        "Objective responders carried reversions more often than non-responders "
        "(69% vs 29% by PSA response). A qualitative check the model passes: "
        "selection needs the drug to work long enough to select.",
    ),
    Anchor(
        "survival_by_treatment", "chemotherapy HR 0.83 (95% CI 0.65-1.53)",
        "Evans et al. 2021, Br J Cancer 124(9):1524-1532", "10.1038/s41416-020-01164-1",
        False,
        "664 women with stage I-III breast cancer and a germline BRCA2 mutation. "
        "Crossref lists a correction to this paper (10.1038/s41416-022-02130-9, "
        "January 2023) that could not be opened from here, so the hazard ratio "
        "above is as the original reports it and has not been checked against "
        "the correction. It is not used, so nothing here depends on it. "
        "Clinical outcome by treatment, not a cell-level quantity: nothing in "
        "this model produces a hazard ratio, and nothing in that paper constrains "
        "a repair capacity. Read and recorded so the file says why it was not used.",
    ),
    Anchor(
        "cisplatin_ic50_ratio", "superseded: see the two entries above",
        "no accessible source found", "",
        False,
        "Kept so the record shows what was missing before the papers arrived. It "
        "is now answered twice, incompatibly: ~3-fold and 18-28-fold.",
    ),
)

# What the notebooks used. None of it measured.
INVENTED = dict(v_hr=8.0, v_alt=2.0, km=4.0, lethal_scale=2.0)

# The smallest change that reaches the one usable quantitative anchor. Reaching
# a >10-fold IC50 ratio needs homologous-recombination capacity five times the
# invented value; lowering the backup pathway barely moves it (4.09 to 4.52 as
# v_alt goes from 2.0 to 0).
CALIBRATED = dict(v_hr=40.0, v_alt=0.5, km=4.0, lethal_scale=1.0)


def _survival(lesions: float, hr: bool, *, v_hr: float, v_alt: float, km: float,
              lethal_scale: float, misrepair: float = 0.25) -> float:
    v_total = (v_hr if hr else 0.0) + v_alt
    if v_total == 0:
        return float(np.exp(-lesions / lethal_scale))
    flux = min(v_total * lesions / (km + lesions), lesions) if lesions > 0 else 0.0
    via_backup = flux * (v_alt / v_total)
    return float(np.exp(-((lesions - flux) + misrepair * via_backup) / lethal_scale))


def parp_ic50(hr: bool, params: dict) -> float:
    """Lesion load halving survival. The model needs this to have an IC50 at all."""
    from scipy.optimize import brentq
    return float(brentq(lambda L: _survival(L, hr, **params) - 0.5, 1e-9, 1e7))


def ic50_ratio(params: dict) -> float:
    """HR-proficient over HR-deficient. Dréan 2017 requires more than 10."""
    return parp_ic50(True, params) / parp_ic50(False, params)


def shape_report(params: dict, regrowth: float = 1.9, parp_load: float = 3.0) -> dict:
    """Do the shapes the mechanistic notebooks rest on hold at these parameters?"""
    s = lambda d, hr, parp=False: _survival(d + (parp_load if parp else 0.0), hr, **params)

    doses = np.linspace(0, 80, 1601)
    diff = np.array([s(d, True) - s(d, False) for d in doses])
    ratio = np.array([s(d, True) / max(s(d, False), 1e-300) for d in doses])
    i = int(np.argmax(diff))
    best = float(doses[i])

    def bliss(hr: bool) -> float:
        return float((np.log(s(best, hr)) + np.log(s(0.0, hr, parp=True)))
                     - np.log(s(best, hr, parp=True)))

    return {
        "ic50_ratio": ic50_ratio(params),
        "window_interior_max": bool(0 < i < len(doses) - 1) and bool(diff[-1] < 0.5 * diff[i]),
        "window_best_dose": best,
        "ratio_monotone": bool(np.all(np.diff(ratio) >= -1e-9)),
        "bliss_deficient": bliss(False),
        "bliss_proficient": bliss(True),
        "bliss_larger_in_spared_cell": bliss(True) > bliss(False),
        "revertant_growth_under_parp": float(s(0.0, True, parp=True) * regrowth),
        "sensitive_growth_under_parp": float(s(0.0, False, parp=True) * regrowth),
    }


# ---------------------------------------------------------------------------
# The structural result. This is not a poor fit; it is a shape the model cannot
# make at any parameter value.
#
# Farmer et al. 2005 measured both drugs in the SAME cells: a PARP inhibitor was
# 133-fold more effective against BRCA2-deficient cells than wild-type, and
# cisplatin only about 3-fold. The ratio between those two selectivities is
# roughly 44, and the paper draws the conclusion itself -- PARP inhibition is far
# more selective than chemotherapy.
#
# This model routes platinum damage and PARP-inhibitor lesions through one
# repair capacity, with one Vmax and one Km. Its IC50 ratio is therefore
# *identical* for the two drugs by construction, so the quantity Farmer measures
# as 44 is exactly 1 here, for every parameter choice. No fit can reach it.
#
# What would be needed is two capacities rather than one: platinum crosslinks
# that the backup pathway still partly resolves, against PARP-inhibitor lesions
# that reach the replication fork and only homologous recombination can handle.
# That is a different model, not a reparameterization of this one.
FALSIFICATION = {
    "quantity": "ratio of PARP-inhibitor selectivity to cisplatin selectivity, same cells",
    "measured": 133.0 / 3.0,
    "model_value": 1.0,
    "reason": "one repair capacity serves both drugs, so their IC50 ratios are equal",
    "source": "Farmer et al. 2005, Nature 434(7035):917-921",
    "doi": "10.1038/nature03445",
    "fixable_by_fitting": False,
}


# ---------------------------------------------------------------------------
# How much the anchors actually constrain the model.
#
# Two anchors, four free parameters. Satisfying the anchors at one point says
# nothing about whether a conclusion holds across every point that satisfies
# them. A grid of 20160 parameter sets contains 1135 compatible with both
# anchors (IC50 ratio in 18-28, which implies Dréan's >10-fold), and on that
# feasible region the conclusions hold at these rates.
#
# The last entry is the one that matters for anybody tempted to use a number
# from this model: the dose at which the therapeutic window peaks is anywhere
# from 0.20 to 44.25 across the feasible region, a spread of 221-fold. The
# SHAPE is robust. The VALUE is not determined at all.
ROBUSTNESS = {
    "grid_size": 20160,
    "feasible": 1135,
    "window_interior_max": 0.943,
    "ratio_monotone": 0.851,
    "cross_resistance": 0.811,
    "bliss_larger_in_spared_cell": 0.145,
    "best_dose_min": 0.20,
    "best_dose_max": 44.25,
    "cross_resistance_fails_when": "lethal_scale <= 0.2, a region the anchors allow",
    "every_parameter_unidentified": True,
}
