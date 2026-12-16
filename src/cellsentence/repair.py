"""A mechanistic model of DNA repair capacity, platinum damage and synthetic lethality.

WHAT THIS IS. A teaching model of why a broken repair pathway turns a general
poison into a selective one. Lesions arrive in proportion to dose; repair has a
finite, saturable capacity; cells whose capacity is exceeded die. Homologous
recombination (HR) is the high-fidelity pathway that BRCA2 serves, and the
backup pathway is both smaller and error-prone.

WHAT THIS IS NOT. It predicts nothing about any patient, tumour or treatment
decision. The parameters below are illustrative: they are not fitted to any
measurement, and no number this module returns is a quantity about the world.
What it reproduces are *shapes* -- that selectivity has a ceiling, that a
combination can kill more than the sum of its parts, that the depth of a
response says little about how long it lasts. Those shapes are the content.
The numbers attached to them are not.

Units are arbitrary throughout. "Dose units" are not milligrams of anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "RepairParams",
    "lesion_load",
    "repair_flux",
    "lethal_lesions",
    "survival",
    "therapeutic_window",
    "bliss_excess",
    "simulate_reversion",
    "cumulative_toll",
]


@dataclass(frozen=True)
class RepairParams:
    """Illustrative parameters. None of these is measured.

    Attributes
    ----------
    lesions_per_dose : double-strand-break-equivalent lesions per dose unit.
    v_hr : repair capacity of homologous recombination, lesions per cycle.
        Set to zero for a BRCA2-deficient cell: that is the only difference
        between the two cell types in this model.
    v_alt : capacity of the backup pathway (non-homologous and alternative
        end joining). Smaller than ``v_hr``, and available to both cell types.
    km : lesion load at which repair reaches half its maximum rate. This is
        what makes repair saturable, and saturation is what produces every
        interesting shape in this module.
    misrepair_fraction : the share of backup-pathway repairs that are lethal
        or mutagenic. The backup pathway is error-prone; this is the price of
        using it.
    lethal_scale : lethal lesions per e-fold of survival.
    parp_lesion_load : extra lesions from PARP inhibition. Blocking
        single-strand-break repair lets those breaks reach the replication
        fork, where they become double-strand breaks that need HR.
    """

    lesions_per_dose: float = 1.0
    v_hr: float = 8.0
    v_alt: float = 2.0
    km: float = 4.0
    misrepair_fraction: float = 0.25
    lethal_scale: float = 2.0
    parp_lesion_load: float = 3.0

    def __post_init__(self) -> None:
        for name in ("lesions_per_dose", "v_hr", "v_alt", "km", "lethal_scale"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 <= self.misrepair_fraction <= 1.0:
            raise ValueError("misrepair_fraction must be a fraction")
        if self.lethal_scale == 0:
            raise ValueError("lethal_scale must be positive")


def lesion_load(dose, parp: bool = False, params: RepairParams | None = None):
    """Lesions presented to the repair machinery, from platinum and PARP block."""
    p = params or RepairParams()
    return p.lesions_per_dose * np.asarray(dose, float) + (p.parp_lesion_load if parp else 0.0)


def repair_flux(lesions, hr_functional: bool, params: RepairParams | None = None):
    """Lesions actually repaired, split into (total, via the backup pathway).

    Capacity is saturable: ``V * L / (Km + L)``. It is also capped at the
    number of lesions present, because a cell cannot repair damage it does not
    have. Without that cap the model would repair negative damage at low dose.
    """
    p = params or RepairParams()
    lesions = np.asarray(lesions, float)
    v_hr = p.v_hr if hr_functional else 0.0
    v_total = v_hr + p.v_alt
    if v_total == 0:
        zeros = np.zeros_like(lesions)
        return zeros, zeros
    with np.errstate(invalid="ignore", divide="ignore"):
        flux = np.where(lesions > 0, v_total * lesions / (p.km + lesions), 0.0)
    flux = np.minimum(flux, lesions)
    via_backup = flux * (p.v_alt / v_total)
    return flux, via_backup


def lethal_lesions(dose, hr_functional: bool, parp: bool = False,
                   params: RepairParams | None = None):
    """Unrepaired lesions plus the misrepairs the backup pathway introduces."""
    p = params or RepairParams()
    lesions = lesion_load(dose, parp=parp, params=p)
    flux, via_backup = repair_flux(lesions, hr_functional, params=p)
    unrepaired = lesions - flux
    misrepaired = p.misrepair_fraction * via_backup
    return unrepaired + misrepaired


def survival(dose, hr_functional: bool, parp: bool = False,
             params: RepairParams | None = None):
    """Surviving fraction, single-hit: ``exp(-lethal / lethal_scale)``."""
    p = params or RepairParams()
    return np.exp(-lethal_lesions(dose, hr_functional, parp=parp, params=p) / p.lethal_scale)


def therapeutic_window(doses, parp: bool = False, params: RepairParams | None = None) -> dict:
    """Selectivity of a dose range, scored two ways, which disagree.

    The ratio ``S_normal / S_tumour`` is how selectivity is usually described,
    and it rises with dose until repair saturates in both cell types. The
    difference ``S_normal - S_tumour`` is how much normal tissue you actually
    keep per unit of tumour killed, and it has an interior maximum: at high
    dose both populations die and there is nothing left to be selective about.
    Which metric you report decides whether "more dose is better".
    """
    p = params or RepairParams()
    doses = np.asarray(doses, float)
    s_normal = survival(doses, hr_functional=True, parp=parp, params=p)
    s_tumour = survival(doses, hr_functional=False, parp=parp, params=p)
    difference = s_normal - s_tumour
    with np.errstate(divide="ignore"):
        ratio = s_normal / s_tumour
    i = int(np.argmax(difference))
    return {
        "doses": doses,
        "survival_normal": s_normal,
        "survival_tumour": s_tumour,
        "difference": difference,
        "ratio": ratio,
        "best_dose": float(doses[i]),
        "best_difference": float(difference[i]),
        "ratio_at_best": float(ratio[i]),
        "ratio_at_max_dose": float(ratio[-1]),
    }


def bliss_excess(dose, hr_functional: bool, params: RepairParams | None = None) -> float:
    """Killing beyond independence, in natural logs of surviving fraction.

    Bliss independence expects the log-survivals of two agents to add. The
    excess returned here is ``(log S_platinum + log S_parp) - log S_both``:
    positive means the combination killed more than independence predicts.

    A caution that matters for reading the result: this statistic measures
    *curvature*, not benefit. A cell with spare repair capacity sits on the
    flat part of the saturation curve, so a combination that pushes it over
    the knee shows a large excess. A cell that is already saturated has
    nothing left to saturate, so adding damage is close to linear and the
    excess is small -- even though that cell is the one being killed. Do not
    read a large excess as a large effect.
    """
    p = params or RepairParams()
    log_plat = np.log(survival(dose, hr_functional, parp=False, params=p))
    log_parp = np.log(survival(0.0, hr_functional, parp=True, params=p))
    log_both = np.log(survival(dose, hr_functional, parp=True, params=p))
    return float((log_plat + log_parp) - log_both)


def simulate_reversion(revertant_fraction: float, dose: float, n_cycles: int = 6,
                       regrowth_per_interval: float = 1.9, n_intervals: int = 24,
                       detection_limit: float = 0.01,
                       params: RepairParams | None = None) -> dict:
    """Tumour burden over treatment cycles when a revertant subclone is present.

    A secondary mutation that restores the BRCA2 reading frame makes a subclone
    HR-proficient, and therefore platinum-resistant. It starts as a small
    fraction of the tumour and is selected for by every cycle of treatment.

    Burden is normalized to 1.0 at baseline and capped there, so the curve
    shows response and regrowth rather than unbounded growth. Progression is
    defined here as burden returning to 1.2 times its lowest value -- a model
    definition chosen to be legible, not a clinical criterion.

    ``detection_limit`` is the smallest burden that can be seen at all. It
    matters more than it looks. In this model the true nadir is essentially the
    revertant fraction itself, so depth of response predicts durability
    perfectly -- but a revertant fraction of 1e-4 and one of 1e-3 both bottom
    out far below anything measurable, and read as the same complete response.
    The information that separates them exists and is not observable, which is
    the same wall notebook 12 runs into from the other side.
    """
    p = params or RepairParams()
    if not 0.0 <= revertant_fraction <= 1.0:
        raise ValueError("revertant_fraction must be a fraction")
    sensitive = 1.0 - revertant_fraction
    revertant = revertant_fraction
    s_sens = float(survival(dose, hr_functional=False, params=p))
    s_rev = float(survival(dose, hr_functional=True, params=p))

    burden, revertant_share = [1.0], [revertant_fraction]
    for interval in range(n_intervals):
        if interval < n_cycles:
            sensitive *= s_sens
            revertant *= s_rev
        total = sensitive + revertant
        if total > 0:
            grow = min(regrowth_per_interval, 1.0 / total) if total * regrowth_per_interval > 1.0 else regrowth_per_interval
            sensitive *= grow
            revertant *= grow
        total = sensitive + revertant
        burden.append(total)
        revertant_share.append(revertant / total if total > 0 else float("nan"))

    burden = np.asarray(burden)
    nadir_i = int(np.argmin(burden))
    nadir = float(burden[nadir_i])
    after = burden[nadir_i:]
    hit = np.flatnonzero(after >= 1.2 * nadir)
    ttp = float(nadir_i + hit[0]) if hit.size else float("nan")
    # Time to climb back to a FIXED threshold, which is not the same question.
    back = np.flatnonzero(after >= detection_limit)
    ttd = float(nadir_i + back[0]) if back.size else float("nan")
    observed = np.maximum(burden, detection_limit)
    return {
        "burden": burden,
        "observed_burden": observed,
        "revertant_share": np.asarray(revertant_share),
        "nadir": nadir,
        "observed_nadir": float(np.max([nadir, detection_limit])),
        "below_detection": bool(nadir < detection_limit),
        "nadir_interval": nadir_i,
        # Relative to the nadir: scale-free, and therefore blind. Exponential
        # regrowth takes the same time to multiply by 1.2 whatever it starts
        # from, so this is identical across revertant fractions spanning three
        # orders of magnitude. A metric can be defined so that it cannot see.
        "time_to_progression": ttp,
        # Back to a fixed threshold: the time until the disease is detectable
        # again. This one separates the fractions, because a tumour that
        # bottoms out a thousandfold lower has a thousandfold further to climb.
        "time_to_detectable": ttd,
        "survival_sensitive": s_sens,
        "survival_revertant": s_rev,
    }


def cumulative_toll(dose: float, n_cycles: int = 6, recovery: float = 0.7,
                    params: RepairParams | None = None) -> dict:
    """What repeated cycles cost the healthy proliferating tissue.

    Normal marrow and gut epithelium are HR-proficient, so each cycle kills a
    smaller share of them than of the tumour. But they also recover only
    partly between cycles, and the deficit accumulates. The toll is the reason
    the window is a ratio and not a free lunch: it is the same chemistry acting
    on the same repair machinery, in cells that were doing nothing wrong.
    """
    p = params or RepairParams()
    if not 0.0 <= recovery <= 1.0:
        raise ValueError("recovery must be a fraction")
    s_normal = float(survival(dose, hr_functional=True, params=p))
    s_tumour = float(survival(dose, hr_functional=False, params=p))

    normal, tumour = [1.0], [1.0]
    for _ in range(n_cycles):
        after = normal[-1] * s_normal
        # Recovery closes part of the gap back towards full tissue.
        normal.append(after + recovery * (1.0 - after) * normal[-1])
        tumour.append(tumour[-1] * s_tumour)
    return {
        "cycle": np.arange(n_cycles + 1),
        "normal_tissue": np.asarray(normal),
        "tumour": np.asarray(tumour),
        "survival_normal_per_cycle": s_normal,
        "survival_tumour_per_cycle": s_tumour,
    }
