"""Induction, toxicity budgets, and what maintenance can and cannot hold.

This adds the three things the repair model in :mod:`cellsentence.repair`
lacked, each of which a reader of notebook 14 pointed out was missing:

1. **An acute ceiling.** A dose above the maximum tolerated dose is not
   expensive, it is undeliverable. Without this the model always answers
   "give more", because kill is exponential in dose and any budget is linear.
2. **A cumulative budget.** Total exposure is finite -- cisplatin neuropathy
   and ototoxicity accumulate and do not reverse -- so dose per cycle and
   number of cycles trade against each other.
3. **A second agent.** Treatment does not end when the budget runs out; it
   changes. Modelling the switch is the only way to ask what maintenance holds.

The same warnings as the rest of this repository apply with force here.
Parameters are illustrative, nothing is fitted, no number is a quantity about
the world, and none of this is clinical information. What the model produces
are mechanistic consequences of its own assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .repair import RepairParams, survival

__all__ = ["Regimen", "deliverable_cycles", "run_regimen", "trajectory",
           "REGROWTH_PER_PERIOD"]

REGROWTH_PER_PERIOD = 1.9


@dataclass(frozen=True)
class Regimen:
    """A treatment plan: induction under two constraints, then a switch.

    Attributes
    ----------
    dose_per_cycle : platinum dose requested for induction.
    max_dose_per_cycle : the acute ceiling. A request above it is clipped, not
        charged extra, because the constraint is tolerability of one
        administration and not of the course.
    cumulative_budget : total dose-units deliverable, ever. Cycles available
        are ``floor(budget / dose)``, so a higher dose buys fewer of them.
    maintenance : what follows induction.
        ``"none"`` -- observation.
        ``"parp"`` -- a PARP inhibitor. Modelled through the repair mechanism
        itself: it adds lesions that require homologous recombination. A clone
        that regained HR is therefore resistant to it *and* to platinum, from
        one cause. That cross-resistance is not put in by hand; it falls out.
        ``"hr_independent"`` -- an agent whose mechanism does not route through
        HR at all, so reversion confers no resistance to it. Immune checkpoint
        blockade is the clinical example. It kills both clones alike, by
        ``hr_independent_survival`` per period.
    hr_independent_survival : per-period surviving fraction under that agent,
        applied to both clones. Nearer 1 is a weaker but more tolerable drug.
    """

    dose_per_cycle: float
    max_dose_per_cycle: float = 12.0
    cumulative_budget: float = 48.0
    maintenance: str = "parp"
    hr_independent_survival: float = 0.42

    def __post_init__(self) -> None:
        if self.dose_per_cycle <= 0:
            raise ValueError("dose_per_cycle must be positive")
        if self.max_dose_per_cycle <= 0 or self.cumulative_budget <= 0:
            raise ValueError("the ceiling and the budget must be positive")
        if self.maintenance not in ("none", "parp", "hr_independent"):
            raise ValueError(f"unknown maintenance: {self.maintenance!r}")
        if not 0.0 < self.hr_independent_survival <= 1.0:
            raise ValueError("hr_independent_survival must be in (0, 1]")

    @property
    def delivered_dose(self) -> float:
        """What is actually given: the request, clipped at the acute ceiling."""
        return min(self.dose_per_cycle, self.max_dose_per_cycle)


def deliverable_cycles(regimen: Regimen) -> int:
    """How many cycles the budget allows at the delivered dose."""
    return int(regimen.cumulative_budget // regimen.delivered_dose)


def _net_growth(dose: float, hr: bool, parp: bool, params: RepairParams) -> float:
    """Surviving fraction times regrowth. Above 1, the clone grows anyway."""
    return float(survival(dose, hr, parp=parp, params=params)) * REGROWTH_PER_PERIOD


def run_regimen(revertant_fraction: float, regimen: Regimen, *, n_periods: int = 36,
                detection_limit: float = 0.01, params: RepairParams | None = None) -> dict:
    """Induction to the budget, then the switch, tracking both clones.

    No ceiling is placed on burden here, unlike
    :func:`cellsentence.repair.simulate_reversion`: capping it at the starting
    size made four different outcomes converge on one line and was read as the
    tumours sharing a fate. Growth runs free and the curves separate.
    """
    p = params or RepairParams()
    if not 0.0 <= revertant_fraction <= 1.0:
        raise ValueError("revertant_fraction must be a fraction")

    cycles = deliverable_cycles(regimen)
    dose = regimen.delivered_dose
    sensitive, revertant = 1.0 - revertant_fraction, revertant_fraction

    burden, share, phase = [1.0], [revertant_fraction], []
    for period in range(n_periods):
        if period < cycles:
            g_sens = _net_growth(dose, False, False, p)
            g_rev = _net_growth(dose, True, False, p)
            phase.append("induction")
        elif regimen.maintenance == "parp":
            g_sens = _net_growth(0.0, False, True, p)
            g_rev = _net_growth(0.0, True, True, p)
            phase.append("maintenance")
        elif regimen.maintenance == "hr_independent":
            g = regimen.hr_independent_survival * REGROWTH_PER_PERIOD
            g_sens = g_rev = g
            phase.append("maintenance")
        else:
            g_sens = g_rev = REGROWTH_PER_PERIOD
            phase.append("observation")
        sensitive *= g_sens
        revertant *= g_rev
        total = sensitive + revertant
        burden.append(total)
        share.append(revertant / total if total > 0 else float("nan"))

    burden = np.asarray(burden)
    nadir_i = int(np.argmin(burden))
    after = burden[nadir_i:]
    back = np.flatnonzero(after >= detection_limit)
    return {
        "burden": burden,
        "revertant_share": np.asarray(share),
        "phase": phase,
        "cycles_delivered": cycles,
        "dose_delivered": dose,
        "dose_requested": regimen.dose_per_cycle,
        "dose_was_clipped": regimen.dose_per_cycle > regimen.max_dose_per_cycle,
        "exposure_used": cycles * dose,
        "nadir": float(burden[nadir_i]),
        "nadir_period": nadir_i,
        "time_to_detectable": float(nadir_i + back[0]) if back.size else float("nan"),
        "growth_sensitive_maintenance": float(_net_growth(
            0.0, False, regimen.maintenance == "parp", p))
            if regimen.maintenance != "hr_independent"
            else regimen.hr_independent_survival * REGROWTH_PER_PERIOD,
        "growth_revertant_maintenance": float(_net_growth(
            0.0, True, regimen.maintenance == "parp", p))
            if regimen.maintenance != "hr_independent"
            else regimen.hr_independent_survival * REGROWTH_PER_PERIOD,
    }


# Toxicity per unit of platinum dose per cycle. Calibrated so that six cycles
# at dose 8 spend the whole allowance, which is the regimen notebook 15 uses.
# Illustrative, like everything else here.
PLATINUM_TOXICITY_PER_UNIT_DOSE = 0.0208


def trajectory(revertant_fraction: float, regimen: Regimen, *,
               platinum_allowance: float = 1.0,
               maintenance_allowance: float = 1.0,
               maintenance_toxicity_per_period: float = 0.055,
               n_periods: int = 36, known_horizon: int = 24,
               detection_limit: float = 0.01,
               params: RepairParams | None = None) -> dict:
    """The whole course: induction to its toxicity limit, the switch, then its limit.

    Two separate allowances, not one. Platinum toxicity and the toxicity of a
    maintenance agent fall on different organs by different mechanisms, so they
    do not draw on a common account: finishing induction does not forbid
    maintenance, and immune-related toxicity can end maintenance while the
    platinum allowance is irrelevant to it.

    Each phase runs until its own allowance is spent. After both, nothing is
    being given, and past ``known_horizon`` the model is extrapolating with
    nothing to support it -- the notebook-10 argument, drawn rather than
    argued. Treat that stretch as unknown ground, not as prediction.

    **The maintenance agent's potency and toxicity are assumed, not derived.**
    For ``"parp"`` the *resistance* is mechanical -- it follows from the repair
    model -- but the toxicity is a number chosen here. For
    ``"hr_independent"``, standing in for something like checkpoint blockade,
    nothing at all is derived: that mechanism does not route through DNA
    damage, so the chain of reasoning from adduct to response does not reach
    it. It is in the model as a phenomenological agent and must be read as one.
    """
    p = params or RepairParams()
    if not 0.0 <= revertant_fraction <= 1.0:
        raise ValueError("revertant_fraction must be a fraction")
    for name, value in (("platinum_allowance", platinum_allowance),
                        ("maintenance_allowance", maintenance_allowance),
                        ("maintenance_toxicity_per_period", maintenance_toxicity_per_period)):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")

    dose = regimen.delivered_dose
    tox_per_cycle = dose * PLATINUM_TOXICITY_PER_UNIT_DOSE
    sensitive, revertant = 1.0 - revertant_fraction, revertant_fraction

    burden, share, phase = [1.0], [revertant_fraction], []
    tox_plat, tox_maint = [0.0], [0.0]
    used_plat = used_maint = 0.0

    for period in range(n_periods):
        can_treat = tox_per_cycle > 0 and used_plat + tox_per_cycle <= platinum_allowance + 1e-12
        can_maintain = (regimen.maintenance != "none"
                        and used_maint + maintenance_toxicity_per_period
                        <= maintenance_allowance + 1e-12)
        if can_treat:
            g_sens = _net_growth(dose, False, False, p)
            g_rev = _net_growth(dose, True, False, p)
            used_plat += tox_per_cycle
            phase.append("induction")
        elif can_maintain:
            if regimen.maintenance == "parp":
                g_sens = _net_growth(0.0, False, True, p)
                g_rev = _net_growth(0.0, True, True, p)
            else:
                g_sens = g_rev = regimen.hr_independent_survival * REGROWTH_PER_PERIOD
            used_maint += maintenance_toxicity_per_period
            phase.append("maintenance")
        else:
            g_sens = g_rev = REGROWTH_PER_PERIOD
            phase.append("off treatment")
        sensitive *= g_sens
        revertant *= g_rev
        total = sensitive + revertant
        burden.append(total)
        share.append(revertant / total if total > 0 else float("nan"))
        tox_plat.append(used_plat)
        tox_maint.append(used_maint)

    burden = np.asarray(burden)
    nadir_i = int(np.argmin(burden))
    after = burden[nadir_i:]
    back = np.flatnonzero(after >= detection_limit)
    return {
        "burden": burden,
        "revertant_share": np.asarray(share),
        "phase": phase,
        "toxicity_platinum": np.asarray(tox_plat),
        "toxicity_maintenance": np.asarray(tox_maint),
        "platinum_allowance": platinum_allowance,
        "maintenance_allowance": maintenance_allowance,
        "induction_periods": phase.count("induction"),
        "maintenance_periods": phase.count("maintenance"),
        "dose_delivered": dose,
        "dose_was_clipped": regimen.dose_per_cycle > regimen.max_dose_per_cycle,
        "nadir": float(burden[nadir_i]),
        "nadir_period": nadir_i,
        "time_to_detectable": float(nadir_i + back[0]) if back.size else float("nan"),
        "known_horizon": known_horizon,
    }
