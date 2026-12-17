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

__all__ = ["Regimen", "deliverable_cycles", "run_regimen", "REGROWTH_PER_PERIOD"]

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
