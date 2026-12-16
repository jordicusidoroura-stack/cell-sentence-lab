r"""Phenytoin: a real compound with published parameters.

The rest of this repository simulates an invented drug. This module does not.
Every parameter here comes from the published literature and is cited, so the
curves are a real compound's curves and a reader can check them.

Why phenytoin
-------------
It is the textbook case of saturable elimination in humans, and the clinical
stakes are real rather than illustrative. Elimination is more than 95% hepatic,
chiefly by CYP2C9 with a minor CYP2C19 contribution, and the drug is about 90%
bound to plasma albumin. Because metabolism saturates within the therapeutic
range, a small increase in daily dose can produce a disproportionate rise in
steady-state concentration, and that is exactly how patients are made toxic.
Phenytoin therapeutic drug monitoring exists because of this curve.

Note what changes from the generic simulator: the covariate is **body weight,
not renal function**. Phenytoin is not renally cleared, so a model that
regressed its clearance on GFR would be scientifically wrong however well it
fitted.

Published parameters used here
------------------------------
================  =========================  ====================================
Quantity          Value                      Source
================  =========================  ====================================
Vmax              415 mg/day (70 kg adult)   Grasela et al. 1983
Vmax scaling      proportional to W^0.6      Grasela et al. 1983
Km                5.7 mg/L                   Grasela et al. 1983
Km (textbook)     4 mg/L                     clinical pharmacokinetics texts
Vd                0.7 L/kg                   Richens 1979
Protein binding   ~90% to albumin            Richens 1979; Jun et al. 2020
Therapeutic range 10-20 mg/L (total)         clinical convention
================  =========================  ====================================

* Grasela TH, Sheiner LB, Rambeck B, et al. Steady-state pharmacokinetics of
  phenytoin from routinely collected patient data. *Clin Pharmacokinet* 1983.
  https://doi.org/10.2165/00003088-198308040-00006
* Richens A. Clinical pharmacokinetics of phenytoin. *Clin Pharmacokinet* 1979.
  https://doi.org/10.2165/00003088-197904030-00001
* Jun H, Rong Y, Yih C, et al. Comparisons of four protein-binding models
  characterizing the pharmacokinetics of unbound phenytoin in adult patients
  using non-linear mixed-effects modeling. *Drugs R&D* 2020.
  https://doi.org/10.1007/s40268-020-00323-2
* Caudle KE, Rettie AE, Whirl-Carrillo M, et al. CPIC guidelines for CYP2C9 and
  HLA-B genotypes and phenytoin dosing. *Clin Pharmacol Ther* 2014.
  https://doi.org/10.1038/clpt.2014.159

What this module still is not
-----------------------------
A teaching model. It omits protein binding (it works in total concentration),
absorption and bioavailability, CYP2C9 and CYP2C19 genotype, drug interactions,
and hepatic impairment. Published population models include several of these.
Do not use it to choose a dose for anybody.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "VMAX_70KG_MG_PER_DAY",
    "VMAX_WEIGHT_EXPONENT",
    "KM_MG_PER_L",
    "VD_L_PER_KG",
    "THERAPEUTIC_RANGE_MG_PER_L",
    "vmax_for_weight",
    "steady_state_concentration",
    "dose_for_target",
    "make_phenytoin_population",
]

VMAX_70KG_MG_PER_DAY = 415.0        # Grasela 1983
VMAX_WEIGHT_EXPONENT = 0.6          # Grasela 1983
KM_MG_PER_L = 5.7                   # Grasela 1983
VD_L_PER_KG = 0.7                   # Richens 1979
THERAPEUTIC_RANGE_MG_PER_L = (10.0, 20.0)


def vmax_for_weight(weight_kg):
    """Maximum elimination rate in mg/day, scaled allometrically from 70 kg."""
    w = np.asarray(weight_kg, dtype=float)
    return VMAX_70KG_MG_PER_DAY * (w / 70.0) ** VMAX_WEIGHT_EXPONENT


def steady_state_concentration(dose_rate_mg_per_day, vmax_mg_per_day, km_mg_per_l=KM_MG_PER_L):
    r"""Steady-state total concentration under Michaelis-Menten elimination.

    At steady state, input equals elimination:

    .. math:: R = \frac{V_{max} C_{ss}}{K_m + C_{ss}}
              \quad\Longrightarrow\quad
              C_{ss} = \frac{K_m R}{V_{max} - R}

    The denominator is the whole clinical problem. As the daily dose approaches
    Vmax the predicted concentration rises without bound, and at or above Vmax
    **no steady state exists**: concentration accumulates until the patient is
    toxic. This function returns ``inf`` there rather than a number, because a
    number would be a lie.

    Below about half of Vmax the curve is nearly linear, which is why a linear
    intuition works right up until it very badly does not.
    """
    R = np.asarray(dose_rate_mg_per_day, dtype=float)
    vmax = np.asarray(vmax_mg_per_day, dtype=float)
    km = float(km_mg_per_l)
    if np.any(R < 0):
        raise ValueError("dose rate must be non-negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        css = np.where(R < vmax, km * R / (vmax - R), np.inf)
    return css


def dose_for_target(target_mg_per_l, vmax_mg_per_day, km_mg_per_l=KM_MG_PER_L):
    r"""Daily dose giving a target steady-state concentration.

    Inverse of the above: :math:`R = V_{max} C / (K_m + C)`. Always finite and
    always below Vmax, which is the asymmetry that makes phenytoin dangerous:
    every concentration has a dose, but not every dose has a concentration.
    """
    c = np.asarray(target_mg_per_l, dtype=float)
    vmax = np.asarray(vmax_mg_per_day, dtype=float)
    if np.any(c < 0):
        raise ValueError("target concentration must be non-negative")
    return vmax * c / (float(km_mg_per_l) + c)


def make_phenytoin_population(n: int = 400, dose_range=(150.0, 450.0), seed: int = 0,
                              bsv: float = 1.0, km_mg_per_l: float = KM_MG_PER_L) -> dict:
    """Virtual patients on maintenance phenytoin, with steady-state concentrations.

    Doses default to 150-450 mg/day, which brackets the usual adult maintenance
    range of about 300 mg/day. Between-subject variability on Vmax and Km is
    log-normal and scaled by ``bsv``; published analyses report that the
    variability in phenytoin clearance is large and not fully explained by
    genotype or protein binding, so ``bsv=1`` here is modest rather than
    pessimistic.

    Patients whose dose meets or exceeds their own Vmax have no steady state.
    They are returned with ``css = inf`` and counted in ``n_no_steady_state``;
    dropping them silently would hide the clinically important cases.
    """
    rng = np.random.default_rng(seed)
    weight = rng.normal(72.0, 13.0, size=n).clip(40.0, 130.0)
    age = rng.normal(45.0, 15.0, size=n).clip(18.0, 85.0)
    dose = rng.uniform(*dose_range, size=n)

    vmax = vmax_for_weight(weight) * np.exp(rng.normal(0.0, 0.25 * bsv, n))
    km = km_mg_per_l * np.exp(rng.normal(0.0, 0.30 * bsv, n))
    css = np.array([steady_state_concentration(d, v, k) for d, v, k in zip(dose, vmax, km)])

    lo, hi = THERAPEUTIC_RANGE_MG_PER_L
    finite = np.isfinite(css)
    return {
        "dose_mg_per_day": dose, "weight_kg": weight, "age": age,
        "css_mg_per_l": css, "vmax_mg_per_day": vmax, "km_mg_per_l": km,
        "in_therapeutic_range": finite & (css >= lo) & (css <= hi),
        "toxic": (~finite) | (css > hi),
        "n_no_steady_state": int((~finite).sum()),
        "seed": seed, "bsv": float(bsv),
        "source": "Grasela et al. 1983 (Vmax, Km); Richens 1979 (Vd)",
    }
