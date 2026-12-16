"""A small pharmacokinetic simulator, for the mechanism-versus-learning lesson.

This is a **teaching model, not a regulatory-grade PBPK model.** It has one or
two compartments, optional saturable elimination, and an Emax effect model.
Real physiologically based pharmacokinetic models have dozens of tissue
compartments, protein binding, transporters, metabolite tracking and
species-scaling, and they are fitted to clinical data. Nothing here should be
used to choose a dose for anybody.

What it *is* good for is showing a student something true and hard to show any
other way: a mechanistic model and a learned model, given the same data and
asked the same question, fail in opposite directions.

Units throughout: dose in mg, volumes in L, clearance in L/h, concentration in
mg/L, time in h.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

__all__ = [
    "PKParams",
    "concentration_analytic",
    "simulate",
    "auc",
    "emax_effect",
    "make_population",
]


@dataclass(frozen=True)
class PKParams:
    """Parameters of one individual's pharmacokinetics.

    Attributes
    ----------
    CL : linear clearance (L/h). Used when ``Vmax`` is None.
    V1 : central volume of distribution (L).
    Q  : inter-compartmental clearance (L/h). Zero means one compartment.
    V2 : peripheral volume (L). Ignored when ``Q`` is zero.
    Vmax : maximum elimination rate (mg/h). Set this and ``Km`` for saturable
        (Michaelis-Menten) elimination, which is what makes high doses behave
        non-linearly.
    Km : concentration at half-maximal elimination (mg/L).
    """

    CL: float
    V1: float
    Q: float = 0.0
    V2: float = 1.0
    Vmax: float | None = None
    Km: float | None = None

    @property
    def saturable(self) -> bool:
        return self.Vmax is not None and self.Km is not None

    def __post_init__(self):
        if self.CL <= 0 or self.V1 <= 0:
            raise ValueError("CL and V1 must be positive")
        if (self.Vmax is None) != (self.Km is None):
            raise ValueError("set both Vmax and Km, or neither")


def concentration_analytic(dose: float, CL: float, V: float, times) -> np.ndarray:
    """Closed-form concentration after an IV bolus, one compartment, linear.

    ``C(t) = (dose / V) * exp(-(CL / V) * t)``

    This exists so the numerical solver can be checked against something that
    is right by construction. Any simulator you cannot check this way is a
    simulator you are trusting on faith.
    """
    times = np.asarray(times, dtype=float)
    return (dose / V) * np.exp(-(CL / V) * times)


def _elimination_rate(c_central: float, p: PKParams) -> float:
    """Amount eliminated per hour at a given central concentration (mg/h)."""
    if p.saturable:
        return p.Vmax * c_central / (p.Km + c_central)
    return p.CL * c_central


def simulate(params: PKParams, dose: float, t_end: float = 48.0, n_points: int = 400,
             rtol: float = 1e-9, atol: float = 1e-11) -> dict:
    """Integrate the model after an IV bolus.

    Returns a dict with ``t``, ``concentration`` (central compartment),
    ``amount_peripheral``, ``amount_eliminated`` and ``dose``.

    The eliminated amount is carried as a state variable purely so that mass
    balance can be checked: central + peripheral + eliminated should equal the
    dose at every time point.
    """
    if dose <= 0:
        raise ValueError("dose must be positive")

    times = np.linspace(0.0, float(t_end), int(n_points))

    def rhs(_t, y):
        a1, a2, _elim = y
        c1 = a1 / params.V1
        out = _elimination_rate(c1, params)
        if params.Q > 0:
            to_peripheral = params.Q * c1
            from_peripheral = params.Q * (a2 / params.V2)
        else:
            to_peripheral = from_peripheral = 0.0
        return [
            -out - to_peripheral + from_peripheral,
            to_peripheral - from_peripheral,
            out,
        ]

    sol = solve_ivp(rhs, (0.0, float(t_end)), [float(dose), 0.0, 0.0],
                    t_eval=times, rtol=rtol, atol=atol, method="LSODA")
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")

    a1, a2, elim = sol.y
    return {
        "t": sol.t,
        "concentration": a1 / params.V1,
        "amount_central": a1,
        "amount_peripheral": a2,
        "amount_eliminated": elim,
        "dose": float(dose),
    }


def auc(times, concentration) -> float:
    """Area under the concentration-time curve, by the trapezoid rule.

    Truncated at the last time point, so it is AUC(0 to t_end), not
    AUC(0 to infinity). For a linear one-compartment model integrated long
    enough, it approaches ``dose / CL``.
    """
    times = np.asarray(times, dtype=float)
    concentration = np.asarray(concentration, dtype=float)
    return float(np.trapezoid(concentration, times))


def emax_effect(concentration, emax: float = 100.0, ec50: float = 2.0, hill: float = 1.0):
    """Fractional effect as a function of concentration, Emax/Hill model.

    ``E = emax * C^h / (EC50^h + C^h)``

    Saturates, which is why a linear dose-response intuition fails at the top
    of the range in pharmacology as well as in the kinetics.
    """
    c = np.asarray(concentration, dtype=float)
    c = np.clip(c, 0.0, None)
    return emax * c**hill / (ec50**hill + c**hill)


def make_population(n: int = 400, dose_range=(10.0, 400.0), saturable: bool = True,
                    seed: int = 0, t_end: float = 240.0, km_ref: float = 8.0,
                    bsv: float = 1.0, age_effect: float = 0.0) -> dict:
    """Generate a virtual population with covariates and simulated outcomes.

    Clearance scales allometrically with weight and with renal function, which
    is roughly how real renally cleared drugs behave. Individual variability is
    log-normal, as it usually is for PK parameters.

    Set ``saturable=False`` for the null world in which the mechanistic model
    is correctly specified. That comparison is the check that the harness is
    working: if a correctly specified mechanistic model still loses, the bug is
    in the harness, not in the biology.

    ``t_end`` defaults to 240 h so that AUC is essentially complete. This
    matters more than it looks. With a short window, slow eliminators have not
    washed out when integration stops, their truncated AUC understates true
    exposure, and the apparent clearance ``dose / AUC`` is biased upward for
    exactly the subjects with the lowest clearance. That attenuates any
    covariate relationship fitted to it: at ``t_end=48`` the recovered GFR
    exponent drops from about 0.75 to about 0.60, which a reader would
    misinterpret as weaker renal dependence rather than as a truncation
    artifact. Shortening the window is a good exercise; leaving it short by
    accident is a good way to publish a wrong number.

    ``km_ref`` sets how strongly elimination saturates: saturation bites when
    central concentration approaches Km, so a *lower* Km means stronger
    non-linearity at a given dose. ``bsv`` scales all between-subject
    variability; ``bsv=0`` gives a noiseless population, which is the regime
    where a structural modelling error is easiest to see.

    These two knobs exist because the default regime turns out not to show what
    you might expect. With realistic variability and mild saturation, the
    penalty a learned model pays for being unable to extrapolate is smaller
    than the noise, and it does not show up in an error metric at all. Sweeping
    them is how you find the regime where the structural difference is
    detectable, which is a more useful thing to learn than any single
    comparison.

    ``age_effect`` adds a non-renal (for instance hepatic) decline in clearance
    with age, on top of the renal pathway that GFR already carries. It exists
    to create a *misspecification that is not correlated with dose*: the
    mechanistic model in ``compare.py`` regresses clearance on GFR and weight
    only, so with ``age_effect > 0`` it is wrong in a way that varies entirely
    inside the training region. That separates two failure modes an input
    novelty detector confuses when both happen to grow with dose.

    Returns a dict of arrays: ``dose``, ``weight``, ``gfr``, ``age``, ``auc``,
    ``cmax``, ``peak_effect``, and the true ``cl``.
    """
    rng = np.random.default_rng(seed)

    weight = rng.normal(72.0, 13.0, size=n).clip(40.0, 130.0)
    gfr = rng.normal(92.0, 26.0, size=n).clip(18.0, 150.0)       # mL/min/1.73m2
    age = rng.normal(54.0, 16.0, size=n).clip(18.0, 90.0)
    dose = rng.uniform(*dose_range, size=n)

    # allometric scaling plus log-normal between-subject variability
    b = float(bsv)
    age_factor = (age / 50.0) ** (-float(age_effect))
    cl = (5.0 * (gfr / 90.0) ** 0.75 * (weight / 70.0) ** 0.75 * age_factor
          * np.exp(rng.normal(0, 0.22 * b, n)))
    v1 = 30.0 * (weight / 70.0) * np.exp(rng.normal(0, 0.15 * b, n))
    q = 3.0 * np.exp(rng.normal(0, 0.20 * b, n))
    v2 = 45.0 * (weight / 70.0) * np.exp(rng.normal(0, 0.20 * b, n))
    km = float(km_ref) * np.exp(rng.normal(0, 0.25 * b, n))

    auc_out, cmax_out, effect_out = [], [], []
    for i in range(n):
        if saturable:
            # Vmax chosen so that low doses behave almost linearly:
            # at C << Km, Vmax*C/Km approximates CL*C.
            p = PKParams(CL=cl[i], V1=v1[i], Q=q[i], V2=v2[i],
                         Vmax=cl[i] * km[i], Km=km[i])
        else:
            p = PKParams(CL=cl[i], V1=v1[i], Q=q[i], V2=v2[i])
        out = simulate(p, dose[i], t_end=t_end)
        auc_out.append(auc(out["t"], out["concentration"]))
        cmax_out.append(float(out["concentration"].max()))
        effect_out.append(float(emax_effect(out["concentration"]).max()))

    return {
        "dose": dose, "weight": weight, "gfr": gfr, "age": age,
        "auc": np.asarray(auc_out), "cmax": np.asarray(cmax_out),
        "peak_effect": np.asarray(effect_out), "cl": cl,
        "saturable": saturable, "seed": seed, "km_ref": float(km_ref), "bsv": float(bsv),
        "age_effect": float(age_effect),
    }
