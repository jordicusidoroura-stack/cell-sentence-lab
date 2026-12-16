"""Mechanism versus learning, on one prediction task.

Both contenders are given the same training data and asked the same question:
what will this patient's drug exposure (AUC) be at this dose?

* The **mechanistic** contender assumes one-compartment linear kinetics. It
  estimates each training subject's apparent clearance as ``dose / AUC``,
  regresses log clearance on log covariates, and predicts
  ``AUC = dose / CL_hat``. Exposure is proportional to dose by construction.
* The **learned** contender is a gradient-boosted regressor on the raw
  covariates including dose. It assumes nothing about kinetics.

Held out by **dose range**, these two fail in opposite directions, and that
contrast is the lesson. Gradient boosting is a tree ensemble, so it cannot
produce a prediction outside the range of values it saw in training: beyond the
training doses its predictions flatten. The mechanistic model extrapolates
because its functional form says how to, but it is biased wherever the real
system saturates and the model says it does not.

Neither failure is a defect of the implementation. They are properties of the
model classes, which is exactly why knowing which class you are holding matters
more than any accuracy number.
"""
from __future__ import annotations

import numpy as np

__all__ = ["MechanisticAUC", "LearnedAUC", "dose_split", "run_comparison", "COVARIATES"]

COVARIATES = ("dose", "weight", "gfr", "age")


def _design(weight, gfr):
    """Log-space design matrix for the clearance covariate model."""
    weight = np.asarray(weight, dtype=float)
    gfr = np.asarray(gfr, dtype=float)
    return np.column_stack([
        np.ones_like(weight),
        np.log(gfr / 90.0),
        np.log(weight / 70.0),
    ])


class MechanisticAUC:
    """One-compartment linear PK with an allometric covariate model.

    Fitted with least squares in log space, which both matches how population
    PK covariate models are usually written and avoids the near-constant-column
    pitfalls of a bare linear regression on unscaled data.

    After fitting, ``coef_`` holds ``[log CL at reference, GFR exponent, weight
    exponent]``. In the linear world the generator uses exponents of 0.75 for
    both, so recovering something near 0.75 is a sign the fit is working.
    """

    def fit(self, dose, weight, gfr, age, auc_observed):
        dose = np.asarray(dose, dtype=float)
        auc_observed = np.asarray(auc_observed, dtype=float)
        if np.any(auc_observed <= 0):
            raise ValueError("AUC must be positive to estimate clearance")

        cl_apparent = dose / auc_observed          # noncompartmental estimate
        X = _design(weight, gfr)
        self.coef_, *_ = np.linalg.lstsq(X, np.log(cl_apparent), rcond=None)
        return self

    def predict(self, dose, weight, gfr, age):
        dose = np.asarray(dose, dtype=float)
        cl_hat = np.exp(_design(weight, gfr) @ self.coef_)
        return dose / cl_hat                        # linear in dose, always


class LearnedAUC:
    """Gradient-boosted regression on the covariates, dose included.

    Makes no kinetic assumption, which is its strength inside the training
    range and its undoing outside it.
    """

    def __init__(self, **kwargs):
        from sklearn.ensemble import GradientBoostingRegressor

        params = dict(n_estimators=400, max_depth=3, learning_rate=0.05, random_state=0)
        params.update(kwargs)
        self.model = GradientBoostingRegressor(**params)

    def fit(self, dose, weight, gfr, age, auc_observed):
        X = np.column_stack([dose, weight, gfr, age]).astype(float)
        self.model.fit(X, np.asarray(auc_observed, dtype=float))
        return self

    def predict(self, dose, weight, gfr, age):
        X = np.column_stack([dose, weight, gfr, age]).astype(float)
        return self.model.predict(X)


def dose_split(dose, quantile: float = 0.70):
    """Train on the lower doses, test on the higher ones.

    This is the extrapolation test. A random split over the same data is the
    interpolation test, and the gap between the two is the whole point.
    """
    dose = np.asarray(dose, dtype=float)
    cut = float(np.quantile(dose, quantile))
    train = np.flatnonzero(dose < cut)
    test = np.flatnonzero(dose >= cut)
    return train, test, cut


def _scores(pred, truth) -> dict:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    err = pred - truth
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_%": float(np.mean(np.abs(err / truth)) * 100.0),
        "bias_%": float(np.mean(err / truth) * 100.0),
    }


def run_comparison(pop: dict, quantile: float = 0.70, seed: int = 0) -> dict:
    """Fit both contenders and score them on interpolation and extrapolation.

    ``pop`` is the dict returned by ``cellsentence.pk.make_population``.

    Returns a dict with a ``rows`` list of result records and the dose cut
    used, ready to put in a DataFrame.
    """
    rng = np.random.default_rng(seed)
    n = pop["dose"].shape[0]

    tr_extrap, te_extrap, cut = dose_split(pop["dose"], quantile)

    # Interpolation control: a random split of the same size, so the only
    # difference between the two settings is *which* doses are held out.
    perm = rng.permutation(n)
    te_interp = np.sort(perm[: te_extrap.shape[0]])
    tr_interp = np.sort(perm[te_extrap.shape[0]:])

    def fields(idx):
        return (pop["dose"][idx], pop["weight"][idx], pop["gfr"][idx],
                pop["age"][idx], pop["auc"][idx])

    rows = []
    for setting, (tr, te) in (("interpolation (random doses)", (tr_interp, te_interp)),
                              ("extrapolation (high doses held out)", (tr_extrap, te_extrap))):
        d, w, g, a, y = fields(tr)
        dt, wt, gt, at, yt = fields(te)
        for name, model in (("mechanistic", MechanisticAUC()), ("learned", LearnedAUC())):
            model.fit(d, w, g, a, y)
            rows.append({"setting": setting, "model": name,
                         "n_train": len(tr), "n_test": len(te),
                         **_scores(model.predict(dt, wt, gt, at), yt)})

    return {"rows": rows, "dose_cut": cut, "saturable": pop.get("saturable", True)}
