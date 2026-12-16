import numpy as np

from cellsentence.baselines import MeanShiftBaseline
from cellsentence.metrics import pearson_delta
from cellsentence.toy import make_toy_dataset


def test_shapes_and_nonnegativity():
    ds = make_toy_dataset(n_genes=50, n_compounds=6, n_cell_lines=2, replicates=2, seed=0)
    assert ds.control.shape == ds.perturbed.shape
    assert ds.perturbed.shape[1] == 50
    assert len(ds) == ds.perturbed.shape[0] == 6 * 2 * 2
    assert (ds.perturbed >= 0).all()


def test_reproducible():
    a = make_toy_dataset(n_genes=20, n_compounds=4, seed=3)
    b = make_toy_dataset(n_genes=20, n_compounds=4, seed=3)
    assert np.allclose(a.delta, b.delta)


def test_mean_shift_is_a_strong_baseline():
    """The shared effect should dominate, as it does in real data."""
    ds = make_toy_dataset(n_genes=200, n_compounds=12, replicates=3, seed=1)
    m = MeanShiftBaseline().fit(ds.compounds, ds.delta)
    scores = [pearson_delta(m.predict(c), d) for c, d in zip(ds.compounds, ds.delta)]
    assert np.mean(scores) > 0.5


def test_chemistry_can_be_switched_off():
    """With chemistry_effect=0 there is no compound-specific signal to find."""
    ds = make_toy_dataset(n_genes=100, n_compounds=12, chemistry_effect=0.0, seed=2)
    by_cmpd = {}
    for c, d in zip(ds.compounds, ds.delta):
        by_cmpd.setdefault(c, []).append(d)
    means = np.vstack([np.mean(v, axis=0) for v in by_cmpd.values()])
    spread = means.std(axis=0).mean()
    assert spread < 0.35      # only cell-line and noise variation remain


def test_combination_dataset_shapes_and_labels():
    from cellsentence.toy import make_combination_dataset
    ds = make_combination_dataset(n_genes=40, n_singles=6, n_combinations=5,
                                  n_cell_lines=2, replicates=2, seed=0)
    singles = [c for c in ds.compounds if isinstance(c, str)]
    combos = [c for c in ds.compounds if isinstance(c, tuple)]
    assert len(set(singles)) == 6
    assert len(set(combos)) == 5
    assert ds.perturbed.shape == ds.control.shape
    assert (ds.perturbed >= 0).all()


def test_additive_baseline_is_near_optimal_in_an_additive_world():
    """With interaction=0, nothing should beat simple addition of the singles."""
    from cellsentence.toy import make_combination_dataset
    from cellsentence.baselines import AdditiveBaseline, MeanShiftBaseline
    ds = make_combination_dataset(n_genes=200, n_singles=8, n_combinations=10,
                                  replicates=4, interaction=0.0, noise=0.15, seed=1)
    add = AdditiveBaseline().fit(ds.compounds, ds.delta)
    mean = MeanShiftBaseline().fit(ds.compounds, ds.delta)
    combos = [i for i, c in enumerate(ds.compounds) if isinstance(c, tuple)]
    a = np.mean([pearson_delta(add.predict(ds.compounds[i]), ds.delta[i]) for i in combos])
    m = np.mean([pearson_delta(mean.predict(ds.compounds[i]), ds.delta[i]) for i in combos])
    assert a > m, f"additive {a:.3f} should beat mean-shift {m:.3f} in an additive world"
