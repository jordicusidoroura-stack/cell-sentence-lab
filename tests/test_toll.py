import numpy as np
import pytest

from cellsentence.toll import GENE_CLASSES, make_toll_dataset


def test_shapes_and_classes():
    ds = make_toll_dataset(n_genes=120, n_stress=30, n_compounds=8, replicates=2, seed=0)
    assert ds.delta.shape == ds.toll_component.shape == ds.target_component.shape
    assert set(np.unique(ds.gene_class)) <= set(GENE_CLASSES)
    assert (ds.gene_class == "stress").sum() == 30


def test_components_sum_to_the_observation_up_to_noise():
    ds = make_toll_dataset(n_genes=200, n_compounds=10, noise=0.0, seed=1)
    assert np.allclose(ds.delta, ds.toll_component + ds.target_component)


def test_toll_lives_only_on_stress_genes():
    ds = make_toll_dataset(n_genes=200, n_stress=40, n_compounds=6, seed=2)
    assert np.allclose(ds.toll_component[:, ~ds.mask("stress")], 0.0)


def test_target_never_touches_stress_genes():
    ds = make_toll_dataset(n_genes=200, n_stress=40, n_compounds=6, seed=3)
    assert np.allclose(ds.target_component[:, ds.mask("stress")], 0.0)


def test_toll_is_shared_in_direction_across_compounds():
    """Every compound pushes the stress genes the same way; that is the point."""
    ds = make_toll_dataset(n_genes=200, n_stress=40, n_compounds=12, noise=0.0, seed=4)
    s = ds.mask("stress")
    by_c = {}
    for c, row in zip(ds.compounds, ds.toll_component[:, s]):
        by_c.setdefault(c, []).append(row)
    means = np.vstack([np.mean(v, axis=0) for v in by_c.values()])
    corr = np.corrcoef(means)
    assert corr[np.triu_indices_from(corr, k=1)].min() > 0.99


def test_target_is_not_shared():
    ds = make_toll_dataset(n_genes=300, n_compounds=12, noise=0.0, seed=5)
    t = ds.mask("target")
    by_c = {}
    for c, row in zip(ds.compounds, ds.target_component[:, t]):
        by_c.setdefault(c, []).append(row)
    means = np.vstack([np.mean(v, axis=0) for v in by_c.values()])
    corr = np.corrcoef(means)
    assert abs(np.median(corr[np.triu_indices_from(corr, k=1)])) < 0.3


def test_toll_saturates_with_dose():
    ds = make_toll_dataset(n_genes=300, n_compounds=4, doses=(0.1, 2.0, 100.0),
                           dose_ec50=2.0, noise=0.0, seed=6)
    s = ds.mask("stress")
    mag = {d: np.abs(ds.toll_component[ds.dose == d][:, s]).mean() for d in (0.1, 2.0, 100.0)}
    assert mag[0.1] < mag[2.0] < mag[100.0]
    # 1000x the dose from EC50 gives less than 2x the effect: saturation
    assert mag[100.0] / mag[2.0] < 2.0


def test_unknown_gene_class_raises():
    ds = make_toll_dataset(n_genes=300, n_compounds=4, seed=0)
    with pytest.raises(ValueError):
        ds.mask("nonsense")


def test_target_genes_stay_a_minority():
    """With many compounds, targets must not swallow the genome."""
    ds = make_toll_dataset(n_genes=400, n_stress=80, n_target_block=80,
                           n_compounds=60, seed=0)
    assert (ds.gene_class == "target").sum() <= 80
    assert (ds.gene_class == "other").sum() >= 240


def test_toll_magnitude_tracks_reactivity():
    """At a fixed dose, the chemical property sets how large the toll is."""
    ds = make_toll_dataset(n_genes=300, n_compounds=30, noise=0.0, seed=7)
    s = ds.mask("stress")
    at_one = ds.dose == 1.0
    mag = np.abs(ds.toll_component[at_one][:, s]).mean(axis=1)
    assert np.corrcoef(mag, ds.reactivity[at_one])[0, 1] > 0.99


def test_block_sizes_are_validated():
    with pytest.raises(ValueError):
        make_toll_dataset(n_genes=100, n_stress=80, n_target_block=80)
    with pytest.raises(ValueError):
        make_toll_dataset(n_genes=400, n_target_block=10, n_target_per_compound=50)
