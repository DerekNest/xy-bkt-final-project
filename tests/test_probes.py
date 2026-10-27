"""Stage 6 Part B tests: leakage-free residualisation, the quadratic feature
map, and the synthetic circle that motivates the whole part."""

from __future__ import annotations

import numpy as np
import pytest

from src import probes


# ---------------------------------------------------------------------------
# Residualisation uses train-split means only
# ---------------------------------------------------------------------------

def test_residualisation_subtracts_train_mean_from_every_split():
    temperature = np.array([0.5] * 6 + [1.0] * 6)
    is_train = np.array([True, True, True, False, False, False] * 2)
    values = np.array([1.0, 2.0, 3.0, 10.0, 10.0, 10.0,
                       5.0, 5.0, 5.0, -4.0, -4.0, -4.0])
    out = probes.residualise_with_train_means(values, temperature, is_train)
    # Train mean at T=0.5 is 2, at T=1.0 is 5 -- applied to the held-out rows too.
    np.testing.assert_allclose(out[:6], [-1, 0, 1, 8, 8, 8])
    np.testing.assert_allclose(out[6:], [0, 0, 0, -9, -9, -9])


def test_residualisation_is_blind_to_held_out_values():
    """No leakage: changing every non-train value must leave the subtracted
    mean -- hence the train residuals, and the held-out residuals up to the
    change itself -- untouched."""
    rng = np.random.default_rng(0)
    temperature = np.repeat(np.linspace(0.5, 1.5, 8), 50)
    is_train = rng.random(temperature.size) < 0.7
    values = rng.normal(size=temperature.size) + temperature
    shifted = values.copy()
    shifted[~is_train] += rng.normal(scale=100.0, size=(~is_train).sum())

    before = probes.residualise_with_train_means(values, temperature, is_train)
    after = probes.residualise_with_train_means(shifted, temperature, is_train)
    np.testing.assert_allclose(after[is_train], before[is_train])
    np.testing.assert_allclose(after[~is_train] - before[~is_train],
                               (shifted - values)[~is_train])


def test_residualisation_refuses_a_temperature_with_no_training_rows():
    with pytest.raises(ValueError):
        probes.residualise_with_train_means(np.ones(4), np.array([1.0, 1.0, 2.0, 2.0]),
                                            np.array([True, True, False, False]))


def test_pooled_temperature_target_is_not_residualised():
    temperature = np.repeat([0.5, 1.0], 4)
    labels = {"temperature": temperature, "vortex_density": np.arange(8.0),
              "magnetization": np.arange(8.0), "energy_per_spin": np.arange(8.0)}
    targets = probes.build_targets(labels, np.ones(8, dtype=bool))
    np.testing.assert_array_equal(targets["temperature"], temperature)
    for name in ("rho_v_resid", "abs_m_resid", "energy_resid"):
        np.testing.assert_allclose(targets[name], [-1.5, -0.5, 0.5, 1.5] * 2)


# ---------------------------------------------------------------------------
# The quadratic/radial feature map
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("d", [1, 2, 4, 64])
def test_quadratic_feature_width(d):
    z = np.random.default_rng(d).normal(size=(7, d))
    assert probes.quadratic_features(z).shape == (7, 2 * d + 1 + d * (d - 1) // 2)


def test_quadratic_feature_contents():
    z = np.array([[3.0, 4.0, 1.0]])
    features = probes.quadratic_features(z)[0]
    np.testing.assert_allclose(features[:3], [3, 4, 1])            # z
    assert features[3] == pytest.approx(np.sqrt(26.0))             # |z|
    np.testing.assert_allclose(features[4:7], [9, 16, 1])          # z_i^2
    np.testing.assert_allclose(features[7:], [12, 3, 4])           # z_0z_1, z_0z_2, z_1z_2


# ---------------------------------------------------------------------------
# The synthetic circle: the exact situation fig19 was blind to
# ---------------------------------------------------------------------------

def _circle(n, rng):
    radius = rng.uniform(0.5, 2.0, size=n)
    angle = rng.uniform(0.0, 2 * np.pi, size=n)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]), radius


def test_radius_on_a_circle_is_invisible_to_linear_and_found_by_quadratic():
    rng = np.random.default_rng(1)
    splits = [_circle(n, rng) for n in (4000, 1000, 1000)]
    (z_tr, r_tr), (z_va, r_va), (z_te, r_te) = splits
    z_tr, z_va, z_te = probes.standardise(z_tr, z_va, z_te)
    y_tr, y_va = {"r": r_tr}, {"r": r_va}

    linear = probes.probe_linear(z_tr, z_va, z_te, y_tr, y_va)["r"]
    quadratic = probes.probe_quadratic(z_tr, z_va, z_te, y_tr, y_va)["r"]
    assert abs(probes.r2_score(r_te, linear["test_prediction"])) < 0.01
    assert probes.r2_score(r_te, quadratic["test_prediction"]) > 0.99


def test_knn_and_mlp_also_find_the_radius():
    rng = np.random.default_rng(2)
    (z_tr, r_tr), (z_va, r_va), (z_te, r_te) = [_circle(n, rng) for n in (3000, 800, 800)]
    z_tr, z_va, z_te = probes.standardise(z_tr, z_va, z_te)
    knn = probes.probe_knn(z_tr, z_va, z_te, {"r": r_tr}, {"r": r_va})["r"]
    assert probes.r2_score(r_te, knn["test_prediction"]) > 0.95
    pytest.importorskip("torch")
    mlp = probes.probe_mlp(z_tr, z_va, z_te, {"r": r_tr}, {"r": r_va}, seed=0)["r"]
    assert probes.r2_score(r_te, mlp["test_prediction"]) > 0.95


def test_pure_noise_target_scores_near_zero_for_every_probe():
    """The other half of the control: a probe that 'recovers' an independent
    target would be overfitting, and the val-chosen hyperparameters must stop it."""
    rng = np.random.default_rng(3)
    z = [rng.normal(size=(n, 4)) for n in (3000, 800, 800)]
    y = [rng.normal(size=n) for n in (3000, 800, 800)]
    z = probes.standardise(*z)
    for probe in (probes.probe_linear, probes.probe_quadratic, probes.probe_knn):
        result = probe(z[0], z[1], z[2], {"y": y[0]}, {"y": y[1]})["y"]
        assert probes.r2_score(y[2], result["test_prediction"]) < 0.02


# ---------------------------------------------------------------------------
# Ridge path and bootstrap
# ---------------------------------------------------------------------------

def test_ridge_with_negligible_penalty_matches_least_squares():
    rng = np.random.default_rng(4)
    x = [rng.normal(size=(n, 5)) for n in (500, 200, 200)]
    weights = rng.normal(size=5)
    y = [array @ weights + 0.1 * rng.normal(size=len(array)) for array in x]
    ridge = probes.probe_ridge(x[0], x[1], x[2], {"y": y[0]}, {"y": y[1]}, grid=(1e-12,))["y"]
    linear = probes.probe_linear(x[0], x[1], x[2], {"y": y[0]}, {"y": y[1]})["y"]
    np.testing.assert_allclose(ridge["test_prediction"], linear["test_prediction"], atol=1e-8)


def test_r2_is_not_clipped_below_zero():
    assert probes.r2_score(np.array([0.0, 1.0, 2.0]), np.array([2.0, 1.0, 0.0])) < 0


def test_block_bootstrap_stays_within_temperature_and_keeps_blocks_whole():
    temperature = np.repeat([0.5, 1.0, 1.5], 90)
    rng = np.random.default_rng(5)
    draws = probes.block_bootstrap_indices(temperature, block=30, n_resamples=50, rng=rng)
    assert draws.shape == (50, 270)
    for draw in draws:
        # Each temperature contributes exactly as many rows as it has.
        np.testing.assert_array_equal(np.unique(temperature[draw], return_counts=True)[1],
                                      [90, 90, 90])
        # Rows come in runs of 30 consecutive indices that start on a block edge.
        starts = draw[::30]
        assert np.all(starts % 30 == 0)
        np.testing.assert_array_equal(draw.reshape(-1, 30) - starts[:, None],
                                      np.tile(np.arange(30), (len(starts), 1)))


def test_bootstrap_of_a_perfect_prediction_is_exactly_one():
    temperature = np.repeat([0.5, 1.0], 60)
    target = np.random.default_rng(6).normal(size=120)
    draws = probes.block_bootstrap_indices(temperature, 30, 20, np.random.default_rng(7))
    np.testing.assert_allclose(probes.bootstrap_r2(target, target[None, :], draws), 1.0)


def test_model_list_matches_the_brief():
    from src import config_io

    rows = probes.model_list(config_io.load_config())
    # Per L: 1 PCA + 3 AE + 4 beta_kl x 3 VAE = 16, at two sizes; plus the
    # L = 16 latent_dim sweep (8, 16, 32, 64) x (1 PCA + 3 AE + 3 VAE) = 28.
    assert len(rows) == 2 * 16 + 28
    names = {(r["size"], probes.model_name(r), r["seed"]) for r in rows}
    assert len(names) == len(rows)
