"""Stage 6 Part C tests: the KSG estimator against analytic Gaussian MI, its
behaviour on independent and discrete targets, and the pooled-residual
artefact that motivated binning by temperature."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

from src import mutual_info as mi


def _gaussian_pair(rho, n, rng):
    x = rng.normal(size=n)
    return x, rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)


@pytest.mark.parametrize("rho", [0.3, 0.6, 0.9])
@pytest.mark.parametrize("k", [3, 5, 10])
def test_ksg_matches_analytic_gaussian_mi_in_one_dimension(rho, k):
    x, y = _gaussian_pair(rho, 4000, np.random.default_rng(int(rho * 10) + k))
    assert mi.ksg_mutual_info(x, y, k) == pytest.approx(-0.5 * np.log(1 - rho**2), abs=0.03)


@pytest.mark.parametrize("k", [3, 5, 10])
def test_ksg_matches_analytic_gaussian_mi_for_four_dimensional_z(k):
    """For jointly Gaussian (z, y), I = -1/2 ln(1 - R^2) with R^2 the multiple
    correlation; here y depends on all four coordinates at once, so no single
    dimension carries the full information.  The noise is set so the true MI
    is ~0.3 nats, the top of the range the latents actually show; at ~0.6 nats
    k = 10 underestimates by ~0.06, the known large-k bias of KSG, which the
    calibration table reports rather than hides."""
    rng = np.random.default_rng(k)
    n, weights, noise = 4000, np.array([0.5, -0.4, 0.3, 0.2]), 0.8
    z = rng.normal(size=(n, 4))
    y = z @ weights + noise * rng.normal(size=n)
    r2 = weights @ weights / (weights @ weights + noise**2)
    assert mi.ksg_mutual_info(z, y, k) == pytest.approx(-0.5 * np.log(1 - r2), abs=0.05)


@pytest.mark.parametrize("d", [1, 4])
def test_ksg_gives_zero_for_independent_variables(d):
    rng = np.random.default_rng(10 + d)
    estimates = [mi.ksg_mutual_info(rng.normal(size=(2000, d)), rng.normal(size=2000), 5)
                 for _ in range(5)]
    assert abs(np.mean(estimates)) < 0.01
    assert max(abs(e) for e in estimates) < 0.03


def test_ksg_sees_information_spread_across_dimensions():
    """y = |z| on a 2-D Gaussian: each coordinate alone carries little, the
    pair carries a lot.  The per-dimension maximum (the Stage 5 aggregator)
    is far below the joint estimate."""
    rng = np.random.default_rng(20)
    z = rng.normal(size=(3000, 2))
    y = np.linalg.norm(z, axis=1) + 0.05 * rng.normal(size=3000)
    joint = mi.ksg_mutual_info(z, y, 5)
    per_dim = max(mi.ksg_mutual_info(z[:, d], y, 5) for d in range(2))
    assert joint > 1.0
    assert per_dim < 0.5 * joint


def test_ksg_on_a_discrete_target_matches_numerical_mi():
    """rho_v is a count, so the target has ties.  Binary y with Gaussian
    x | y ~ N(+-mu, 1): the exact MI is H(x) - H(x | y), integrated numerically,
    and the jittered KSG must reproduce it."""
    mu, n = 1.0, 4000
    rng = np.random.default_rng(30)
    y = rng.integers(0, 2, size=n).astype(float)
    x = np.where(y == 1, mu, -mu) + rng.normal(size=n)

    def mixture(t):
        return 0.5 * (stats.norm.pdf(t, mu) + stats.norm.pdf(t, -mu))

    h_x, _ = integrate.quad(lambda t: -mixture(t) * np.log(mixture(t)), -12, 12)
    exact = h_x - 0.5 * np.log(2 * np.pi * np.e)
    z, y_prepared = mi.prepare_bin(x[:, None], y, rng)
    assert mi.ksg_mutual_info(z, y_prepared, 5) == pytest.approx(exact, abs=0.03)


def test_constant_target_bins_contribute_exactly_zero():
    rng = np.random.default_rng(40)
    temperature = np.repeat([0.5, 1.0], 300)
    z = rng.normal(size=(600, 3))
    y = np.where(temperature == 0.5, 0.0, z[:, 0] + 0.1 * rng.normal(size=600))
    result = mi.within_temperature_mi(z, y, temperature, k_values=(5,))
    assert result["per_bin"][5][0] == 0.0
    assert result["per_bin"][5][1] > 1.0
    assert result["mean"][5] == pytest.approx(result["per_bin"][5][1] / 2)


def test_collapsed_latent_dimensions_are_dropped_not_fatal():
    rng = np.random.default_rng(41)
    z = np.column_stack([rng.normal(size=300), np.zeros(300)])
    prepared = mi.prepare_bin(z, z[:, 0] + rng.normal(size=300), rng)
    assert prepared[0].shape == (300, 1)


def test_within_bin_shuffle_null_is_centred_on_zero():
    rng = np.random.default_rng(42)
    temperature = np.repeat(np.linspace(0.5, 1.5, 8), 300)
    z = rng.normal(size=(len(temperature), 4))
    y = z[:, 0] + rng.normal(size=len(temperature))
    result = mi.within_temperature_mi(z, y, temperature, k_values=(5,), n_null=5, seed=1)
    assert abs(result["null"].mean()) < 0.02
    assert result["mean"][5] > 0.2


def test_pooled_residuals_manufacture_mi_that_binning_does_not():
    """The Stage 5 artefact, isolated.  Inside each temperature z and y are
    INDEPENDENT, but both spreads grow with T.  Subtracting per-T means leaves
    residuals that are still dependent through T (big |z| goes with big |y|),
    so pooled-residual MI is clearly positive.  Binning by T gets ~0."""
    rng = np.random.default_rng(43)
    grid = np.linspace(0.5, 1.5, 16)
    temperature = np.repeat(grid, 300)
    spread = np.repeat(np.exp(2 * (grid - 0.5)), 300)
    z = spread[:, None] * rng.normal(size=(len(temperature), 2))
    y = spread * rng.normal(size=len(temperature))
    pooled = mi.stage5_style_mi(z, y, temperature, pooled=True, multivariate=True, k=5)
    binned = mi.stage5_style_mi(z, y, temperature, pooled=False, multivariate=True, k=5)
    assert pooled > 0.05
    assert abs(binned) < 0.02


def test_calibration_recovers_known_mi_at_low_dimension():
    rows = mi.calibrate(dims=(1,), true_mi=(0.2,), n=300, repeats=10, k_values=(5,), seed=3)
    assert rows[0]["k5_mean"] == pytest.approx(0.2, abs=0.04)
