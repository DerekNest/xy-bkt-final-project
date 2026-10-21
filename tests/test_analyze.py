"""Stage 5 tests: vortex-preservation statistics, latent-physics association,
and the Pearson/mutual-information distinction."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src import analyze, config_io, dataset as data_module, observables as ob, xy_model as xy


@pytest.fixture(scope="module")
def config():
    return config_io.load_config()


# ---------------------------------------------------------------------------
# Vortex preservation -- the central measurement
# ---------------------------------------------------------------------------

def test_perfect_preservation_gives_unit_slope_ratio_and_correlation():
    rng = np.random.default_rng(0)
    original = rng.random(500) * 0.1
    result = analyze.vortex_preservation(original, original.copy())
    assert result["slope"] == pytest.approx(1.0)
    assert result["ratio"] == pytest.approx(1.0)
    assert result["pearson"] == pytest.approx(1.0)


def test_total_destruction_gives_zero_slope_and_ratio():
    """A model that reconstructs vortex-free configurations from everything --
    the failure mode the project is looking for."""
    rng = np.random.default_rng(1)
    original = rng.random(500) * 0.1
    result = analyze.vortex_preservation(original, np.zeros_like(original))
    assert result["slope"] == pytest.approx(0.0)
    assert result["ratio"] == pytest.approx(0.0)
    assert math.isnan(result["pearson"])    # undefined, not zero


def test_halved_density_gives_half_slope():
    rng = np.random.default_rng(2)
    original = rng.random(400) * 0.1
    result = analyze.vortex_preservation(original, 0.5 * original)
    assert result["slope"] == pytest.approx(0.5)
    assert result["ratio"] == pytest.approx(0.5)
    assert result["pearson"] == pytest.approx(1.0)


def test_slope_and_correlation_separate_two_different_failure_modes():
    """A model could reproduce the AVERAGE vortex density while placing the
    vortices at random.  That shows as slope ~ 1 with low correlation, and is
    a completely different claim from 'vortices preserved'.  Reporting slope
    alone would hide it, which is why all three statistics exist.
    """
    rng = np.random.default_rng(3)
    original = rng.random(2000) * 0.1
    shuffled = rng.permutation(original)          # same distribution, no pairing

    faithful = analyze.vortex_preservation(original, original)
    scrambled = analyze.vortex_preservation(original, shuffled)

    assert scrambled["ratio"] == pytest.approx(1.0, abs=0.02)
    assert abs(scrambled["pearson"]) < 0.1
    assert faithful["pearson"] > 0.99


def test_vortex_preservation_handles_an_all_zero_original():
    result = analyze.vortex_preservation(np.zeros(10), np.zeros(10))
    assert math.isnan(result["slope"])
    assert math.isnan(result["ratio"])


# ---------------------------------------------------------------------------
# Pearson vs mutual information
# ---------------------------------------------------------------------------

def test_pearson_matrix_recovers_a_planted_linear_relationship():
    rng = np.random.default_rng(4)
    latent = rng.normal(size=(2000, 4))
    targets = {"a": 3.0 * latent[:, 1] + 0.01 * rng.normal(size=2000),
               "b": rng.normal(size=2000)}
    result = analyze.pearson_matrix(latent, targets)
    assert result.shape == (4, 2)
    assert result[1, 0] > 0.99          # dimension 1 drives target a
    assert result[0, 0] < 0.2
    assert np.nanmax(result[:, 1]) < 0.2


def test_pearson_uses_absolute_value_because_latent_sign_is_arbitrary():
    """Negating a latent axis is a symmetry of both the AE and the VAE, so a
    signed correlation would average to zero over seeds and destroy real
    structure."""
    rng = np.random.default_rng(5)
    latent = rng.normal(size=(1000, 4))
    target = {"a": -5.0 * latent[:, 2]}
    assert analyze.pearson_matrix(latent, target)[2, 0] == pytest.approx(1.0, abs=1e-6)


def test_collapsed_dimension_gives_nan_not_zero():
    """A dead dimension is UNDEFINED with respect to any observable, which is a
    different statement from 'uncorrelated'.  Stage 4 produced runs with zero
    active dimensions, so this case is real."""
    rng = np.random.default_rng(6)
    latent = rng.normal(size=(500, 4))
    latent[:, 3] = 0.0                       # collapsed
    result = analyze.pearson_matrix(latent, {"a": rng.normal(size=500)})
    assert math.isnan(result[3, 0])
    assert np.isfinite(result[0, 0])


def test_mutual_information_finds_dependence_that_pearson_misses():
    """THE reason both are reported.  For y = x^2 with x symmetric about zero,
    the Pearson correlation is ~0 while y is a deterministic function of x.
    A latent dimension could track rho_v through any such map and look
    uninformative to a linear measure.
    """
    rng = np.random.default_rng(7)
    latent = rng.uniform(-1, 1, size=(4000, 4))
    targets = {"quadratic": latent[:, 0] ** 2}

    pearson = analyze.pearson_matrix(latent, targets)
    mutual = analyze.mutual_info_matrix(latent, targets, n_neighbors=3, seed=0)

    assert pearson[0, 0] < 0.15, "Pearson should be near zero for a symmetric parabola"
    assert mutual[0, 0] > 0.3, "MI should detect the deterministic dependence"
    assert mutual[0, 0] > 3 * np.nanmax(mutual[1:, 0]), "and localise it to dimension 0"


def test_mutual_information_is_near_zero_for_independent_variables():
    rng = np.random.default_rng(8)
    latent = rng.normal(size=(3000, 4))
    mutual = analyze.mutual_info_matrix(latent, {"noise": rng.normal(size=3000)},
                                        n_neighbors=3, seed=0)
    assert np.nanmax(mutual) < 0.08


def test_mutual_information_skips_collapsed_dimensions():
    rng = np.random.default_rng(9)
    latent = rng.normal(size=(1500, 4))
    latent[:, 1] = 2.5                      # constant -> collapsed
    mutual = analyze.mutual_info_matrix(latent, {"a": latent[:, 0]},
                                        n_neighbors=3, seed=0)
    assert math.isnan(mutual[1, 0])
    assert mutual[0, 0] > 0.5


def test_mutual_information_subsamples_reproducibly():
    rng = np.random.default_rng(10)
    latent = rng.normal(size=(8000, 4))
    targets = {"a": latent[:, 0] + 0.1 * rng.normal(size=8000)}
    first = analyze.mutual_info_matrix(latent, targets, 3, seed=0, subsample=2000)
    second = analyze.mutual_info_matrix(latent, targets, 3, seed=0, subsample=2000)
    assert np.allclose(first, second, equal_nan=True)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def test_aggregate_means_over_seeds_and_ignores_nan():
    records = [
        {"kind": "vae", "size": 16, "beta_kl": 1.0, "seed": 0, "x": 1.0},
        {"kind": "vae", "size": 16, "beta_kl": 1.0, "seed": 1, "x": 3.0},
        {"kind": "vae", "size": 16, "beta_kl": 1.0, "seed": 2, "x": float("nan")},
        {"kind": "vae", "size": 16, "beta_kl": 3.0, "seed": 0, "x": 99.0},
        {"kind": "vae", "size": 32, "beta_kl": 1.0, "seed": 0, "x": 99.0},
    ]
    mean, spread = analyze.aggregate(records, "x", "vae", 16, 1.0)
    assert mean == pytest.approx(2.0)
    assert spread == pytest.approx(1.0)


def test_aggregate_returns_nan_when_nothing_matches():
    mean, spread = analyze.aggregate([], "x", "vae", 8, 1.0)
    assert math.isnan(mean) and math.isnan(spread)


def test_all_runs_enumerates_the_whole_sweep(config):
    jobs = analyze.all_runs(config)
    n_beta = len(config["models"]["vae"]["beta_kl_values"])
    n_seeds = len(config["seeds"]["model"])
    n_sizes = len(config["lattice"]["sizes"])
    assert len(jobs) == n_sizes * (1 + n_seeds + n_beta * n_seeds)
    assert len(set(jobs)) == len(jobs)


# ---------------------------------------------------------------------------
# End-to-end sanity on real configurations
# ---------------------------------------------------------------------------

def test_identity_reconstruction_preserves_vortices_exactly():
    """Calibration of the whole measurement chain: if the 'reconstruction' is
    the original, the vortex densities must agree exactly, through the same
    encode/decode path the models use."""
    sampler = xy.WolffSampler(16, 1.1, seed=11)
    sampler.run(400)
    configs = []
    for _ in range(40):
        sampler.run(4)
        configs.append(sampler.theta.copy())
    theta = np.stack(configs)

    round_tripped = data_module.decode(data_module.encode(theta))
    original = ob.vortex_density(theta)
    recovered = ob.vortex_density(round_tripped)

    assert np.allclose(original, recovered)
    result = analyze.vortex_preservation(original, recovered)
    assert result["slope"] == pytest.approx(1.0, abs=1e-6)
    assert result["pearson"] == pytest.approx(1.0, abs=1e-9)


def test_smoothing_a_configuration_destroys_vortices():
    """The opposite calibration: a blurred angle field should lose vortices,
    so the measurement must report a slope well below 1.  This is the signal
    the central result plot is looking for."""
    sampler = xy.WolffSampler(16, 1.3, seed=12)
    sampler.run(400)
    configs = []
    for _ in range(40):
        sampler.run(4)
        configs.append(sampler.theta.copy())
    theta = np.stack(configs)

    # Average each spin VECTOR with its four neighbours, then renormalise.
    # Vectors, not angles, because averaging angles across the branch cut is
    # meaningless.
    cos, sin = np.cos(theta), np.sin(theta)
    for _ in range(3):
        cos_s = sum(np.roll(cos, s, axis=a) for s in (-1, 1) for a in (1, 2)) + cos
        sin_s = sum(np.roll(sin, s, axis=a) for s in (-1, 1) for a in (1, 2)) + sin
        norm = np.sqrt(cos_s**2 + sin_s**2) + 1e-12
        cos, sin = cos_s / norm, sin_s / norm
    smoothed = np.arctan2(sin, cos)

    original = ob.vortex_density(theta)
    blurred = ob.vortex_density(smoothed)
    assert blurred.mean() < 0.5 * original.mean()
    assert analyze.vortex_preservation(original, blurred)["slope"] < 0.6


def test_encode_and_reconstruct_accepts_float64_angles(config):
    """Angles are held in float64 on the numpy side for the winding sum, but
    MPS has no float64 at all -- the device boundary must cast.  This test
    would have caught the failure on the first analysis run."""
    from src import models
    device = torch.device("cpu")
    model = models.build_model("vae", 8, config).to(device).eval()
    theta = np.random.default_rng(20).uniform(-math.pi, math.pi, size=(16, 8, 8))
    assert theta.dtype == np.float64

    latent, reconstructed = analyze.encode_and_reconstruct(model, "vae", theta, device)
    assert latent.shape == (16, config["models"]["latent_dim"])
    assert reconstructed.shape == (16, 8, 8)
    assert np.all(np.abs(reconstructed) <= math.pi + 1e-5)


def test_residualising_by_temperature_removes_a_pure_temperature_signal():
    """A latent that encodes ONLY temperature must show zero association with
    rho_v once the temperature-conditional mean is removed.  Without this
    control, such a latent would look like it had learned vortex physics,
    because rho_v is a steep monotone function of T."""
    rng = np.random.default_rng(21)
    temperature = np.repeat(np.linspace(0.5, 1.5, 20), 200)
    # rho_v depends only on T; the latent also depends only on T.
    rho = np.exp(3 * temperature) + 0.0 * rng.normal(size=temperature.size)
    latent = np.stack([2 * temperature, rng.normal(size=temperature.size)], axis=1)

    raw = analyze.pearson_matrix(latent, {"rho": rho})
    assert raw[0, 0] > 0.9, "before the control, the T-only latent looks informative"

    within = analyze.pearson_matrix(
        analyze.residualise_by_temperature(latent, temperature),
        {"rho": analyze.residualise_by_temperature(rho, temperature)})
    assert not np.isfinite(within[0, 0]) or within[0, 0] < 0.1


def test_residualising_preserves_genuine_within_temperature_structure():
    """The complement: a latent that tracks per-configuration rho_v at fixed T
    must survive the control."""
    rng = np.random.default_rng(22)
    temperature = np.repeat(np.linspace(0.5, 1.5, 20), 200)
    fluctuation = rng.normal(size=temperature.size)
    rho = np.exp(3 * temperature) + fluctuation          # T trend + real scatter
    latent = np.stack([fluctuation, rng.normal(size=temperature.size)], axis=1)

    within = analyze.pearson_matrix(
        analyze.residualise_by_temperature(latent, temperature),
        {"rho": analyze.residualise_by_temperature(rho, temperature)})
    assert within[0, 0] > 0.9


def test_residualise_leaves_zero_mean_within_each_temperature():
    rng = np.random.default_rng(23)
    temperature = np.repeat([0.5, 1.0, 1.5], 50)
    values = rng.normal(size=150) + temperature * 10
    out = analyze.residualise_by_temperature(values, temperature)
    for t in np.unique(temperature):
        assert abs(out[temperature == t].mean()) < 1e-12


# ---------------------------------------------------------------------------
# latent_dim sweep: paths must not collide with the completed sweep
# ---------------------------------------------------------------------------

def test_run_paths_are_distinct_across_latent_dims(config):
    """The bug this guards against is silent and severe: without the latent_dim
    suffix, a latent_dim = 64 run would find the existing latent_dim = 4
    history.json, skip training, and report the OLD result as if it were new.
    """
    from src.train import run_directory
    paths = {ld: run_directory(config, 32, "vae", 1.0, 0, None, ld)
             for ld in (4, 8, 16, 32, 64)}
    assert len(set(paths.values())) == 5, "latent_dim must disambiguate run paths"

    analyses = {ld: analyze.analysis_path(config, 32, "vae", 1.0, 0, None, ld)
                for ld in (4, 8, 16, 32, 64)}
    assert len(set(analyses.values())) == 5


def test_default_latent_dim_keeps_the_existing_paths_byte_identical(config):
    """Stage 3-5 results are already on disk.  Passing the default latent_dim
    explicitly, or not at all, must resolve to exactly the same path."""
    from src.train import run_directory
    default = config["models"]["latent_dim"]
    for kind, beta_kl in (("vae", 1.0), ("ae", 0.0), ("pca", 0.0)):
        implicit = run_directory(config, 32, kind, beta_kl, 0)
        explicit = run_directory(config, 32, kind, beta_kl, 0, None, default)
        assert implicit == explicit
        assert "_ld" not in implicit.name
        assert analyze.analysis_path(config, 32, kind, beta_kl, 0) == \
            analyze.analysis_path(config, 32, kind, beta_kl, 0, None, default)


def test_non_default_latent_dim_is_marked_in_the_path(config):
    from src.train import run_directory
    path = run_directory(config, 32, "vae", 1.0, 0, None, 64)
    assert path.name.endswith("_ld64")


# ---------------------------------------------------------------------------
# Capacity curve and MSE-indifference probe (added after external review)
# ---------------------------------------------------------------------------

def test_pca_capacity_curve_is_anchored_at_perfect_reconstruction(config):
    """At k = 2N, PCA reconstructs exactly, so the slope must be 1.0 by
    construction.  That anchor is what makes the curve a measurement of how
    many dimensions vortices need, rather than an extrapolation."""
    curve = analyze.pca_capacity_curve(config, 8, components=[4, 32, 128],
                                       n_train=3000, n_test=800)
    assert curve["n_features"] == 2 * 8 * 8
    rows = {row["k"]: row for row in curve["rows"]}
    assert rows[128]["slope"] == pytest.approx(1.0, abs=1e-6)
    assert rows[128]["sse_per_site"] == pytest.approx(0.0, abs=1e-6)
    assert rows[128]["vortex_recall"] == pytest.approx(1.0)


def test_pca_capacity_curve_increases_with_components(config):
    curve = analyze.pca_capacity_curve(config, 8, components=[4, 16, 64, 128],
                                       n_train=3000, n_test=800)
    slopes = [row["slope"] for row in curve["rows"]]
    assert slopes == sorted(slopes), f"slope must be monotone in k, got {slopes}"
    variance = [row["explained_variance"] for row in curve["rows"]]
    assert variance == sorted(variance)


def test_capacity_curve_samples_across_all_temperatures(config):
    """Regression test for a mistake made while probing this by hand: the
    splits are ordered by temperature, so taking the FIRST n configurations
    samples only the coldest, which are nearly vortex-free, and every slope
    comes out ~0."""
    curve = analyze.pca_capacity_curve(config, 8, components=[4], n_train=2000,
                                       n_test=1500)
    # If the sample were the cold head of the split there would be almost no
    # vortices to preserve and the ratio would be meaningless/NaN.
    assert np.isfinite(curve["rows"][0]["ratio"])
    assert curve["rows"][0]["vortex_n_original"] > 100


def test_vortex_removal_cost_is_below_model_error(config):
    """The direct test of MSE indifference: if deleting the vortices costs
    less squared error than the trained models already incur, the objective
    cannot be rewarding vortex reconstruction."""
    result = analyze.vortex_removal_cost(config, 16, steps=(1, 10), n_test=1200)
    by_steps = {row["steps"]: row for row in result["by_steps"]}
    assert by_steps[10]["rho_remaining"] < 0.5 * result["rho_original"]
    # Trained models at L=16 sit near 0.345 SSE per site.
    assert by_steps[10]["sse_per_site"] < 0.345


def test_vortex_removal_cost_rises_with_temperature(config):
    """Physics check, and a correction to an earlier loose statement: a vortex
    is not 'a single flipped plaquette'.  A bound pair below T_BKT is a local
    distortion and cheap to remove; a free vortex above T_BKT distorts the
    phase field over a long range and is not.  The cost must therefore rise
    with temperature."""
    result = analyze.vortex_removal_cost(config, 16, steps=(10,), n_test=3000)
    bands = {row["band"]: row for row in result["by_band"]}
    assert bands["below T_BKT"]["sse_per_site"] < bands["above T_BKT"]["sse_per_site"]
    assert bands["below T_BKT"]["rho_original"] < bands["above T_BKT"]["rho_original"]
