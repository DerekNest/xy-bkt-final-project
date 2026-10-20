"""Stage 1 tests for the analysis layer: the crossing finder, the 1/ln^2 L
extrapolation, and the simulate/validate round trip.

These are tested against constructed inputs with known answers.  Testing them
against the Monte Carlo data would only be comparing the pipeline to itself.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src import config_io, simulate, validate_mc


@pytest.fixture(scope="module")
def config():
    return config_io.load_config()


# ---------------------------------------------------------------------------
# Crossing finder
# ---------------------------------------------------------------------------

def test_crossing_temperature_recovers_a_known_crossing():
    """Build Upsilon(T) that crosses 2T/pi at exactly T = 0.9 by construction,
    and check the interpolation finds it."""
    temperatures = np.linspace(0.5, 1.5, 51)
    target = 0.9
    # A straight line through (target, 2*target/pi) with a steeper negative
    # slope than the 2T/pi line, so there is exactly one crossing.
    upsilon = 2.0 * target / math.pi - 1.5 * (temperatures - target)
    assert validate_mc.crossing_temperature(temperatures, upsilon) == pytest.approx(
        target, abs=1e-6)


def test_crossing_temperature_is_exact_on_a_grid_point():
    temperatures = np.array([0.8, 0.9, 1.0])
    upsilon = np.array([0.80, 2.0 * 0.9 / math.pi, 0.10])
    assert validate_mc.crossing_temperature(temperatures, upsilon) == pytest.approx(0.9)


def test_crossing_temperature_returns_nan_without_a_crossing():
    temperatures = np.linspace(0.5, 1.5, 11)
    # Upsilon always above the line: no crossing exists.
    assert math.isnan(validate_mc.crossing_temperature(temperatures,
                                                       2.0 * temperatures / math.pi + 0.5))
    # Upsilon always below the line.
    assert math.isnan(validate_mc.crossing_temperature(temperatures,
                                                       np.zeros_like(temperatures) - 0.1))


def test_crossing_takes_the_last_sign_change():
    """In the high-T tail both Upsilon and the line are small and noisy, so g
    can wobble across zero.  The physical crossing is the last one, at the end
    of the quasi-ordered phase."""
    temperatures = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    line = 2.0 * temperatures / math.pi
    # Dips below at 1.0, comes back above at 1.1, then falls for good.
    upsilon = line + np.array([0.2, 0.1, -0.05, 0.05, -0.2])
    crossing = validate_mc.crossing_temperature(temperatures, upsilon)
    assert 1.1 < crossing < 1.2


def test_crossing_error_grows_with_the_input_uncertainty():
    temperatures = np.linspace(0.7, 1.1, 21)
    upsilon = 2.0 * 0.9 / math.pi - 1.5 * (temperatures - 0.9)
    _, small = validate_mc.crossing_with_error(
        temperatures, upsilon, np.full_like(upsilon, 0.002), n_resamples=400)
    _, large = validate_mc.crossing_with_error(
        temperatures, upsilon, np.full_like(upsilon, 0.02), n_resamples=400)
    assert small < large
    assert small > 0


# ---------------------------------------------------------------------------
# Finite-size extrapolation
# ---------------------------------------------------------------------------

def test_extrapolation_recovers_a_planted_intercept():
    """If T*(L) is built to be exactly 0.8929 + 0.25/ln^2 L, the fit must
    return 0.8929 as the intercept."""
    sizes = np.array([8, 16, 24, 32, 64, 128])
    true_t_bkt, true_slope = 0.8929, 0.25
    crossings = true_t_bkt + true_slope / np.log(sizes.astype(float)) ** 2
    errors = np.full_like(crossings, 0.001)

    fit = validate_mc.extrapolate_t_bkt(sizes, crossings, errors)
    assert fit["t_bkt"] == pytest.approx(true_t_bkt, abs=1e-9)
    assert fit["slope"] == pytest.approx(true_slope, abs=1e-9)
    assert fit["chi_squared"] == pytest.approx(0.0, abs=1e-12)


def test_extrapolation_weights_precise_points_more_heavily():
    sizes = np.array([8, 16, 24, 32])
    crossings = 0.89 + 0.25 / np.log(sizes.astype(float)) ** 2
    crossings[0] += 0.05  # corrupt the smallest, least trustworthy lattice

    loose = validate_mc.extrapolate_t_bkt(sizes, crossings,
                                          np.array([0.1, 0.001, 0.001, 0.001]))
    equal = validate_mc.extrapolate_t_bkt(sizes, crossings,
                                          np.full(4, 0.001))
    # Down-weighting the corrupted point must pull the intercept back toward
    # the true value.
    assert abs(loose["t_bkt"] - 0.89) < abs(equal["t_bkt"] - 0.89)


def test_extrapolation_handles_too_few_valid_points():
    fit = validate_mc.extrapolate_t_bkt(np.array([8, 16]), np.array([np.nan, 0.9]),
                                        np.array([0.01, 0.01]))
    assert math.isnan(fit["t_bkt"])


def test_extrapolation_intercept_error_shrinks_with_better_data():
    sizes = np.array([8, 16, 24, 32])
    crossings = 0.89 + 0.25 / np.log(sizes.astype(float)) ** 2
    precise = validate_mc.extrapolate_t_bkt(sizes, crossings, np.full(4, 0.0005))
    vague = validate_mc.extrapolate_t_bkt(sizes, crossings, np.full(4, 0.005))
    assert precise["t_bkt_error"] < vague["t_bkt_error"]


# ---------------------------------------------------------------------------
# simulate -> validate round trip
# ---------------------------------------------------------------------------

def test_run_chain_round_trip(tmp_path, config):
    """Generate a small chain end to end and summarise it, checking the stored
    observables are self-consistent and the provenance survives."""
    small = {**config}
    small["monte_carlo"] = {
        **config["monte_carlo"],
        "therm_updates": 200,
        "n_configs_target": 60,
        "autocorr": {**config["monte_carlo"]["autocorr"], "pilot_updates": 600},
    }

    result = simulate.run_chain(8, 0.9, small, tmp_path)
    assert not result["skipped"]
    assert result["spacing"] >= 1

    path = simulate.chain_path(tmp_path, 8, 0.9)
    assert path.exists()
    arrays, meta = config_io.load_npz(path)

    assert arrays["theta"].shape == (60, 8, 8)
    assert arrays["theta"].dtype == np.float32
    assert np.all(np.abs(arrays["theta"]) <= math.pi + 1e-5)
    assert int(arrays["size"]) == 8
    assert float(arrays["temperature"]) == pytest.approx(0.9)

    # Provenance: the file must carry the seed, the config and the device.
    assert meta["seed"] == config_io.derive_seed(
        small["seeds"]["mc_master"], "mc", 8, 0.9)
    assert meta["config"]["lattice"]["sizes"] == [8, 16, 24, 32]
    assert "device" in meta and "git_commit" in meta
    assert meta["chain"]["tau_max_of_two"] > 0

    summary = validate_mc.summarise_chain(path, small, n_blocks=5)
    assert summary["size"] == 8
    assert summary["n_configs"] == 60
    # Stored per-config observables must match what the summariser recomputes.
    assert summary["energy"] == pytest.approx(arrays["energy_per_spin"].mean())
    assert summary["vortex_density"] == pytest.approx(arrays["vortex_density"].mean())
    assert -2.0 <= summary["energy"] <= 2.0
    assert 0.0 <= summary["magnetization"] <= 1.0


def test_run_chain_is_reproducible(tmp_path, config):
    small = {**config}
    small["monte_carlo"] = {
        **config["monte_carlo"],
        "therm_updates": 100,
        "n_configs_target": 30,
        "autocorr": {**config["monte_carlo"]["autocorr"], "pilot_updates": 300},
    }
    first_dir, second_dir = tmp_path / "a", tmp_path / "b"
    simulate.run_chain(8, 0.9, small, first_dir)
    simulate.run_chain(8, 0.9, small, second_dir)

    left, _ = config_io.load_npz(simulate.chain_path(first_dir, 8, 0.9))
    right, _ = config_io.load_npz(simulate.chain_path(second_dir, 8, 0.9))
    assert np.array_equal(left["theta"], right["theta"])


def test_run_chain_skips_existing_output(tmp_path, config):
    small = {**config}
    small["monte_carlo"] = {
        **config["monte_carlo"],
        "therm_updates": 50,
        "n_configs_target": 20,
        "autocorr": {**config["monte_carlo"]["autocorr"], "pilot_updates": 200},
    }
    simulate.run_chain(8, 0.9, small, tmp_path)
    again = simulate.run_chain(8, 0.9, small, tmp_path)
    assert again["skipped"] is True


def test_chain_path_is_stable_and_unique():
    base = Path("/tmp/data")
    assert simulate.chain_path(base, 8, 0.9).name == "L08_T0.9000.npz"
    assert simulate.chain_path(base, 32, 1.15).name == "L32_T1.1500.npz"
    # Nearby temperatures must not collide at 4 decimal places.
    assert simulate.chain_path(base, 16, 0.90) != simulate.chain_path(base, 16, 0.92)
