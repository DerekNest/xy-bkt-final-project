"""Stage 0 tests: the config loads, the temperature grid is what we claim it is,
and the seed/provenance machinery behaves reproducibly."""

from __future__ import annotations

import numpy as np
import pytest

from src import config_io, hardware


@pytest.fixture(scope="module")
def config():
    return config_io.load_config()


def test_config_loads_and_has_required_sections(config):
    assert config["project"]["name"] == "xy_bkt"
    assert config["lattice"]["sizes"] == [8, 16, 24, 32]


def test_no_bare_beta_key_anywhere(config):
    """Ground rule: `temperature` for physics, `beta_kl` for the VAE weight.
    A bare `beta` key would be exactly the ambiguity we are trying to avoid."""

    def walk(node, path="config"):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key != "beta", f"bare 'beta' key at {path}"
                walk(value, f"{path}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(config)


def test_temperature_grid_shape_and_density(config):
    temps = config_io.build_temperatures(config)
    assert len(temps) == 32, f"expected 32 temperatures, got {len(temps)}"
    assert temps.min() == pytest.approx(0.50)
    assert temps.max() == pytest.approx(1.50)
    assert np.all(np.diff(temps) > 0), "grid must be strictly increasing"

    # The grid must be denser through the transition than outside it: the
    # Upsilon = 2T/pi crossing is only resolvable if dT there is small.
    dense = temps[(temps >= 0.80) & (temps <= 1.10)]
    assert len(dense) >= 16
    dense_spacing = np.diff(dense).max()
    low_spacing = np.diff(temps[temps <= 0.78]).max()
    assert dense_spacing < low_spacing

    # T_BKT must sit inside the dense block, not at an edge of it.
    t_bkt = config["project"]["t_bkt_reference"]
    assert dense.min() < t_bkt < dense.max()


def test_split_fractions_sum_to_one(config):
    fractions = config["dataset"]["split_fractions"]
    assert sum(fractions.values()) == pytest.approx(1.0)


def test_sweep_axes_are_fixed_except_beta_kl(config):
    """beta_kl must be the only varying model hyperparameter in the sweep."""
    assert isinstance(config["models"]["latent_dim"], int)
    assert config["models"]["pca"]["n_components"] == config["models"]["latent_dim"]
    assert len(config["seeds"]["model"]) == 3

    # The grid must span weak to strong regularisation and be strictly
    # increasing.  The count is NOT asserted: Stage 3 extended it from the
    # originally specified 6 values to 9 after finding that beta_kl = 10 does
    # not reach posterior collapse.  Pinning the length here would make that
    # kind of evidence-driven change fail a test for no good reason.
    values = config["models"]["vae"]["beta_kl_values"]
    assert len(values) >= 6
    assert values == sorted(values)
    assert len(set(values)) == len(values)
    assert values[0] <= 0.01, "grid must reach the weakly-regularised, AE-like end"
    assert values[-1] >= 30.0, "grid must reach posterior collapse (>= 30 at L=16)"


def test_derive_seed_is_deterministic_and_label_independent():
    """Seeds must depend only on their own label, so that adding a temperature
    to the grid cannot change the data generated for any other temperature."""
    a = config_io.derive_seed(123, "mc", 16, 0.9)
    b = config_io.derive_seed(123, "mc", 16, 0.9)
    c = config_io.derive_seed(123, "mc", 16, 0.92)
    d = config_io.derive_seed(124, "mc", 16, 0.9)
    assert a == b
    assert a != c and a != d
    assert 0 <= a < 2**63


def test_rng_streams_are_independent():
    x = config_io.rng_for(5, "a").normal(size=50)
    y = config_io.rng_for(5, "b").normal(size=50)
    assert not np.allclose(x, y)
    assert np.allclose(x, config_io.rng_for(5, "a").normal(size=50))


def test_config_hash_ignores_private_keys(config):
    first = config_io.config_hash(config)
    polluted = dict(config)
    polluted["_config_path"] = "/somewhere/else.yaml"
    assert config_io.config_hash(polluted) == first

    changed = {**config, "lattice": {**config["lattice"], "sizes": [8]}}
    assert config_io.config_hash(changed) != first


def test_save_and_load_npz_roundtrip_keeps_provenance(tmp_path, config):
    arrays = {"theta": np.linspace(0, 1, 10, dtype=np.float32)}
    path = config_io.save_npz(tmp_path / "x.npz", config, seed=42, arrays=arrays, note="unit-test")
    loaded, meta = config_io.load_npz(path)
    assert np.allclose(loaded["theta"], arrays["theta"])
    assert meta["seed"] == 42
    assert meta["note"] == "unit-test"
    assert meta["config_hash"] == config_io.config_hash(config)
    assert meta["config"]["lattice"]["sizes"] == [8, 16, 24, 32]


def test_iter_runs_covers_every_pair(config):
    pairs = list(config_io.iter_runs(config))
    assert len(pairs) == 4 * 32
    assert len(set(pairs)) == len(pairs)


def test_detect_device_respects_explicit_preference():
    assert hardware.detect_device("cpu") == "cpu"
    assert hardware.detect_device("auto") in {"cpu", "cuda", "mps"}
