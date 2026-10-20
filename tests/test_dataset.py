"""Stage 2 tests: the two-channel encoding, the split assignment, and the
consolidated per-L arrays."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import config_io, dataset, observables as ob, simulate, xy_model as xy


@pytest.fixture(scope="module")
def config():
    return config_io.load_config()


@pytest.fixture(scope="module")
def small_config(config):
    """A miniature version of the real config: 2 temperatures, 40 configs each."""
    tiny = dict(config)
    tiny["lattice"] = {**config["lattice"], "sizes": [8]}
    tiny["temperatures"] = {"segments": [{"start": 0.8, "stop": 1.0, "num": 2}],
                            "round_to": 6}
    tiny["monte_carlo"] = {
        **config["monte_carlo"],
        "therm_updates": 100,
        "n_configs_target": 40,
        "autocorr": {**config["monte_carlo"]["autocorr"], "pilot_updates": 300},
    }
    return tiny


@pytest.fixture(scope="module")
def built(small_config, tmp_path_factory):
    """Generate two tiny chains and consolidate them."""
    data_dir = tmp_path_factory.mktemp("data")
    for temperature in config_io.build_temperatures(small_config):
        simulate.run_chain(8, float(temperature), small_config, data_dir)
    dataset.build_all(small_config, data_dir)
    return small_config, data_dir


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def test_encode_shapes_and_dtype():
    rng = np.random.default_rng(0)
    single = rng.uniform(-math.pi, math.pi, size=(8, 8))
    stack = rng.uniform(-math.pi, math.pi, size=(5, 8, 8))

    assert dataset.encode(single).shape == (2, 8, 8)
    assert dataset.encode(stack).shape == (5, 2, 8, 8)
    assert dataset.encode(stack).dtype == np.float32


def test_encoded_channels_are_unit_vectors():
    """cos^2 + sin^2 = 1 at every site -- the encoding is a point on the circle,
    which is what makes it a faithful representation of an angle."""
    rng = np.random.default_rng(1)
    encoded = dataset.encode(rng.uniform(-math.pi, math.pi, size=(10, 8, 8)))
    norms = np.sqrt(encoded[:, 0] ** 2 + encoded[:, 1] ** 2)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert encoded.min() >= -1.0 - 1e-6 and encoded.max() <= 1.0 + 1e-6


def test_encode_decode_round_trip():
    rng = np.random.default_rng(2)
    theta = rng.uniform(-math.pi, math.pi, size=(7, 8, 8))
    assert np.allclose(dataset.decode(dataset.encode(theta)), theta, atol=1e-6)


def test_encoding_is_continuous_across_the_branch_cut():
    """The whole reason for the (cos, sin) encoding: two angles either side of
    +-pi are physically almost identical, and the encoding must reflect that.
    In raw angles they differ by ~2pi, which would dominate any MSE loss."""
    just_below = np.full((1, 4, 4), math.pi - 1e-3)
    just_above = np.full((1, 4, 4), -math.pi + 1e-3)

    encoded_gap = np.abs(dataset.encode(just_below) - dataset.encode(just_above)).max()
    raw_gap = np.abs(just_below - just_above).max()

    assert encoded_gap < 1e-2
    assert raw_gap > 6.0


def test_decode_is_robust_to_non_unit_vectors():
    """The decoder's output is normalised to unit length, but atan2 only cares
    about direction, so decode must be insensitive to the magnitude."""
    rng = np.random.default_rng(3)
    theta = rng.uniform(-math.pi, math.pi, size=(4, 6, 6))
    encoded = dataset.encode(theta)
    scaled = encoded * rng.uniform(0.3, 3.0, size=(4, 1, 1, 1))
    assert np.allclose(dataset.decode(scaled), theta, atol=1e-5)


def test_encoding_preserves_the_physics():
    """Observables computed from the decoded angles must match the originals --
    the encoding must not quietly change the configuration."""
    sampler = xy.WolffSampler(12, 0.9, seed=4)
    sampler.run(300)
    configs = []
    for _ in range(10):
        sampler.run(5)
        configs.append(sampler.theta.copy())
    theta = np.stack(configs)

    recovered = dataset.decode(dataset.encode(theta))
    assert np.allclose(ob.energy_per_spin(recovered), ob.energy_per_spin(theta), atol=1e-5)
    assert np.array_equal(ob.vortex_field(recovered), ob.vortex_field(theta))


# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------

def test_blocked_split_sizes_and_contiguity():
    rng = np.random.default_rng(5)
    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    assignment = dataset.assign_splits(2000, fractions, "blocked", 0, rng)

    assert (assignment == 0).sum() == 1400
    assert (assignment == 1).sum() == 300
    assert (assignment == 2).sum() == 300
    # Blocked means each split is one contiguous run in Markov time.
    for code in (0, 1, 2):
        positions = np.flatnonzero(assignment == code)
        assert np.array_equal(positions, np.arange(positions[0], positions[-1] + 1))


def test_blocked_split_gap_discards_boundary_configs():
    rng = np.random.default_rng(6)
    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    assignment = dataset.assign_splits(1000, fractions, "blocked", 5, rng)
    assert (assignment < 0).sum() == 20   # 2 boundaries x 2 sides x 5
    assert (assignment >= 0).sum() == 980


def test_random_split_preserves_counts_but_not_order():
    rng = np.random.default_rng(7)
    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    assignment = dataset.assign_splits(1000, fractions, "random", 0, rng)
    assert (assignment == 0).sum() == 700
    assert (assignment == 1).sum() == 150
    assert (assignment == 2).sum() == 150
    positions = np.flatnonzero(assignment == 2)
    assert not np.array_equal(positions, np.arange(positions[0], positions[-1] + 1))


def test_unknown_split_mode_is_rejected():
    with pytest.raises(ValueError, match="split_mode"):
        dataset.assign_splits(100, {"train": 0.7, "val": 0.15, "test": 0.15},
                              "sideways", 0, np.random.default_rng(8))


def test_split_is_reproducible_from_the_seed(config):
    """The split must be byte-identical for every model, which means it must be
    a pure function of (split seed, L, T)."""
    first = dataset.assign_splits(
        500, config["dataset"]["split_fractions"], "random", 0,
        config_io.rng_for(config["seeds"]["split"], "split", 16, 0.9))
    second = dataset.assign_splits(
        500, config["dataset"]["split_fractions"], "random", 0,
        config_io.rng_for(config["seeds"]["split"], "split", 16, 0.9))
    other = dataset.assign_splits(
        500, config["dataset"]["split_fractions"], "random", 0,
        config_io.rng_for(config["seeds"]["split"], "split", 16, 0.92))

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_blocked_split_has_fewer_straddling_pairs_than_random():
    """The reason blocked is the default: it minimises the number of adjacent
    configuration pairs that land on opposite sides of a split."""
    fractions = {"train": 0.70, "val": 0.15, "test": 0.15}
    blocked = dataset.assign_splits(2000, fractions, "blocked", 0,
                                    np.random.default_rng(9))
    random_split = dataset.assign_splits(2000, fractions, "random", 0,
                                         np.random.default_rng(9))
    blocked_straddles = int((blocked[:-1] != blocked[1:]).sum())
    random_straddles = int((random_split[:-1] != random_split[1:]).sum())
    assert blocked_straddles == 2
    assert random_straddles > 500


# ---------------------------------------------------------------------------
# Consolidated arrays
# ---------------------------------------------------------------------------

def test_build_produces_expected_shapes(built):
    config, data_dir = built
    theta = np.load(dataset.theta_path(config, 8, data_dir), mmap_mode="r")
    assert theta.shape == (80, 8, 8)      # 2 temperatures x 40 configs
    assert theta.dtype == np.float32

    arrays, meta = config_io.load_npz(dataset.meta_path(config, 8, data_dir))
    assert arrays["labels"].shape == (80, 4)
    assert list(arrays["label_columns"]) == list(dataset.LABEL_COLUMNS)
    assert meta["dataset"]["n_chains"] == 2
    assert meta["config_hash"] == config_io.config_hash(config)


def test_splits_partition_the_dataset_without_overlap(built):
    config, data_dir = built
    full = dataset.XYDataset(config, 8, None, data_dir)
    pieces = {name: dataset.XYDataset(config, 8, name, data_dir)
              for name in dataset.SPLIT_NAMES}

    index_sets = {name: set(piece.indices.tolist()) for name, piece in pieces.items()}
    assert sum(len(s) for s in index_sets.values()) == len(full)
    assert set.union(*index_sets.values()) == set(full.indices.tolist())
    # Pairwise disjoint: no configuration may appear in two splits.
    for left in dataset.SPLIT_NAMES:
        for right in dataset.SPLIT_NAMES:
            if left < right:
                assert not index_sets[left] & index_sets[right]


def test_every_temperature_appears_in_every_split(built):
    """Stratification: a split missing a temperature would make the latent-vs-T
    analysis impossible to evaluate there."""
    config, data_dir = built
    for name in dataset.SPLIT_NAMES:
        piece = dataset.XYDataset(config, 8, name, data_dir)
        assert len(np.unique(piece.label("temperature"))) == 2


def test_dataset_item_shape_and_label_consistency(built):
    config, data_dir = built
    piece = dataset.XYDataset(config, 8, "train", data_dir)
    inputs, labels = piece[0]

    assert inputs.shape == (2, 8, 8)
    assert inputs.dtype == np.float32
    assert labels.shape == (4,)

    # The stored labels must describe the stored configuration.
    theta = dataset.decode(inputs)
    assert ob.energy_per_spin(theta)[0] == pytest.approx(labels[1], abs=1e-4)
    assert ob.magnetization(theta)[0] == pytest.approx(labels[2], abs=1e-4)
    assert ob.vortex_density(theta)[0] == pytest.approx(labels[3], abs=1e-6)


def test_labels_match_the_raw_chain_files(built):
    """The consolidated labels must be the Stage 1 values, not recomputed ones
    that could silently drift from the stored configurations."""
    config, data_dir = built
    temperatures = config_io.build_temperatures(config)
    raw, _ = config_io.load_npz(simulate.chain_path(data_dir, 8, float(temperatures[0])))
    arrays, _ = config_io.load_npz(dataset.meta_path(config, 8, data_dir))

    count = raw["theta"].shape[0]
    assert np.allclose(arrays["labels"][:count, 1], raw["energy_per_spin"], atol=1e-5)
    assert np.allclose(arrays["labels"][:count, 3], raw["vortex_density"], atol=1e-6)


def test_inputs_and_angles_agree(built):
    config, data_dir = built
    piece = dataset.XYDataset(config, 8, "val", data_dir)
    assert piece.inputs().shape == (len(piece), 2, 8, 8)
    assert np.allclose(dataset.decode(piece.inputs()), piece.angles(), atol=1e-6)


def test_build_is_idempotent(built):
    config, data_dir = built
    again = dataset.build_size(8, config, data_dir)
    assert again["skipped"] is True


def test_torch_dataset_returns_tensors(built):
    config, data_dir = built
    torch = pytest.importorskip("torch")
    piece = dataset.XYDataset(config, 8, "train", data_dir).torch_dataset()
    inputs, labels = piece[0]
    assert isinstance(inputs, torch.Tensor)
    assert tuple(inputs.shape) == (2, 8, 8)
    assert inputs.dtype == torch.float32
    assert tuple(labels.shape) == (4,)


def test_cross_split_correlation_detects_a_planted_correlation():
    """Calibration of the leakage diagnostic itself: a perfectly correlated
    series straddling a split must register ~1, and white noise ~0."""
    # A blocked split has a single straddling pair, so the estimator has too
    # few samples to be defined -- which is itself the point of blocking.
    blocked = np.array([0] * 50 + [2] * 50, dtype=np.int8)
    assert math.isnan(dataset.cross_split_correlation(np.arange(100.0), blocked))

    # Alternating assignment makes EVERY adjacent pair straddle the split.
    alternating = np.tile([0, 2], 50).astype(np.int8)
    rng = np.random.default_rng(10)

    # Independent draws: the diagnostic must report ~0.
    assert abs(dataset.cross_split_correlation(rng.normal(size=100), alternating)) < 0.3

    # A monotone ramp: left and right members of every pair are both linear in
    # the index, so the correlation is exactly 1 and the diagnostic must say so.
    assert dataset.cross_split_correlation(np.arange(100.0), alternating) > 0.99

    # A strongly autocorrelated series (AR(1), phi = 0.98) should land high but
    # below 1 -- the realistic shape of genuine leakage.
    series = np.empty(400)
    series[0] = rng.normal()
    for index in range(1, 400):
        series[index] = 0.98 * series[index - 1] + rng.normal() * 0.2
    assert 0.8 < dataset.cross_split_correlation(
        series, np.tile([0, 2], 200).astype(np.int8)) < 1.0
