"""Stage 6 Part D tests: per-plaquette match masks, F1, the shuffled chance
baseline, and the example-picking rule."""

from __future__ import annotations

import numpy as np
import pytest

from src import observables as ob, vortex_match as vm


def _hot(size, n, seed):
    """Disordered configurations: plenty of vortices of both signs."""
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, size=(n, size, size))


def test_masks_reproduce_match_vortices_counts():
    original, reconstructed = _hot(12, 20, 0), _hot(12, 20, 1)
    original_matched, reconstructed_matched = ob.vortex_match_masks(original, reconstructed)
    summary = ob.match_vortices(original, reconstructed)
    assert original_matched.sum() / summary["n_original"] == pytest.approx(summary["recall"])
    assert reconstructed_matched.sum() / summary["n_reconstructed"] == pytest.approx(
        summary["precision"])


def test_masks_only_mark_actual_defects():
    original, reconstructed = _hot(10, 5, 2), _hot(10, 5, 3)
    original_matched, reconstructed_matched = ob.vortex_match_masks(original, reconstructed)
    assert not (original_matched & (ob.vortex_field(original) == 0)).any()
    assert not (reconstructed_matched & (ob.vortex_field(reconstructed) == 0)).any()


def test_identical_fields_match_perfectly():
    theta = _hot(10, 5, 4)
    stats = vm.match_statistics(theta, theta)
    assert stats["precision"] == stats["recall"] == stats["f1"] == pytest.approx(1.0)


def test_f1_edge_cases():
    assert vm.f1_score(1.0, 1.0) == pytest.approx(1.0)
    assert vm.f1_score(0.5, 0.25) == pytest.approx(2 * 0.5 * 0.25 / 0.75)
    assert vm.f1_score(0.0, 0.0) == 0.0
    assert np.isnan(vm.f1_score(float("nan"), 0.5))


def test_shuffled_partners_stay_in_temperature_and_never_self_pair():
    temperature = np.repeat([0.5, 1.0, 1.5], 7)
    partner = vm.shuffled_partners(temperature, np.random.default_rng(5))
    assert np.all(partner != np.arange(len(temperature)))
    np.testing.assert_array_equal(temperature[partner], temperature)
    assert sorted(partner) == list(range(len(temperature)))     # a permutation


def test_shuffled_baseline_is_far_below_a_perfect_match_but_not_zero_when_hot():
    """The reason for the baseline: at high defect density, a random same-T
    original still 'matches' a good fraction of defects within one plaquette."""
    theta = _hot(16, 40, 6)
    partner = vm.shuffled_partners(np.zeros(40), np.random.default_rng(7))
    chance = vm.match_statistics(theta[partner], theta)
    assert 0.2 < chance["precision"] < 0.95
    assert vm.match_statistics(theta, theta)["precision"] == pytest.approx(1.0)


def test_example_is_the_median_count_configuration_of_the_nearest_bin():
    rng = np.random.default_rng(8)
    temperature = np.repeat([0.9, 1.1], 5)
    theta = rng.uniform(-np.pi, np.pi, size=(10, 8, 8))
    pick = vm.pick_example(theta, temperature, target=1.08)
    assert temperature[pick] == 1.1
    counts = np.abs(ob.vortex_field(theta[5:])).sum(axis=(1, 2))
    assert counts[pick - 5] == np.sort(counts)[2]


def test_one_to_one_bound_equals_recall_on_identical_fields():
    theta = _hot(12, 10, 9)
    assert vm.match_statistics(theta, theta)["recall_one_to_one_bound"] == pytest.approx(1.0)


def test_one_to_one_bound_is_never_above_reachability_recall():
    for seed in range(5):
        original, reconstructed = _hot(16, 10, 2 * seed), _hot(16, 10, 2 * seed + 1)
        stats = vm.match_statistics(original, reconstructed)
        assert stats["recall_one_to_one_bound"] <= stats["recall"] + 1e-12


def test_one_to_one_bound_counts_a_shared_partner_once():
    """A reconstruction that keeps only every other defect of a dense field
    still 'recovers' many dropped ones by adjacency; the bound counts each
    kept defect once.  Built by smoothing: fewer reconstructed than original."""
    original = _hot(16, 20, 13)
    reconstructed = ob.relax_to_zero_temperature(original, steps=1)
    stats = vm.match_statistics(original, reconstructed)
    assert stats["n_reconstructed"] < stats["n_original"]
    assert stats["recall_one_to_one_bound"] == pytest.approx(
        min(stats["recall"], stats["precision"] * stats["n_reconstructed"] / stats["n_original"]))
    assert stats["recall_one_to_one_bound"] < stats["recall"]
