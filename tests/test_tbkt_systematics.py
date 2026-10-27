"""Stage 6 Part E tests: Upsilon from block means, both interpolations, and
both fit forms on synthetic crossings with known T_BKT."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import observables as ob, tbkt_systematics as ts

SIZES = np.array([8.0, 16.0, 24.0, 32.0])


def test_upsilon_from_block_means_matches_helicity_modulus():
    """Upsilon is linear in the four block means, so averaging equal-sized
    blocks must reproduce the full-sample estimator exactly."""
    theta = np.random.default_rng(0).normal(scale=0.6, size=(200, 8, 8))
    means = ts.block_means(theta, n_blocks=20)
    from_blocks = ts.upsilon_from_means(means.mean(axis=0), 0.9, 64)
    assert from_blocks == pytest.approx(ob.helicity_modulus(theta, 0.9), rel=1e-12)


def test_block_means_shape_and_contiguity():
    theta = np.random.default_rng(1).normal(size=(100, 4, 4))
    means = ts.block_means(theta, n_blocks=10)
    assert means.shape == (10, 4)
    first_block = ts.block_means(theta[:10], n_blocks=1)[0]
    np.testing.assert_allclose(means[0], first_block)


def test_linear_interpolation_is_exact_for_a_linear_gap():
    temperatures = np.linspace(0.8, 1.1, 16)
    t_true = 0.9137
    upsilon = 2 * temperatures / math.pi - 3.0 * (temperatures - t_true)
    assert ts.crossing(temperatures, upsilon, "linear") == pytest.approx(t_true, abs=1e-12)
    assert ts.crossing(temperatures, upsilon, "quadratic") == pytest.approx(t_true, abs=1e-12)


def test_quadratic_interpolation_removes_the_chord_bias_on_a_curved_gap():
    temperatures = np.linspace(0.8, 1.1, 16)
    t_true = 0.9137
    gap = -3.0 * (temperatures - t_true) - 40.0 * (temperatures - t_true) ** 2
    upsilon = 2 * temperatures / math.pi + gap
    linear = ts.crossing(temperatures, upsilon, "linear")
    quadratic = ts.crossing(temperatures, upsilon, "quadratic")
    assert abs(linear - t_true) > 1e-4                       # the chord is biased
    assert quadratic == pytest.approx(t_true, abs=1e-10)     # the parabola is exact


def test_crossing_takes_the_last_sign_change():
    temperatures = np.linspace(0.5, 1.5, 51)
    gap = np.where(temperatures < 0.6, -0.01, 0.0) + np.where(
        temperatures < 1.0, 0.05, -0.05)
    upsilon = 2 * temperatures / math.pi + gap
    assert 0.98 <= ts.crossing(temperatures, upsilon, "linear") <= 1.0


@pytest.mark.parametrize("form", ["A", "B"])
def test_fits_recover_form_a_data_exactly(form):
    t_star = 0.893 + 0.27 / np.log(SIZES) ** 2
    fit = ts.FITS[form](SIZES, t_star, np.full(4, 0.002))
    assert fit["t_bkt"] == pytest.approx(0.893, abs=1e-5)
    assert fit["chi2"] == pytest.approx(0.0, abs=1e-6)
    if form == "B":
        assert fit["c"] == pytest.approx(0.0, abs=1e-3)


def test_form_b_recovers_a_shifted_logarithm_that_form_a_misses():
    t_star = 0.8929 + 0.6 / (np.log(SIZES) + 1.5) ** 2
    errors = np.full(4, 0.001)
    fit_b = ts.fit_form_b(SIZES, t_star, errors)
    fit_a = ts.fit_form_a(SIZES, t_star, errors)
    assert fit_b["t_bkt"] == pytest.approx(0.8929, abs=1e-5)
    assert fit_b["c"] == pytest.approx(1.5, abs=1e-3)
    assert abs(fit_a["t_bkt"] - 0.8929) > 0.001
    assert fit_b["dof"] == 1 and fit_a["dof"] == 2


def test_form_b_flags_a_minimum_on_the_c_bound():
    """Crossings that curve the 'wrong' way push c to its lower limit; the fit
    must say so rather than report the bound as if it were a measurement."""
    t_star = np.array([0.95, 0.94, 0.9395, 0.9393])
    fit = ts.fit_form_b(SIZES, t_star, np.full(4, 0.001))
    assert fit["at_bound"]


def test_variants_cover_every_combination_once():
    names = [v["name"] for v in ts.variants()]
    assert len(names) == 8 and len(set(names)) == 8


def test_combine_uses_stage1_choice_as_centre_and_half_range_for_sys():
    rows = [{"name": "A-linear", "t_bkt": 0.900, "stat_sd": 0.002, "dof": 2},
            {"name": "A-quadratic", "t_bkt": 0.898, "stat_sd": 0.002, "dof": 2},
            {"name": "B-linear", "t_bkt": 0.890, "stat_sd": 0.010, "dof": 1},
            {"name": "B-noL8-linear", "t_bkt": 0.850, "stat_sd": 0.050, "dof": 0}]
    summary = ts.combine(rows, 0.8929)
    assert summary["t_bkt"] == 0.900 and summary["stat"] == 0.002
    assert summary["sys"] == pytest.approx(0.005)                # (0.900 - 0.890) / 2
    assert summary["sys_including_zero_dof"] == pytest.approx(0.025)
    assert summary["pull"] == pytest.approx(0.0071 / math.hypot(0.002, 0.005))
