"""Stage 6 Part B2 tests: the energy-controlled Delta R^2 detects information
z adds beyond the covariate, and reports none when z only echoes it."""

from __future__ import annotations

import numpy as np
import pytest

from src import energy_control as ec, probes


def _splits(rng, make):
    return {s: make(n) for s, n in (("train", 3000), ("val", 800), ("test", 800))}


def _build(rng, vortex_specific: bool):
    """e = a + noise; rho = a + (b if vortex_specific) + noise; z = [a, b]."""
    data = {}
    for split, n in (("train", 3000), ("val", 800), ("test", 800)):
        a, b = rng.normal(size=n), rng.normal(size=n)
        e = a + 0.5 * rng.normal(size=n)
        rho = a + (b if vortex_specific else 0.0) + 0.5 * rng.normal(size=n)
        data[split] = {"z": np.column_stack([a, b]), "e": e, "rho": rho}
    return ({s: d["z"] for s, d in data.items()}, {s: d["e"] for s, d in data.items()},
            {s: d["rho"] for s, d in data.items()})


def test_delta_is_large_when_z_carries_target_information_beyond_the_covariate():
    z, e, rho = _build(np.random.default_rng(0), vortex_specific=True)
    out = ec.delta_r2_predictions(z, e, rho, seed=0, probe_names=("linear", "quadratic"))
    for probe in ("linear", "quadratic"):
        alone = probes.r2_score(rho["test"], out[probe]["alone"])
        with_z = probes.r2_score(rho["test"], out[probe]["with_z"])
        assert with_z - alone > 0.3


def test_delta_counts_only_what_the_covariate_misses():
    """Here z holds 'a' exactly while e is a noisy copy of it, so z DOES add
    something (the noise-free a) -- but nothing about b, which does not exist.
    The ceiling is known: R^2(rho | a) = 1 / 1.25."""
    z, e, rho = _build(np.random.default_rng(1), vortex_specific=False)
    out = ec.delta_r2_predictions(z, e, rho, seed=0, probe_names=("linear",))
    with_z = probes.r2_score(rho["test"], out["linear"]["with_z"])
    assert with_z == pytest.approx(1 / 1.25, abs=0.04)


def test_delta_on_independent_noise_is_zero_or_negative_never_positive():
    """Uninformative z: the regression probes give Delta ~ 0, and kNN gives a
    clearly NEGATIVE Delta, because extra noise dimensions dilute its neighbour
    distances.  kNN is therefore biased against detecting added information --
    conservative for the pre-registered rule, which needs a CI above zero."""
    rng = np.random.default_rng(2)
    z = {s: rng.normal(size=(n, 4)) for s, n in (("train", 3000), ("val", 800), ("test", 800))}
    e = {s: rng.normal(size=len(z[s])) for s in z}
    rho = {s: e[s] + 0.5 * rng.normal(size=len(z[s])) for s in z}
    out = ec.delta_r2_predictions(z, e, rho, seed=0, probe_names=probes.PROBES)
    delta = {probe: probes.r2_score(rho["test"], out[probe]["with_z"])
             - probes.r2_score(rho["test"], out[probe]["alone"]) for probe in probes.PROBES}
    for probe in ("linear", "quadratic", "mlp"):
        assert abs(delta[probe]) < 0.01
    assert delta["knn"] < -0.01


def test_paired_bootstrap_of_identical_predictions_is_exactly_zero():
    rng = np.random.default_rng(3)
    temperature = np.repeat([0.5, 1.0], 60)
    y = rng.normal(size=120)
    prediction = (y + rng.normal(size=120))[None, :]
    draws = probes.block_bootstrap_indices(temperature, 30, 50, np.random.default_rng(4))
    np.testing.assert_allclose(ec.bootstrap_delta(y, prediction, prediction, draws), 0.0)


def test_eligibility_follows_the_preregistration():
    assert ec.eligible({"probe": "mlp", "latent_dim": 64})
    assert ec.eligible({"probe": "quadratic", "latent_dim": 64})
    assert ec.eligible({"probe": "knn", "latent_dim": 16})
    assert not ec.eligible({"probe": "knn", "latent_dim": 32})
    assert not ec.eligible({"probe": "linear", "latent_dim": 4})


def test_verdict_requires_a_ci_entirely_above_zero():
    summary = {"cells": [
        {"size": 16, "model": "m", "target": "rho_v_resid", "probe": "mlp", "latent_dim": 4,
         "delta_mean": 0.004, "ci_low": -0.001, "ci_high": 0.009},
        {"size": 16, "model": "m", "target": "rho_v_resid", "probe": "quadratic",
         "latent_dim": 4, "delta_mean": 0.002, "ci_low": 0.0005, "ci_high": 0.004}]}
    verdict = ec.verdicts(summary)[0]
    assert verdict["vortex_specific"]                    # quadratic's CI clears zero
    summary["cells"][1]["ci_low"] = -0.0001
    assert not ec.verdicts(summary)[0]["vortex_specific"]
