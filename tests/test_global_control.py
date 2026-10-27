"""Stage 6 Part B3 tests: the low-k power spectrum features."""

from __future__ import annotations

import numpy as np
import pytest

from src import energy_control as ec, global_control as gc, probes

L = 12


def test_uniform_field_has_no_power_at_nonzero_k():
    theta = np.full((3, L, L), 0.7)
    np.testing.assert_allclose(gc.low_k_power(theta), 0.0, atol=1e-24)


@pytest.mark.parametrize("q, column", [((1, 0), 1), ((0, 1), 0), ((1, 1), 2), ((2, 0), 5)])
def test_plane_wave_puts_its_power_in_its_own_shell(q, column):
    """theta = 2 pi q.r / L: psi = exp(i k.r) is a single Fourier mode, so the
    pair {+q, -q} holds (1 + 0) / 2 = 0.5 and every other listed mode holds 0."""
    rows, cols = np.mgrid[0:L, 0:L]
    theta = 2 * np.pi * (q[0] * rows + q[1] * cols) / L
    power = gc.low_k_power(theta[None])[0]
    assert power[column] == pytest.approx(0.5)
    np.testing.assert_allclose(np.delete(power, column), 0.0, atol=1e-24)


def test_power_is_invariant_under_global_rotation_and_translation():
    theta = np.random.default_rng(0).uniform(-np.pi, np.pi, size=(4, L, L))
    reference = gc.low_k_power(theta)
    np.testing.assert_allclose(gc.low_k_power(theta + 1.234), reference, rtol=1e-12)
    shifted = np.roll(np.roll(theta, 3, axis=1), -5, axis=2)
    np.testing.assert_allclose(gc.low_k_power(shifted), reference, rtol=1e-12)


def test_power_is_invariant_under_reflection_of_the_spins():
    """theta -> -theta swaps psi(k) and conj(psi(-k)); the symmetrised power
    must not care, since rho_v and e are reflection-invariant too."""
    theta = np.random.default_rng(1).uniform(-np.pi, np.pi, size=(4, L, L))
    np.testing.assert_allclose(gc.low_k_power(-theta), gc.low_k_power(theta), rtol=1e-12)


def test_multicolumn_covariate_is_accepted_and_z_adds_nothing_when_redundant():
    """If z is just a copy of the covariate set, Delta R^2 must vanish for the
    regression probes -- the multi-column path of delta_r2_predictions."""
    rng = np.random.default_rng(2)
    covariate, target, z = {}, {}, {}
    for split, n in (("train", 3000), ("val", 800), ("test", 800)):
        c = rng.normal(size=(n, 3))
        covariate[split] = c
        target[split] = c @ np.array([1.0, -0.5, 0.3]) + 0.5 * rng.normal(size=n)
        z[split] = c.copy()
    out = ec.delta_r2_predictions(z, covariate, target, seed=0,
                                  probe_names=("linear", "quadratic"))
    for probe in ("linear", "quadratic"):
        delta = (probes.r2_score(target["test"], out[probe]["with_z"])
                 - probes.r2_score(target["test"], out[probe]["alone"]))
        assert abs(delta) < 0.005
