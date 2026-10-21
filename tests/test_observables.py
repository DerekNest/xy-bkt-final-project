"""Stage 1 tests for the observables: wrapping, vortices, energy, |m|,
helicity modulus, autocorrelation and jackknife."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import observables as ob
from src import xy_model as xy


def vortex_field_from_angle_function(size: int, centre_row: float, centre_col: float,
                                     charge: int = 1) -> np.ndarray:
    """theta = charge * atan2(y - y0, x - x0): the textbook +-1 vortex."""
    rows, cols = np.mgrid[0:size, 0:size]
    return charge * np.arctan2(rows - centre_row, cols - centre_col)


def vortex_antivortex_pair(size: int) -> np.ndarray:
    """A vortex and an antivortex, which is the smallest configuration carrying
    a vortex that is actually LEGAL on a torus (see the test below)."""
    rows, cols = np.mgrid[0:size, 0:size]
    centre = size / 2 - 0.5
    return (np.arctan2(rows - centre, cols - (size / 4 - 0.5))
            - np.arctan2(rows - centre, cols - (3 * size / 4 - 0.5)))


# ---------------------------------------------------------------------------
# Angle-difference wrapping
# ---------------------------------------------------------------------------

def test_wrap_delta_handles_values_straddling_pi():
    """Brief: 'the angle wrapping handles values that straddle +-pi'.  This is
    the wrap used inside the plaquette sum, where getting it wrong manufactures
    spurious vortices."""
    raw = np.array([0.0, math.pi, -math.pi, math.pi + 1e-9, -math.pi - 1e-9,
                    1.9 * math.pi, -1.9 * math.pi, 2 * math.pi, 3.5])
    wrapped = ob.wrap_delta(raw)

    assert np.all(wrapped > -math.pi - 1e-12)
    assert np.all(wrapped <= math.pi + 1e-12)
    # A wrapped difference must be congruent to the original mod 2pi.
    residual = (wrapped - raw) / (2 * math.pi)
    assert np.allclose(residual, np.rint(residual))

    assert wrapped[1] == pytest.approx(math.pi)
    assert wrapped[2] == pytest.approx(math.pi)
    assert wrapped[3] == pytest.approx(-math.pi, abs=1e-8)
    assert wrapped[5] == pytest.approx(-0.1 * math.pi)
    assert wrapped[7] == pytest.approx(0.0, abs=1e-12)


def test_wrap_delta_on_angles_that_actually_straddle_the_cut():
    """Two spins at +0.99pi and -0.99pi differ by 0.02pi physically, but their
    raw difference is 1.98pi.  Without the wrap the plaquette sum would see a
    full turn where there is none."""
    difference = ob.wrap_delta(np.array([-0.99 * math.pi - 0.99 * math.pi]))
    assert difference[0] == pytest.approx(0.02 * math.pi, abs=1e-12)


# ---------------------------------------------------------------------------
# Vortices
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [8, 12, 16])
def test_single_vortex_gives_exactly_one_plus_one_plaquette(size):
    """Brief: 'a hand-built single vortex gives exactly one plaquette with
    w = +1'.

    Checked on the interior plaquettes.  The restriction is physics, not a
    fudge: on a torus the winding numbers must sum to zero (see the next test),
    so a configuration with exactly one +1 plaquette and nothing else cannot
    exist.  The atan2 vortex field is not periodic, and the compensating
    charge shows up on the plaquettes that span the periodic seam -- the last
    row and column.  Away from that seam the construction has precisely one
    +1 plaquette, at the core, and nothing else.
    """
    core = size // 2 - 1
    theta = vortex_field_from_angle_function(size, core + 0.5, core + 0.5, charge=1)
    interior = ob.vortex_field(theta)[0][: size - 1, : size - 1]

    assert interior[core, core] == 1
    assert np.sum(interior == 1) == 1
    assert np.sum(interior == -1) == 0


@pytest.mark.parametrize("size", [8, 12, 16])
def test_single_antivortex_gives_exactly_one_minus_one_plaquette(size):
    """Brief: '...and an antivortex gives w = -1'.  Same construction with the
    angle field negated, which reverses the sense of circulation."""
    core = size // 2 - 1
    theta = vortex_field_from_angle_function(size, core + 0.5, core + 0.5, charge=-1)
    interior = ob.vortex_field(theta)[0][: size - 1, : size - 1]

    assert interior[core, core] == -1
    assert np.sum(interior == -1) == 1
    assert np.sum(interior == 1) == 0


@pytest.mark.parametrize("size", [8, 16, 24])
def test_vortex_antivortex_pair_is_exact_on_the_torus(size):
    """The torus-legal version of the single-vortex check: a +-1 dipole has
    exactly one +1 plaquette and exactly one -1 plaquette over the WHOLE
    lattice, with no seam artefacts, because its far field is a dipole that
    decays fast enough to be consistent with periodicity."""
    windings = ob.vortex_field(vortex_antivortex_pair(size))[0]
    assert np.sum(windings == 1) == 1
    assert np.sum(windings == -1) == 1
    assert np.count_nonzero(windings) == 2
    assert windings.sum() == 0
    assert ob.vortex_density(vortex_antivortex_pair(size))[0] == pytest.approx(
        2.0 / size**2)


def test_total_winding_is_zero_on_a_torus():
    """Topological constraint: with periodic boundaries the plaquette phases
    telescope around a closed surface, so the winding numbers must sum to zero
    for ANY configuration.  Vortices are only ever created in +-1 pairs.  This
    is the strongest single check on the plaquette traversal -- a wrong corner
    ordering breaks it immediately."""
    rng = np.random.default_rng(10)
    configs = [xy.random_configuration(12, rng) for _ in range(20)]
    for temperature in (0.4, 0.9, 1.4):
        sampler = xy.WolffSampler(12, temperature, seed=11)
        sampler.run(500)
        for _ in range(10):
            sampler.run(5)
            configs.append(sampler.theta.copy())

    windings = ob.vortex_field(np.stack(configs))
    assert np.all(windings.sum(axis=(1, 2)) == 0)


def test_winding_numbers_are_well_defined_integers():
    """Each plaquette sum must sit on an exact multiple of 2pi to within
    floating-point noise.  If it does not, the rounding in vortex_field is
    papering over a genuine problem."""
    sampler = xy.WolffSampler(16, 0.9, seed=12)
    sampler.run(300)
    configs = []
    for _ in range(30):
        sampler.run(5)
        configs.append(sampler.theta.copy())
    residual = ob.plaquette_defect_residual(np.stack(configs))
    assert residual.max() < 1e-9


def test_winding_is_restricted_to_minus_one_zero_plus_one():
    """The brief asserts w is in {-1, 0, +1}; verify it on equilibrium data at
    the hottest temperature used, where defects are densest."""
    sampler = xy.WolffSampler(16, 1.5, seed=13)
    sampler.run(300)
    configs = []
    for _ in range(50):
        sampler.run(5)
        configs.append(sampler.theta.copy())
    histogram = ob.vortex_charge_histogram(np.stack(configs))
    assert set(histogram) <= {-1, 0, 1}, f"unexpected winding numbers: {histogram}"


def test_aligned_and_smooth_states_have_no_vortices():
    """A uniform state and a smooth long-wavelength spin wave are both
    vortex-free; only configurations with a genuine phase singularity should
    register."""
    assert ob.vortex_density(xy.aligned_configuration(16))[0] == 0.0

    rows, cols = np.mgrid[0:16, 0:16]
    # One full period across the lattice, so it is periodic AND smooth.
    spin_wave = 0.3 * np.sin(2 * math.pi * cols / 16) + 0.3 * np.cos(2 * math.pi * rows / 16)
    assert ob.vortex_density(spin_wave)[0] == 0.0


def test_vortex_density_is_invariant_under_global_rotation():
    """Vorticity is a property of angle differences, so adding a constant to
    every angle -- including an amount that pushes many spins across the
    branch cut -- must not change a single winding number."""
    rng = np.random.default_rng(14)
    theta = xy.random_configuration(16, rng)
    reference = ob.vortex_field(theta)[0]
    for shift in (0.1, 1.5, math.pi, 2.9, -4.0):
        shifted = xy.wrap_angles(theta + shift)
        assert np.array_equal(ob.vortex_field(shifted)[0], reference)


def test_vortex_density_rises_with_temperature():
    """The physical signature of the BKT transition: bound pairs below, free
    vortices above.  rho_v must be tiny at T = 0.5 and substantial at T = 1.5."""
    densities = []
    for temperature in (0.5, 0.9, 1.5):
        sampler = xy.WolffSampler(16, temperature, seed=15)
        sampler.run(1000)
        configs = []
        for _ in range(60):
            sampler.run(4)
            configs.append(sampler.theta.copy())
        densities.append(ob.vortex_density(np.stack(configs)).mean())

    assert densities[0] < densities[1] < densities[2]
    assert densities[0] < 0.005, f"rho_v should be ~0 at T=0.5, got {densities[0]}"
    assert densities[2] > 0.05, f"rho_v should be sizeable at T=1.5, got {densities[2]}"


# ---------------------------------------------------------------------------
# Energy, magnetisation, specific heat
# ---------------------------------------------------------------------------

def test_energy_per_spin_matches_total_energy():
    rng = np.random.default_rng(16)
    stack = np.stack([xy.random_configuration(8, rng) for _ in range(5)])
    for index, config in enumerate(stack):
        assert ob.energy_per_spin(stack)[index] == pytest.approx(
            xy.total_energy(config) / 64)


def test_magnetization_limits():
    """|m| = 1 for a fully aligned state; |m| ~ 0 for random angles."""
    assert ob.magnetization(xy.aligned_configuration(16, 0.7))[0] == pytest.approx(1.0)

    rng = np.random.default_rng(17)
    random_m = ob.magnetization(np.stack(
        [xy.random_configuration(32, rng) for _ in range(20)])).mean()
    # Random angles give |m| ~ sqrt(pi/4/N) ~ 0.03 for N = 1024.
    assert random_m < 0.1


def test_magnetization_is_rotation_invariant():
    rng = np.random.default_rng(18)
    theta = xy.random_configuration(16, rng)
    reference = ob.magnetization(theta)[0]
    for shift in (0.4, 2.0, -3.1):
        assert ob.magnetization(theta + shift)[0] == pytest.approx(reference)


def test_specific_heat_matches_the_definition():
    rng = np.random.default_rng(19)
    energies = rng.normal(-100.0, 5.0, size=4000)
    expected = energies.var(ddof=1) / (64 * 0.9**2)
    assert ob.specific_heat(energies, 0.9, 64) == pytest.approx(expected)


def test_specific_heat_is_zero_without_fluctuations():
    assert ob.specific_heat(np.full(100, -128.0), 1.0, 64) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Helicity modulus
# ---------------------------------------------------------------------------

def test_helicity_modulus_is_one_for_the_aligned_state():
    """At T -> 0 the system is a perfect spin-wave medium: every cos term is 1
    and every sin term is 0, so Upsilon = J = 1.  This fixes the normalisation
    of the estimator -- if the bare term were divided by 2N instead of N,
    Upsilon would come out at 0.5 here."""
    theta = xy.aligned_configuration(16, 0.4)
    assert ob.helicity_modulus(theta, 0.1) == pytest.approx(1.0)


def test_helicity_modulus_components_are_symmetric_for_isotropic_states():
    rng = np.random.default_rng(20)
    stack = np.stack([xy.random_configuration(16, rng) for _ in range(200)])
    parts = ob.helicity_modulus_components(stack, 1.0)
    # The x and y directions are statistically equivalent on a square lattice.
    assert parts["upsilon_x"] == pytest.approx(parts["upsilon_y"], abs=0.05)


def test_helicity_modulus_falls_with_temperature():
    """Upsilon is the spin-wave stiffness: large in the quasi-ordered phase,
    driven to ~0 above T_BKT by free vortices screening the phase twist."""
    stiffnesses = []
    for temperature in (0.5, 0.9, 1.5):
        sampler = xy.WolffSampler(16, temperature, seed=21)
        sampler.run(1000)
        configs = []
        for _ in range(200):
            sampler.run(3)
            configs.append(sampler.theta.copy())
        stiffnesses.append(ob.helicity_modulus(np.stack(configs), temperature))

    assert stiffnesses[0] > stiffnesses[1] > stiffnesses[2]
    assert stiffnesses[0] > 0.7, "stiffness should be high deep in the ordered phase"
    assert abs(stiffnesses[2]) < 0.15, "stiffness should collapse at T = 1.5"


def test_helicity_modulus_sin_mean_vanishes_by_symmetry():
    """<sum sin(dtheta)> = 0 by the global O(2) symmetry, which is why the
    second-moment form of the fluctuation term equals the variance."""
    sampler = xy.WolffSampler(16, 0.9, seed=22)
    sampler.run(500)
    configs = []
    for _ in range(300):
        sampler.run(3)
        configs.append(sampler.theta.copy())
    parts = ob.helicity_modulus_components(np.stack(configs), 0.9)
    assert abs(parts["sin_mean_x"]) < 0.05
    assert abs(parts["sin_mean_y"]) < 0.05


# ---------------------------------------------------------------------------
# Autocorrelation and error bars
# ---------------------------------------------------------------------------

def test_autocorrelation_of_white_noise_is_a_delta():
    rng = np.random.default_rng(23)
    rho = ob.autocorrelation(rng.normal(size=20000))
    assert rho[0] == pytest.approx(1.0)
    assert np.all(np.abs(rho[1:50]) < 0.05)


def test_integrated_autocorr_time_of_white_noise_is_one_half():
    """For an uncorrelated series tau_int = 1/2 by definition, which is the
    floor of the estimator (clipped to tau_min for downstream use)."""
    rng = np.random.default_rng(24)
    result = ob.integrated_autocorr_time(rng.normal(size=50000), tau_min=0.1)
    assert result["tau_int"] == pytest.approx(0.5, abs=0.1)
    assert result["converged"] == 1.0


@pytest.mark.parametrize("phi", [0.5, 0.8, 0.9])
def test_integrated_autocorr_time_recovers_ar1_theory(phi):
    """An AR(1) process x_t = phi x_{t-1} + noise has rho(t) = phi^t exactly,
    hence tau_int = 1/2 + phi/(1-phi).  Testing against a process with a known
    answer is the only way to know the Sokal windowing is implemented right;
    testing it on Monte Carlo data would just be comparing it to itself.
    """
    rng = np.random.default_rng(25)
    n_samples = 400000
    noise = rng.normal(size=n_samples)
    series = np.empty(n_samples)
    series[0] = noise[0]
    for index in range(1, n_samples):
        series[index] = phi * series[index - 1] + noise[index]

    expected = 0.5 + phi / (1.0 - phi)
    result = ob.integrated_autocorr_time(series, window_c=5.0)
    assert result["converged"] == 1.0
    assert result["tau_int"] == pytest.approx(expected, rel=0.1)


def test_integrated_autocorr_time_is_clipped_and_flagged():
    result = ob.integrated_autocorr_time(np.array([1.0]), tau_min=1.0)
    assert result["tau_int"] == 1.0
    assert result["converged"] == 0.0


def test_jackknife_reproduces_the_standard_error_of_a_mean():
    """For a linear estimator the jackknife error must agree with the ordinary
    standard error of the mean -- a calibration check on the implementation."""
    rng = np.random.default_rng(26)
    samples = rng.normal(size=4000)
    estimate, error = ob.jackknife(samples, lambda x: float(np.mean(x)), n_blocks=20)
    assert estimate == pytest.approx(samples.mean())
    assert error == pytest.approx(samples.std(ddof=1) / math.sqrt(4000), rel=0.3)


def test_jackknife_handles_a_nonlinear_estimator():
    """The case it actually exists for: a variance, which is what C and Upsilon
    are built from and where the standard error of the mean does not apply."""
    rng = np.random.default_rng(27)
    samples = rng.normal(scale=2.0, size=4000)
    estimate, error = ob.jackknife(samples, lambda x: float(np.var(x, ddof=1)), n_blocks=20)
    assert estimate == pytest.approx(4.0, rel=0.1)
    # Asymptotic error of a variance estimate is sigma^2 * sqrt(2/n).
    assert error == pytest.approx(4.0 * math.sqrt(2 / 4000), rel=0.5)


def test_stack_and_single_configuration_agree():
    """Every observable must accept either (L, L) or (n, L, L) and agree."""
    rng = np.random.default_rng(28)
    config = xy.random_configuration(8, rng)
    for function in (ob.energy_per_spin, ob.magnetization, ob.vortex_density):
        single = function(config)
        stacked = function(config[None, ...])
        assert single.shape == (1,)
        assert np.allclose(single, stacked)


# ---------------------------------------------------------------------------
# Location-matched vortex comparison (added after external review)
# ---------------------------------------------------------------------------

def test_matching_a_configuration_against_itself_is_perfect():
    sampler = xy.WolffSampler(16, 1.2, seed=40)
    sampler.run(400)
    configs = []
    for _ in range(10):
        sampler.run(4)
        configs.append(sampler.theta.copy())
    theta = np.stack(configs)
    result = ob.match_vortices(theta, theta)
    assert result["recall"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)


def test_matching_against_a_vortex_free_field_gives_zero_recall():
    sampler = xy.WolffSampler(16, 1.3, seed=41)
    sampler.run(400)
    sampler.run(4)
    theta = sampler.theta[None]
    uniform = np.zeros_like(theta)
    result = ob.match_vortices(theta, uniform)
    assert result["recall"] == 0.0
    assert math.isnan(result["precision"])     # no reconstructed vortices at all


def test_matching_catches_right_count_in_wrong_places():
    """The failure mode the density statistics cannot see: identical vortex
    COUNT, completely different positions.  Slope and ratio both say 1.0;
    recall and precision must say ~0."""
    size = 16
    rows, cols = np.mgrid[0:size, 0:size]
    def dipole(x1, x2):
        return (np.arctan2(rows - 7.5, cols - x1)
                - np.arctan2(rows - 7.5, cols - x2))
    left = dipole(3.5, 11.5)[None]
    moved = np.roll(dipole(3.5, 11.5), 6, axis=0)[None]   # same defects, shifted far

    assert ob.vortex_density(left)[0] == pytest.approx(ob.vortex_density(moved)[0])
    result = ob.match_vortices(left, moved)
    assert result["recall"] == 0.0
    assert result["precision"] == 0.0


def test_matching_tolerates_a_one_plaquette_displacement():
    size = 16
    rows, cols = np.mgrid[0:size, 0:size]
    base = (np.arctan2(rows - 7.5, cols - 3.5)
            - np.arctan2(rows - 7.5, cols - 11.5))[None]
    nudged = np.roll(base, 1, axis=1)
    assert ob.match_vortices(base, nudged, radius=1)["recall"] == pytest.approx(1.0)
    assert ob.match_vortices(base, nudged, radius=0)["recall"] == 0.0


def test_relaxation_removes_vortices_and_costs_little_squared_error():
    """The MSE-indifference probe.  A zero-temperature quench deletes most of
    the vortices; the squared error it costs is the objective's own valuation
    of those vortices."""
    sampler = xy.WolffSampler(32, 1.1, seed=42)
    sampler.run(600)
    configs = []
    for _ in range(20):
        sampler.run(4)
        configs.append(sampler.theta.copy())
    theta = np.stack(configs)

    relaxed = ob.relax_to_zero_temperature(theta, steps=10)
    before = ob.vortex_density(theta).mean()
    after = ob.vortex_density(relaxed).mean()
    assert after < 0.3 * before, "relaxation should annihilate most defects"

    cost = (((np.cos(theta) - np.cos(relaxed)) ** 2
             + (np.sin(theta) - np.sin(relaxed)) ** 2).sum(axis=(1, 2))
            / (2 * 32 * 32)).mean()
    # Far below the ~0.45 per site that the trained models actually incur.
    assert cost < 0.40


def test_relaxation_preserves_unit_spins():
    rng = np.random.default_rng(43)
    theta = rng.uniform(-math.pi, math.pi, size=(3, 8, 8))
    relaxed = ob.relax_to_zero_temperature(theta, steps=5)
    assert np.all(np.isfinite(relaxed))
    assert np.all(np.abs(relaxed) <= math.pi + 1e-9)
