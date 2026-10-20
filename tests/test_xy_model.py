"""Stage 1 tests for the lattice, the energy, and the Wolff cluster update."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import observables as ob
from src import xy_model as xy


# ---------------------------------------------------------------------------
# Lattice geometry
# ---------------------------------------------------------------------------

def test_neighbor_table_is_symmetric_and_periodic():
    """If j is a neighbour of i then i must be a neighbour of j, including
    across the periodic seam.  An asymmetric table would make the Wolff bond
    probability direction-dependent and silently break detailed balance."""
    size = 6
    table = xy.make_neighbor_table(size)
    assert table.shape == (size * size, 4)
    for site in range(size * size):
        for direction in range(4):
            neighbor = table[site, direction]
            assert site in table[neighbor], f"{site} -> {neighbor} not reciprocated"


def test_neighbor_table_has_four_distinct_neighbors():
    table = xy.make_neighbor_table(8)
    for site in range(64):
        assert len(set(table[site])) == 4
        assert site not in table[site], "a site must not be its own neighbour"


def test_neighbor_table_wraps_corners():
    """Site 0 (row 0, col 0) must wrap to the far edge in both directions."""
    size = 4
    table = xy.make_neighbor_table(size)
    right, left, down, up = table[0]
    assert right == 1
    assert left == size - 1              # wraps to col 3
    assert down == size                  # row 1, col 0
    assert up == size * (size - 1)       # wraps to row 3


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [4, 8, 16])
def test_aligned_state_has_energy_minus_two_n(size):
    """THE ground-state check from the project brief: every one of the 2N bonds
    contributes cos(0) = 1, so E = -2JN exactly."""
    n_sites = size * size
    for angle in (0.0, 1.0, -2.5, math.pi):
        theta = xy.aligned_configuration(size, angle)
        assert xy.total_energy(theta) == pytest.approx(-2.0 * n_sites)
        assert ob.energy_per_spin(theta)[0] == pytest.approx(-2.0)


def test_antialigned_state_has_energy_plus_two_n():
    """A checkerboard of 0 and pi is the maximum-energy state: every bond has
    cos(pi) = -1, so E = +2JN.  Confirms the bond enumeration counts all 2N
    bonds and no more."""
    size = 8
    rows, cols = np.mgrid[0:size, 0:size]
    theta = np.where((rows + cols) % 2 == 0, 0.0, math.pi)
    assert xy.total_energy(theta) == pytest.approx(2.0 * size * size)


def test_energy_is_invariant_under_global_rotation():
    """The Hamiltonian depends only on angle differences, so a global O(2)
    rotation must not change the energy.  This symmetry is why only |m|, and
    not m itself, is a meaningful observable."""
    rng = np.random.default_rng(0)
    theta = xy.random_configuration(8, rng)
    reference = xy.total_energy(theta)
    for shift in (0.3, 1.7, -2.2):
        assert xy.total_energy(theta + shift) == pytest.approx(reference)


def test_energy_scales_with_coupling():
    rng = np.random.default_rng(1)
    theta = xy.random_configuration(6, rng)
    assert xy.total_energy(theta, 2.0) == pytest.approx(2.0 * xy.total_energy(theta, 1.0))


# ---------------------------------------------------------------------------
# Angle wrapping
# ---------------------------------------------------------------------------

def test_wrap_angles_handles_values_straddling_pi():
    """Brief: 'the angle wrapping handles values that straddle +-pi'.  The
    convention is the half-open interval (-pi, pi], so +pi stays put and -pi
    maps to +pi (they are the same angle)."""
    raw = np.array([0.0, 0.5, math.pi, -math.pi, math.pi + 0.1, -math.pi - 0.1,
                    3 * math.pi, -3 * math.pi, 7.0, -7.0, 100.0])
    wrapped = xy.wrap_angles(raw)

    assert np.all(wrapped > -math.pi - 1e-12)
    assert np.all(wrapped <= math.pi + 1e-12)
    # Wrapping must not change the physical spin direction.
    assert np.allclose(np.cos(wrapped), np.cos(raw))
    assert np.allclose(np.sin(wrapped), np.sin(raw))
    # Specific straddling cases.
    assert wrapped[2] == pytest.approx(math.pi)
    assert wrapped[3] == pytest.approx(math.pi)
    assert wrapped[4] == pytest.approx(-math.pi + 0.1)
    assert wrapped[5] == pytest.approx(math.pi - 0.1)


def test_wrap_angles_is_idempotent():
    rng = np.random.default_rng(2)
    raw = rng.uniform(-50, 50, size=500)
    once = xy.wrap_angles(raw)
    assert np.allclose(xy.wrap_angles(once), once)


# ---------------------------------------------------------------------------
# Wolff reflection
# ---------------------------------------------------------------------------

def test_reflection_preserves_spin_length():
    """Brief: 'a Wolff reflection preserves spin length'.  Spins are stored as
    angles, so unit length is automatic -- the real content of the check is
    that s -> s - 2(s.r)r, written in angle form as theta -> pi + 2phi - theta,
    is the reflection it claims to be: it maps a unit vector to a unit vector,
    flips the component along r, and preserves the component perpendicular."""
    rng = np.random.default_rng(3)
    theta = rng.uniform(-math.pi, math.pi, size=400)
    for phi in rng.uniform(0, 2 * math.pi, size=10):
        reflected = xy.reflect_spin(theta, phi)

        spin = np.stack([np.cos(theta), np.sin(theta)])
        spin_reflected = np.stack([np.cos(reflected), np.sin(reflected)])
        unit_r = np.array([math.cos(phi), math.sin(phi)])

        # Unit length preserved.
        assert np.allclose(np.linalg.norm(spin_reflected, axis=0), 1.0)
        # Matches the vector form s - 2(s.r)r exactly.
        projection = unit_r @ spin
        assert np.allclose(spin_reflected, spin - 2.0 * projection * unit_r[:, None])
        # Parallel component flips, perpendicular component is untouched.
        unit_perp = np.array([-math.sin(phi), math.cos(phi)])
        assert np.allclose(unit_r @ spin_reflected, -projection)
        assert np.allclose(unit_perp @ spin_reflected, unit_perp @ spin)


def test_reflection_is_an_involution():
    """Reflecting twice about the same axis is the identity, which is what makes
    the Wolff move reversible and hence detailed-balance-compatible."""
    rng = np.random.default_rng(4)
    theta = rng.uniform(-math.pi, math.pi, size=200)
    for phi in (0.0, 0.7, 2.9, 5.5):
        twice = xy.reflect_spin(xy.reflect_spin(theta, phi), phi)
        assert np.allclose(np.cos(twice), np.cos(theta), atol=1e-12)
        assert np.allclose(np.sin(twice), np.sin(theta), atol=1e-12)


def test_reflection_preserves_energy_when_applied_globally():
    """Reflecting EVERY spin is a global symmetry of the Hamiltonian, so the
    energy must be unchanged.  The Wolff update reflects only a cluster, and the
    energy change then comes entirely from the cluster's boundary bonds -- which
    is what the bond probability is designed to account for."""
    rng = np.random.default_rng(5)
    theta = xy.random_configuration(8, rng)
    reference = xy.total_energy(theta)
    assert xy.total_energy(xy.reflect_spin(theta, 1.234)) == pytest.approx(reference)


# ---------------------------------------------------------------------------
# Wolff update mechanics
# ---------------------------------------------------------------------------

def test_wolff_update_keeps_angles_in_range_and_moves_spins():
    sampler = xy.WolffSampler(8, 0.9, seed=6)
    for _ in range(200):
        cluster_size = sampler.update()
        assert 1 <= cluster_size <= 64
        assert np.all(sampler.theta > -math.pi - 1e-9)
        assert np.all(sampler.theta <= math.pi + 1e-9)


def test_wolff_update_reflects_a_contiguous_cluster():
    """Every reflected site must lie in one connected component of the lattice
    graph: the cluster is grown by following bonds, so a disconnected 'cluster'
    would mean the neighbour table or the stack bookkeeping is wrong."""
    size = 8
    sampler = xy.WolffSampler(size, 1.0, seed=7)
    before = sampler.theta.copy()
    sampler.update()
    moved = np.argwhere(~np.isclose(before, sampler.theta))
    assert len(moved) >= 1

    moved_set = {(int(r), int(c)) for r, c in moved}
    # Flood-fill from one member and check we reach all of them.
    start = next(iter(moved_set))
    seen, stack = {start}, [start]
    while stack:
        row, col = stack.pop()
        for d_row, d_col in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbor = ((row + d_row) % size, (col + d_col) % size)
            if neighbor in moved_set and neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    assert seen == moved_set


def test_wolff_cluster_fraction_grows_as_temperature_falls():
    """Physical sanity check on the bond probability: p = 1 - exp(-2|a_i a_j|/T)
    rises as T falls, so clusters must occupy a larger fraction of the lattice
    at low T.  A sign error in the exponent inverts this trend."""
    fractions = []
    for temperature in (1.5, 1.0, 0.6):
        sampler = xy.WolffSampler(16, temperature, seed=8)
        sampler.run(200)
        fractions.append(sampler.run(800) / 256)
    assert fractions[0] < fractions[1] < fractions[2]
    assert fractions[0] < 0.2, "clusters should be small deep in the disordered phase"
    assert fractions[2] > 0.4, "clusters should be large deep in the ordered phase"


def test_wolff_is_reproducible_from_the_seed():
    first = xy.WolffSampler(8, 0.9, seed=99)
    first.run(300)
    second = xy.WolffSampler(8, 0.9, seed=99)
    second.run(300)
    assert np.allclose(first.theta, second.theta)

    other = xy.WolffSampler(8, 0.9, seed=100)
    other.run(300)
    assert not np.allclose(first.theta, other.theta)


# ---------------------------------------------------------------------------
# The correctness test that matters: two samplers, one distribution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("temperature", [0.6, 1.2])
def test_wolff_agrees_with_metropolis(temperature):
    """Wolff and Metropolis share no code and satisfy detailed balance by
    different mechanisms, so agreement on <e> and <|m|> is strong evidence that
    the embedded-Ising bond probability is correct.  A wrong sign or factor of 2
    there still yields a perfectly well-behaved Markov chain -- it just samples
    the wrong distribution, and this is the test that would catch it.

    Tolerance is 4 sigma on the combined blocked standard errors, loose enough
    not to flake and tight enough to catch an O(1) error in the distribution.
    """
    size = 6
    n_blocks = 20

    def blocked_error(values):
        blocks = np.array_split(np.asarray(values), n_blocks)
        means = np.array([b.mean() for b in blocks])
        return means.std(ddof=1) / math.sqrt(n_blocks)

    sampler = xy.WolffSampler(size, temperature, seed=21)
    sampler.run(4000)
    wolff_e, wolff_m = [], []
    for _ in range(4000):
        sampler.run(3)
        wolff_e.append(ob.energy_per_spin(sampler.theta)[0])
        wolff_m.append(ob.magnetization(sampler.theta)[0])

    xy.seed_numba_rng(22)
    neighbors = xy.make_neighbor_table(size)
    theta = xy.random_configuration(size, np.random.default_rng(22)).reshape(-1)
    xy.metropolis_run(theta, neighbors, temperature, 4000)
    metro_e, metro_m = [], []
    for _ in range(4000):
        xy.metropolis_run(theta, neighbors, temperature, 5)
        config = theta.reshape(size, size)
        metro_e.append(ob.energy_per_spin(config)[0])
        metro_m.append(ob.magnetization(config)[0])

    for name, left, right in (("e", wolff_e, metro_e), ("|m|", wolff_m, metro_m)):
        difference = abs(np.mean(left) - np.mean(right))
        combined = math.hypot(blocked_error(left), blocked_error(right))
        assert difference < 4.0 * combined, (
            f"{name} at T={temperature}: Wolff {np.mean(left):.5f} vs "
            f"Metropolis {np.mean(right):.5f}, {difference / combined:.1f} sigma apart"
        )
