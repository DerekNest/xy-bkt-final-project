"""2D XY model: lattice representation, energy, and the Wolff cluster update.

Model
-----
    H = -J sum_<ij> cos(theta_i - theta_j)

on an L x L square lattice with periodic boundary conditions in both
directions.  Sites carry a planar unit spin s_i = (cos theta_i, sin theta_i);
<ij> runs over nearest-neighbour pairs, of which there are 2N for N = L*L
sites.  Throughout this project J = k_B = 1, so T is in units of J/k_B.

Sampler
-------
Wolff single-cluster algorithm, embedded-Ising formulation
(U. Wolff, Phys. Rev. Lett. 62, 361 (1989)).  Why a cluster algorithm at all:
near a critical point a local Metropolis update has an autocorrelation time
that grows like the correlation length to some power (critical slowing down),
and the BKT transition is exactly where we need good statistics.  The Wolff
update flips an extended, correlated region in one move, which keeps tau_int
small (order a few cluster updates) even at T_BKT.

Conventions fixed here and relied on everywhere else
----------------------------------------------------
* Configurations are 2-D float64 arrays ``theta[row, col]`` of shape (L, L).
  The hot loops take the flattened view; index i corresponds to
  ``row = i // L``, ``col = i % L``.
* Angles are kept wrapped into (-pi, pi].  Nothing physical depends on this --
  every observable goes through cos/sin -- but it stops the angles from
  drifting to large magnitudes over millions of reflections, where the
  resolution of a float64 near a given angle quietly degrades.
* Randomness inside the jitted kernels comes from numba's OWN generator state,
  which is independent of ``numpy.random`` and of any ``Generator`` object.
  Seed it with :func:`seed_numba_rng`; see that function's note.
"""

from __future__ import annotations

import math

import numba
import numpy as np

TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Lattice geometry
# ---------------------------------------------------------------------------

def make_neighbor_table(size: int) -> np.ndarray:
    """Build the (N, 4) int32 table of nearest neighbours with periodic wrap.

    Column order is (right, left, down, up) in (row, col) terms, i.e.
    ``[col+1, col-1, row+1, row-1]``, each taken modulo ``size``.  The table is
    built once per lattice size and reused for every update, which keeps the
    modulo arithmetic out of the inner loop -- that loop runs of order 10^9
    times over the full dataset, so it is worth the N*4 ints of memory.

    Time complexity: O(N) for N = size^2.  Space complexity: O(N).
    """
    n_sites = size * size
    table = np.empty((n_sites, 4), dtype=np.int32)
    rows, cols = np.divmod(np.arange(n_sites), size)
    table[:, 0] = rows * size + (cols + 1) % size
    table[:, 1] = rows * size + (cols - 1) % size
    table[:, 2] = ((rows + 1) % size) * size + cols
    table[:, 3] = ((rows - 1) % size) * size + cols
    return table


# ---------------------------------------------------------------------------
# Configuration constructors
# ---------------------------------------------------------------------------

def random_configuration(size: int, rng: np.random.Generator) -> np.ndarray:
    """Infinite-temperature start: every angle i.i.d. uniform on (-pi, pi].

    Time complexity: O(N).  Space complexity: O(N).
    """
    return rng.uniform(-math.pi, math.pi, size=(size, size))


def aligned_configuration(size: int, angle: float = 0.0) -> np.ndarray:
    """Zero-temperature start: every spin at the same angle.

    Time complexity: O(N).  Space complexity: O(N).
    """
    return np.full((size, size), float(angle), dtype=np.float64)


def wrap_angles(theta: np.ndarray) -> np.ndarray:
    """Map angles into (-pi, pi], the half-open interval used project-wide.

    ``pi - ((pi - x) mod 2pi)`` is used rather than the more familiar
    ``((x + pi) mod 2pi) - pi`` because the latter lands on the interval
    [-pi, pi), putting the boundary case x = pi at -pi.  The two agree
    everywhere except on a measure-zero set, but the vortex-winding code is
    built around the (-pi, pi] convention and consistency is free here.

    Time complexity: O(n) in the number of angles.  Space complexity: O(n).
    """
    return math.pi - np.mod(math.pi - theta, TWO_PI)


# ---------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------

def total_energy(theta: np.ndarray, coupling_j: float = 1.0) -> float:
    """Total energy ``-J sum_<ij> cos(theta_i - theta_j)`` of one configuration.

    Each of the 2N bonds is counted exactly once by summing only the +col and
    +row neighbours of every site; with periodic boundaries that enumerates
    every bond with no double counting.  A fully aligned state therefore gives
    E = -2JN, which is the Stage 1 unit test.

    Time complexity: O(N).  Space complexity: O(N) for the two rolled copies.
    """
    right = np.cos(theta - np.roll(theta, -1, axis=1))
    down = np.cos(theta - np.roll(theta, -1, axis=0))
    return float(-coupling_j * (right.sum() + down.sum()))


# ---------------------------------------------------------------------------
# Wolff single-cluster update
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def seed_numba_rng(seed: int) -> None:  # pragma: no cover - trivial wrapper
    """Seed numba's internal RNG, which the jitted kernels draw from.

    This is deliberately a separate, jitted entry point: ``np.random.seed``
    called from Python seeds NumPy's legacy global state, which the compiled
    kernels never touch.  Reproducing a chain therefore means calling THIS
    function, not seeding a ``Generator``.  The seed itself is derived in
    ``config_io.derive_seed`` from the master seed and the chain label.

    Time complexity: O(1).  Space complexity: O(1).
    """
    np.random.seed(seed)


@numba.njit(cache=True, fastmath=False)
def wolff_update(theta_flat: np.ndarray, neighbors: np.ndarray, temperature: float,
                 in_cluster: np.ndarray, stack: np.ndarray, cluster: np.ndarray,
                 coupling_j: float = 1.0) -> int:
    """Perform one Wolff single-cluster update in place; return the cluster size.

    Derivation of the bond probability (this is the part worth being able to
    reproduce on a whiteboard).  Pick a random unit vector r at angle phi and
    split each spin into components parallel and perpendicular to r,
    ``a_i = s_i . r = cos(theta_i - phi)``.  Then

        s_i . s_j = a_i a_j + (perpendicular part),

    and the reflection ``s -> s - 2 (s.r) r`` flips the sign of a_i while
    leaving the perpendicular part untouched.  So, as far as the reflection is
    concerned, only the ``-J a_i a_j`` piece of each bond matters.  Writing
    ``a_i = eps_i |a_i|`` with ``eps_i = sign(a_i) = +-1``, that piece is

        -J |a_i| |a_j| eps_i eps_j,

    i.e. an Ising model in the variables eps_i with a bond-dependent but
    strictly FERROMAGNETIC coupling ``K_ij = J |a_i| |a_j| >= 0``.  Applying the
    standard Wolff/Swendsen-Wang rule to that embedded Ising model, a bond is
    activated with probability ``1 - exp(-2 K_ij / T)`` when eps_i = eps_j, and
    with probability 0 when eps_i != eps_j.  Both cases are captured at once by

        p = 1 - exp(min(0, -(2 J / T) a_i a_j)),

    since the argument is negative exactly when eps_i = eps_j.  The
    perpendicular components drop out of the probability entirely, which is why
    this works for a continuous-spin model at all.

    The cluster is grown using the ORIGINAL (unreflected) angles and only
    reflected once it is complete.  Growing in the fixed embedded Ising model
    is what the derivation above licenses; "reflect as you go" implementations
    are also correct but need the opposite sign in the exponent, and mixing the
    two conventions is a silent, hard-to-find bug.

    Reflection in angle form: the reflected spin satisfies
    ``cos(theta' - phi) = -cos(theta - phi)`` and
    ``sin(theta' - phi) = +sin(theta - phi)``, hence
    ``theta' = pi + 2 phi - theta``.

    ``in_cluster``, ``stack`` and ``cluster`` are caller-owned scratch buffers
    (length N) so that the per-update cost carries no allocation.  ``in_cluster``
    must arrive all-False and is left all-False on return.

    Time complexity: O(|C|) expected, for cluster size |C| -- each member is
    popped once and its 4 bonds tested once; no O(N) work is done per update.
    Space complexity: O(N) for the caller's scratch buffers, O(1) extra here.
    """
    n_sites = theta_flat.shape[0]
    phi = np.random.random() * TWO_PI
    two_j_over_t = 2.0 * coupling_j / temperature

    seed_site = np.random.randint(0, n_sites)
    in_cluster[seed_site] = True
    stack[0] = seed_site
    cluster[0] = seed_site
    n_stack = 1
    n_cluster = 1

    while n_stack > 0:
        n_stack -= 1
        site_i = stack[n_stack]
        a_i = math.cos(theta_flat[site_i] - phi)

        for direction in range(4):
            site_j = neighbors[site_i, direction]
            if in_cluster[site_j]:
                continue
            a_j = math.cos(theta_flat[site_j] - phi)
            arg = -two_j_over_t * a_i * a_j
            # arg >= 0 means the embedded Ising signs disagree: p = 0, skip.
            # Computing 1 - exp(arg) only in the arg < 0 branch also avoids
            # exp() of a large positive number for small T.
            if arg < 0.0 and np.random.random() < 1.0 - math.exp(arg):
                in_cluster[site_j] = True
                stack[n_stack] = site_j
                n_stack += 1
                cluster[n_cluster] = site_j
                n_cluster += 1

    # Reflect the completed cluster and reset the membership buffer.  Angles are
    # rewrapped into (-pi, pi] here so they cannot drift over long chains.
    offset = math.pi + 2.0 * phi
    for index in range(n_cluster):
        site = cluster[index]
        new_angle = offset - theta_flat[site]
        theta_flat[site] = math.pi - (math.pi - new_angle) % TWO_PI
        in_cluster[site] = False

    return n_cluster


@numba.njit(cache=True)
def wolff_run(theta_flat: np.ndarray, neighbors: np.ndarray, temperature: float,
              n_updates: int, coupling_j: float = 1.0) -> int:
    """Apply ``n_updates`` consecutive Wolff updates in place.

    Returns the total number of reflected sites, so the caller can report the
    mean cluster size -- a useful diagnostic, since <|C|>/N is a measure of how
    much of the lattice each update actually moves (it approaches O(1) fractions
    near T_BKT and collapses in the disordered phase).

    Time complexity: O(n_updates * <|C|>).  Space complexity: O(N) scratch.
    """
    n_sites = theta_flat.shape[0]
    in_cluster = np.zeros(n_sites, dtype=numba.boolean)
    stack = np.empty(n_sites, dtype=np.int32)
    cluster = np.empty(n_sites, dtype=np.int32)

    total = 0
    for _ in range(n_updates):
        total += wolff_update(theta_flat, neighbors, temperature, in_cluster,
                              stack, cluster, coupling_j)
    return total


class WolffSampler:
    """Thin stateful wrapper that owns the scratch buffers for one chain.

    Keeping the buffers alive across updates is the whole point: a fresh
    ``np.zeros(N)`` per update would dominate the cost of the small-cluster
    updates that occur in the disordered phase.

    Space complexity: O(N) held for the lifetime of the sampler.
    """

    def __init__(self, size: int, temperature: float, seed: int,
                 coupling_j: float = 1.0, theta: np.ndarray | None = None):
        self.size = int(size)
        self.n_sites = self.size * self.size
        self.temperature = float(temperature)
        self.coupling_j = float(coupling_j)
        self.neighbors = make_neighbor_table(self.size)

        seed_numba_rng(int(seed) % (2**32))
        if theta is None:
            # The Python-side Generator is used only for the initial state, so
            # that the start of the chain is tied to the derived seed too.
            theta = random_configuration(self.size, np.random.default_rng(seed))
        self.theta = np.ascontiguousarray(theta, dtype=np.float64)

        self._in_cluster = np.zeros(self.n_sites, dtype=bool)
        self._stack = np.empty(self.n_sites, dtype=np.int32)
        self._cluster = np.empty(self.n_sites, dtype=np.int32)

    def update(self) -> int:
        """One Wolff update; returns the cluster size.  Time: O(|C|)."""
        return wolff_update(self.theta.reshape(-1), self.neighbors, self.temperature,
                            self._in_cluster, self._stack, self._cluster,
                            self.coupling_j)

    def run(self, n_updates: int) -> float:
        """``n_updates`` updates; returns the mean cluster size.

        Time complexity: O(n_updates * <|C|>).  Space complexity: O(N).
        """
        if n_updates <= 0:
            return 0.0
        total = wolff_run(self.theta.reshape(-1), self.neighbors, self.temperature,
                          n_updates, self.coupling_j)
        return total / n_updates


def reflect_spin(theta: float | np.ndarray, phi: float) -> float | np.ndarray:
    """Reflect angle(s) about the axis perpendicular to the unit vector at ``phi``.

    Exposed for the unit test that checks a reflection preserves spin length and
    is an involution; the production path uses the inlined version inside
    :func:`wolff_update`.

    Time complexity: O(n).  Space complexity: O(n).
    """
    return wrap_angles(math.pi + 2.0 * phi - np.asarray(theta, dtype=np.float64))


# ---------------------------------------------------------------------------
# Reference sampler (validation only -- never used to generate project data)
# ---------------------------------------------------------------------------

@numba.njit(cache=True)
def metropolis_run(theta_flat: np.ndarray, neighbors: np.ndarray, temperature: float,
                   n_sweeps: int, coupling_j: float = 1.0) -> int:
    """Local Metropolis sampler: ``n_sweeps`` sweeps of N single-site proposals.

    This exists for exactly one purpose: to cross-check the Wolff update.  The
    two algorithms share no code and satisfy detailed balance by completely
    different mechanisms -- Metropolis by an explicit accept/reject on dE,
    Wolff by the construction of the embedded-Ising bond probability -- so if
    both reproduce the same <e> and <|m|> at the same temperature, the Wolff
    bond probability is almost certainly right.  A wrong sign or a factor of 2
    in that probability still produces a valid-looking Markov chain; it just
    samples the wrong distribution, which is the failure mode this guards
    against.  It is far too slow near T_BKT to use for production data.

    The proposal is a fresh uniform angle rather than a small local step.  That
    has a poor acceptance rate at low T but needs no step-size tuning, and
    tuning would be one more thing that could differ between the two samplers
    and muddy the comparison.

    Returns the number of accepted proposals, so the caller can report the
    acceptance rate.

    Time complexity: O(n_sweeps * N) proposals, each O(1) (4 neighbours).
    Space complexity: O(1) beyond the configuration.
    """
    n_sites = theta_flat.shape[0]
    accepted = 0
    for _ in range(n_sweeps):
        for _ in range(n_sites):
            site = np.random.randint(0, n_sites)
            old_angle = theta_flat[site]
            new_angle = (np.random.random() * TWO_PI) - math.pi

            delta_energy = 0.0
            for direction in range(4):
                neighbor_angle = theta_flat[neighbors[site, direction]]
                delta_energy -= coupling_j * (
                    math.cos(new_angle - neighbor_angle)
                    - math.cos(old_angle - neighbor_angle)
                )

            if delta_energy <= 0.0 or np.random.random() < math.exp(-delta_energy / temperature):
                theta_flat[site] = new_angle
                accepted += 1
    return accepted
