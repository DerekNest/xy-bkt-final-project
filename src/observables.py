"""Observables for the 2D XY model: e, |m|, C, vortex density, helicity modulus.

Everything here is vectorised numpy acting on a stack of configurations of
shape ``(n_configs, L, L)``, or on a single ``(L, L)`` configuration.  Per-
configuration quantities (e, |m|, rho_v) come back as length-``n_configs``
arrays; thermal averages that are not means of a per-configuration quantity
(the specific heat and the helicity modulus, both of which involve a variance)
come back as scalars with a jackknife error.

Units: J = k_B = 1, so energies are in units of J and T in units of J/k_B.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

TWO_PI = 2.0 * math.pi


def _as_stack(theta: np.ndarray) -> np.ndarray:
    """View a single (L, L) configuration as a length-1 stack; pass stacks through."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 2:
        return theta[None, ...]
    if theta.ndim != 3:
        raise ValueError(f"expected (L, L) or (n, L, L), got shape {theta.shape}")
    return theta


def wrap_delta(delta: np.ndarray | float) -> np.ndarray:
    """Wrap angle differences into (-pi, pi].

    This is the single most important line in the vortex code.  A bare
    difference of two angles that each live in (-pi, pi] can be as large as
    2pi, and a plaquette sum of unwrapped differences would count a spurious
    2pi winding every time a pair straddles the branch cut.  Wrapping first
    makes the plaquette sum the *physical* phase accumulated around the loop,
    which is what quantises to 2pi times an integer.

    ``pi - ((pi - d) mod 2pi)`` is used instead of ``((d + pi) mod 2pi) - pi``
    so that the interval is (-pi, pi] rather than [-pi, pi); d = pi stays at
    +pi rather than flipping to -pi.

    Time complexity: O(n).  Space complexity: O(n).
    """
    return math.pi - np.mod(math.pi - np.asarray(delta, dtype=np.float64), TWO_PI)


# ---------------------------------------------------------------------------
# Per-configuration observables
# ---------------------------------------------------------------------------

def bond_differences(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the raw (unwrapped) x- and y-bond angle differences.

    An x-bond joins ``(r, c)`` to ``(r, c+1)``; a y-bond joins ``(r, c)`` to
    ``(r+1, c)``.  With periodic boundaries there are exactly N bonds of each
    orientation, so each returned array has the shape of the input stack and
    together they enumerate all 2N bonds exactly once.

    No wrapping is applied: both callers (energy, helicity) feed these straight
    into cos or sin, which are 2pi-periodic, so wrapping would be wasted work.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    theta = _as_stack(theta)
    delta_x = theta - np.roll(theta, -1, axis=2)
    delta_y = theta - np.roll(theta, -1, axis=1)
    return delta_x, delta_y


def energy_per_spin(theta: np.ndarray, coupling_j: float = 1.0) -> np.ndarray:
    """Energy per spin ``e = -(J/N) sum_<ij> cos(theta_i - theta_j)``.

    Ground state (all spins aligned) gives e = -2J: every site contributes one
    x-bond and one y-bond, each with cos = 1.  The corresponding total energy
    is -2JN, which is the Stage 1 unit test.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    delta_x, delta_y = bond_differences(theta)
    n_sites = delta_x.shape[1] * delta_x.shape[2]
    bond_sum = np.cos(delta_x).sum(axis=(1, 2)) + np.cos(delta_y).sum(axis=(1, 2))
    return -coupling_j * bond_sum / n_sites


def magnetization(theta: np.ndarray) -> np.ndarray:
    """Magnitude of the mean spin, ``|m| = |(1/N) sum_i s_i|``, per configuration.

    |m| is used rather than the vector m because the Hamiltonian has a global
    O(2) symmetry: the direction of m wanders freely over a long chain (and the
    Wolff update moves it in large jumps), so only the magnitude is meaningful.

    In the thermodynamic limit the XY model has |m| = 0 at ALL T > 0 (Mermin-
    Wagner): no true long-range order, hence no symmetry-broken phase and no
    conventional order parameter for the BKT transition.  On a finite lattice
    |m| is nonzero and falls off smoothly through the transition region, which
    is exactly why it is a poor locator of T_BKT and why the helicity modulus
    is used instead.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    theta = _as_stack(theta)
    mean_cos = np.cos(theta).mean(axis=(1, 2))
    mean_sin = np.sin(theta).mean(axis=(1, 2))
    return np.sqrt(mean_cos**2 + mean_sin**2)


def _plaquette_loop_sum(theta: np.ndarray) -> np.ndarray:
    """Sum of the four wrapped angle differences around every plaquette.

    Each plaquette is the unit square anchored at ``(r, c)`` and is traversed

        (r, c) -> (r, c+1) -> (r+1, c+1) -> (r+1, c) -> back to (r, c),

    which is counterclockwise when the column index is read as x (increasing
    to the right) and the row index as y (increasing upward).  Orientation
    matters only for the SIGN of the winding number -- rho_v uses |w| and is
    orientation-blind -- but the sign is what distinguishes a vortex from an
    antivortex, so it is pinned down here and verified in the tests against the
    textbook field theta = atan2(y - y0, x - x0), which winds by +2pi.

    Every difference is wrapped into (-pi, pi] BEFORE summing.  This is the
    single most important detail in the vortex code: a bare difference of two
    angles each in (-pi, pi] can be as large as 2pi, so a sum of unwrapped
    differences would register a spurious 2pi winding every time a pair
    straddles the branch cut.  Wrapping first makes the sum the *physical*
    phase accumulated around the loop, which is what quantises.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    theta = _as_stack(theta)
    corner_00 = theta                                             # (r,   c)
    corner_01 = np.roll(theta, -1, axis=2)                        # (r,   c+1)
    corner_11 = np.roll(np.roll(theta, -1, axis=1), -1, axis=2)   # (r+1, c+1)
    corner_10 = np.roll(theta, -1, axis=1)                        # (r+1, c)
    return (
        wrap_delta(corner_01 - corner_00)
        + wrap_delta(corner_11 - corner_01)
        + wrap_delta(corner_10 - corner_11)
        + wrap_delta(corner_00 - corner_10)
    )


def vortex_field(theta: np.ndarray) -> np.ndarray:
    """Integer winding number of every plaquette; shape matches the input stack.

        w = round( sum_of_wrapped_differences / 2pi )

    Because each wrapped term lies in (-pi, pi], the loop sum lies in
    (-4pi, 4pi], so w is in {-2, ..., +2} arithmetically; in practice |w| > 1
    requires all four differences to be near their extremes simultaneously and
    does not occur in equilibrium configurations, so w is in {-1, 0, +1} as the
    project brief states.  :func:`vortex_charge_histogram` is provided to check
    that claim on real data rather than assume it.

    Topological invariant, worth stating because it is the reason one of the
    Stage 1 tests had to be reformulated: with periodic boundary conditions the
    winding numbers MUST sum to zero over the whole lattice.  The phase
    differences telescope around the closed surface of the torus, so every
    vortex is accompanied by an antivortex somewhere.  A single isolated
    vortex is not a legal configuration on a torus at all.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    return np.rint(_plaquette_loop_sum(theta) / TWO_PI).astype(np.int8)


def vortex_charge_histogram(theta: np.ndarray) -> dict[int, int]:
    """Count how many plaquettes carry each winding number.

    Diagnostic for the "w is in {-1, 0, +1}" claim.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    windings = vortex_field(theta)
    values, counts = np.unique(windings, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}


def vortex_density(theta: np.ndarray) -> np.ndarray:
    """Vortex density ``rho_v = (1/N) sum_plaquettes |w|``, per configuration.

    Counts vortices and antivortices together, so rho_v is the total density of
    topological defects of either sign.  This is the quantity whose onset marks
    the BKT transition: below T_BKT defects exist only as tightly bound +-1
    pairs (an exponentially small density, suppressed by the pair's logarithmic
    binding energy), and above T_BKT pairs unbind and the density rises
    steeply.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    windings = vortex_field(theta)
    n_sites = windings.shape[1] * windings.shape[2]
    return np.abs(windings).sum(axis=(1, 2)) / n_sites


def plaquette_defect_residual(theta: np.ndarray) -> np.ndarray:
    """Max distance of any plaquette sum from an exact multiple of 2pi.

    A diagnostic, not physics: if this is not tiny then the winding numbers are
    not well defined and the rounding in :func:`vortex_field` is hiding a bug
    (a wrong traversal order, or a missing wrap).  Compared against
    ``observables.vortex_round_tol`` from config.yaml.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    scaled = _plaquette_loop_sum(theta) / TWO_PI
    return np.abs(scaled - np.rint(scaled)).max(axis=(1, 2))


# ---------------------------------------------------------------------------
# Thermal averages that involve a variance
# ---------------------------------------------------------------------------

def specific_heat(energy_total: np.ndarray, temperature: float, n_sites: int) -> float:
    """Specific heat per spin ``C = (<E^2> - <E>^2) / (N T^2)``.

    ``energy_total`` is the TOTAL energy of each configuration (not per spin);
    the N in the denominator is what makes C intensive.  This is the usual
    fluctuation-dissipation form, C = dE/dT / N, obtained by differentiating
    the partition function twice.

    For the XY model the BKT transition is NOT visible as a divergence here:
    the transition is driven by vortex unbinding, the free energy is
    non-analytic only in an essential-singularity sense, and what survives on a
    finite lattice is a broad, finite, size-independent bump sitting slightly
    ABOVE T_BKT (it comes from the entropy of unbinding, not from criticality).
    A sharp peak that grows with L would mean something is wrong.

    Time complexity: O(n).  Space complexity: O(1).
    """
    energy_total = np.asarray(energy_total, dtype=np.float64)
    variance = energy_total.var(ddof=1)
    return float(variance / (n_sites * temperature**2))


def helicity_modulus(theta: np.ndarray, temperature: float,
                     coupling_j: float = 1.0) -> float:
    """Helicity modulus Upsilon, averaged over the x and y bond directions.

    For the x direction,

        Upsilon_x = (J/N) <sum_x cos(dtheta)>
                    - (J^2/(N T)) < ( sum_x sin(dtheta) )^2 >,

    with the sums running over the N x-oriented bonds.  Physically Upsilon is
    the spin-wave stiffness: the second derivative of the free energy with
    respect to an imposed phase twist across the system.  The first term is the
    bare (mean-field) stiffness and the second is the reduction caused by
    fluctuations -- in particular by vortices, which screen the twist.

    Why this is the observable that locates T_BKT: Kosterlitz-Thouless theory
    predicts that Upsilon jumps discontinuously from ``2T/pi`` to 0 at T_BKT in
    the thermodynamic limit (the "universal jump", Nelson & Kosterlitz 1977).
    On a finite lattice the jump is smeared into a smooth crossing of the line
    ``2T/pi``, and the crossing point T*(L) approaches T_BKT from above with a
    notoriously slow 1/ln^2(L) correction.

    Note on the second term: ``<sum_x sin(dtheta)>`` vanishes by the global O(2)
    symmetry, so the second moment used here equals the variance up to
    statistical noise.  The second-moment form is the standard expression and
    is what the project brief specifies; the difference is a check, not a
    choice, and ``helicity_modulus_components`` returns the mean so it can be
    inspected.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    parts = helicity_modulus_components(theta, temperature, coupling_j)
    return 0.5 * (parts["upsilon_x"] + parts["upsilon_y"])


def helicity_modulus_components(theta: np.ndarray, temperature: float,
                                coupling_j: float = 1.0) -> dict[str, float]:
    """Both directional helicity moduli plus the diagnostic first moments.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    theta = _as_stack(theta)
    n_sites = theta.shape[1] * theta.shape[2]
    delta_x, delta_y = bond_differences(theta)

    result: dict[str, float] = {}
    for label, delta in (("x", delta_x), ("y", delta_y)):
        cos_sum = np.cos(delta).sum(axis=(1, 2))
        sin_sum = np.sin(delta).sum(axis=(1, 2))
        bare = coupling_j * cos_sum.mean() / n_sites
        fluct = coupling_j**2 * (sin_sum**2).mean() / (n_sites * temperature)
        result[f"upsilon_{label}"] = float(bare - fluct)
        result[f"bare_{label}"] = float(bare)
        result[f"fluct_{label}"] = float(fluct)
        # Should be ~0 by symmetry; a large value flags a chain stuck in one
        # sector rather than a bug in the estimator.
        result[f"sin_mean_{label}"] = float(sin_sum.mean() / n_sites)
    return result


# ---------------------------------------------------------------------------
# Autocorrelation analysis
# ---------------------------------------------------------------------------

def autocorrelation(series: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Normalised autocorrelation function rho(t) of a time series.

    Computed through the FFT (Wiener-Khinchin) rather than by direct summation:
    the direct double loop is O(n * max_lag), which for n = 20000 pilot
    measurements and a long window is wasteful.

    Time complexity: O(n log n).  Space complexity: O(n).
    """
    series = np.asarray(series, dtype=np.float64)
    n_samples = series.size
    if n_samples < 2:
        return np.ones(1)
    centred = series - series.mean()

    # Zero-pad to >= 2n so the circular correlation computed by the FFT equals
    # the linear one we want (no wrap-around contamination).
    n_fft = 1 << (2 * n_samples - 1).bit_length()
    spectrum = np.fft.rfft(centred, n=n_fft)
    acov = np.fft.irfft(spectrum * np.conjugate(spectrum), n=n_fft)[:n_samples]
    acov /= np.arange(n_samples, 0, -1)  # unbiased count of pairs at each lag

    if acov[0] <= 0:
        return np.ones(1)
    rho = acov / acov[0]
    if max_lag is not None:
        rho = rho[: max_lag + 1]
    return rho


def integrated_autocorr_time(series: np.ndarray, window_c: float = 5.0,
                             tau_min: float = 1.0,
                             tau_max: float = 500.0) -> dict[str, float]:
    """Integrated autocorrelation time via Sokal's automatic windowing.

    ``tau_int(W) = 1/2 + sum_{t=1}^{W} rho(t)``, truncated at the first window
    W satisfying ``W >= window_c * tau_int(W)``.  The truncation is necessary,
    not cosmetic: rho(t) at large t is pure noise of order 1/sqrt(n), and
    summing it to n would add a random walk of variance ~n to the estimate.
    The self-consistent window keeps every term that is statistically
    significant for an exponentially decaying rho and discards the rest;
    ``window_c = 5`` is the standard choice.

    The returned ``tau_int`` is clipped to at least ``tau_min`` so that the
    downstream sample spacing ``ceil(2 tau)`` is never 0.  ``converged`` records
    whether the window criterion was actually met -- if it was not, the estimate
    is a lower bound and the caller must say so rather than quietly using it.

    Time complexity: O(n log n), dominated by :func:`autocorrelation`.
    Space complexity: O(n).
    """
    series = np.asarray(series, dtype=np.float64)
    n_samples = series.size
    rho = autocorrelation(series)
    if rho.size < 2:
        return {"tau_int": tau_min, "window": 0.0, "converged": 0.0,
                "n_samples": float(n_samples)}

    tau = 0.5
    window = 0
    converged = False
    for lag in range(1, rho.size):
        tau += rho[lag]
        if lag >= window_c * tau:
            window = lag
            converged = True
            break
        if tau > tau_max:
            window = lag
            break
    else:
        window = rho.size - 1

    tau = float(min(max(tau, tau_min), tau_max))
    return {
        "tau_int": tau,
        "window": float(window),
        "converged": float(converged),
        "n_samples": float(n_samples),
        # Statistical error on tau_int itself (Madras & Sokal 1988):
        # sqrt(2(2W+1)/n) * tau.  Reported so an under-resolved tau is visible.
        "tau_error": float(tau * math.sqrt(2.0 * (2.0 * window + 1.0) / n_samples))
        if n_samples > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Error bars
# ---------------------------------------------------------------------------

def jackknife(samples: np.ndarray, estimator: Callable[[np.ndarray], float],
              n_blocks: int = 20) -> tuple[float, float]:
    """Blocked jackknife estimate and standard error of a derived quantity.

    Needed because C and Upsilon are *nonlinear* functions of the sample (both
    contain a variance), so the naive "standard error of the mean" does not
    apply to them.  Blocking rather than leave-one-out also absorbs any
    residual autocorrelation left over after the 2*tau thinning: as long as the
    block length exceeds tau, the blocks are effectively independent.

    Returns ``(full_sample_estimate, jackknife_standard_error)``.

    Time complexity: O(n_blocks * cost(estimator)).  Space complexity: O(n).
    """
    samples = np.asarray(samples)
    n_samples = samples.shape[0]
    n_blocks = int(min(n_blocks, n_samples))
    if n_blocks < 2:
        return float(estimator(samples)), float("nan")

    full = float(estimator(samples))
    edges = np.linspace(0, n_samples, n_blocks + 1).astype(int)
    partials = np.empty(n_blocks)
    for block in range(n_blocks):
        keep = np.ones(n_samples, dtype=bool)
        keep[edges[block]:edges[block + 1]] = False
        partials[block] = estimator(samples[keep])

    # Standard jackknife variance for n_blocks equal-size deletions.
    mean_partial = partials.mean()
    variance = (n_blocks - 1) / n_blocks * np.sum((partials - mean_partial) ** 2)
    return full, float(math.sqrt(max(variance, 0.0)))


def match_vortices(original: np.ndarray, reconstructed: np.ndarray,
                   radius: int = 1) -> dict[str, float]:
    """Location-matched precision and recall for vortices, not just density.

    The slope and ratio statistics compare vortex DENSITIES.  A reconstruction
    could carry the right number of vortices in entirely the wrong places and
    still score a slope near 1.  This pairs them up instead: an original
    plaquette of charge q counts as recovered if a reconstructed plaquette of
    the SAME charge lies within ``radius`` plaquettes of it (Chebyshev
    distance, respecting the periodic boundary).

        recall    = recovered originals / all originals
        precision = matched reconstructions / all reconstructions

    This does not matter while slopes are ~0.01, since there is almost nothing
    to locate, but it becomes the meaningful question as soon as capacity
    brings the density back.

    Time complexity: O(n * N * (2r+1)^2).  Space complexity: O(n * N).
    """
    w_original = vortex_field(original)
    w_reconstructed = vortex_field(reconstructed)

    # A reconstructed charge is "reachable" from a site if it sits anywhere in
    # the (2r+1)^2 neighbourhood; build that by rolling, which wraps correctly.
    def dilate(field: np.ndarray, charge: int) -> np.ndarray:
        present = (field == charge)
        out = np.zeros_like(present)
        for d_row in range(-radius, radius + 1):
            for d_col in range(-radius, radius + 1):
                out |= np.roll(np.roll(present, d_row, axis=1), d_col, axis=2)
        return out

    matched_original = np.zeros(w_original.shape[0])
    total_original = np.zeros(w_original.shape[0])
    matched_reconstructed = np.zeros(w_original.shape[0])
    total_reconstructed = np.zeros(w_original.shape[0])

    for charge in (1, -1):
        near_reconstructed = dilate(w_reconstructed, charge)
        near_original = dilate(w_original, charge)
        is_original = (w_original == charge)
        is_reconstructed = (w_reconstructed == charge)
        matched_original += (is_original & near_reconstructed).sum(axis=(1, 2))
        total_original += is_original.sum(axis=(1, 2))
        matched_reconstructed += (is_reconstructed & near_original).sum(axis=(1, 2))
        total_reconstructed += is_reconstructed.sum(axis=(1, 2))

    with np.errstate(invalid="ignore", divide="ignore"):
        recall = float(matched_original.sum() / total_original.sum()) \
            if total_original.sum() > 0 else float("nan")
        precision = float(matched_reconstructed.sum() / total_reconstructed.sum()) \
            if total_reconstructed.sum() > 0 else float("nan")
    return {"recall": recall, "precision": precision,
            "n_original": float(total_original.sum()),
            "n_reconstructed": float(total_reconstructed.sum())}


def vortex_match_masks(original: np.ndarray, reconstructed: np.ndarray,
                       radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Per-plaquette version of :func:`match_vortices`, for plotting and per-T splits.

    Returns ``(original_matched, reconstructed_matched)``, boolean stacks the
    shape of the input: True where a defect has a same-sign partner within
    ``radius`` plaquettes (Chebyshev, periodic) in the other field.  Summing
    them reproduces the matched counts of :func:`match_vortices` exactly.

    The matching is reachability, not a one-to-one assignment: one
    reconstructed defect can "recover" two originals that sit next to each
    other.  At equilibrium densities on these lattices that is rare, and it is
    the same convention the summary statistics use.

    Time complexity: O(n * N * (2r+1)^2).  Space complexity: O(n * N).
    """
    w_original = vortex_field(original)
    w_reconstructed = vortex_field(reconstructed)

    def dilate(present: np.ndarray) -> np.ndarray:
        out = np.zeros_like(present)
        for d_row in range(-radius, radius + 1):
            for d_col in range(-radius, radius + 1):
                out |= np.roll(np.roll(present, d_row, axis=1), d_col, axis=2)
        return out

    original_matched = np.zeros(w_original.shape, dtype=bool)
    reconstructed_matched = np.zeros(w_original.shape, dtype=bool)
    for charge in (1, -1):
        is_original = w_original == charge
        is_reconstructed = w_reconstructed == charge
        original_matched |= is_original & dilate(is_reconstructed)
        reconstructed_matched |= is_reconstructed & dilate(is_original)
    return original_matched, reconstructed_matched


def relax_to_zero_temperature(theta: np.ndarray, steps: int = 10) -> np.ndarray:
    """Align every spin with the sum of its four neighbours, ``steps`` times.

    A crude zero-temperature quench.  It annihilates bound vortex-antivortex
    pairs quickly and erodes free vortices more slowly, which makes it a useful
    probe: the squared error between a configuration and its relaxed version is
    the price, in the training objective's own units, of deleting its vortices.

    Averaging spin VECTORS rather than angles is essential -- averaging angles
    across the branch cut is meaningless.

    Time complexity: O(steps * n * N).  Space complexity: O(n * N).
    """
    theta = _as_stack(theta)
    cos_part, sin_part = np.cos(theta), np.sin(theta)
    for _ in range(steps):
        cos_sum = sum(np.roll(cos_part, shift, axis=axis)
                      for shift in (-1, 1) for axis in (1, 2))
        sin_sum = sum(np.roll(sin_part, shift, axis=axis)
                      for shift in (-1, 1) for axis in (1, 2))
        norm = np.sqrt(cos_sum**2 + sin_sum**2)
        norm[norm < 1e-12] = 1.0
        cos_part, sin_part = cos_sum / norm, sin_sum / norm
    return np.arctan2(sin_part, cos_part)
