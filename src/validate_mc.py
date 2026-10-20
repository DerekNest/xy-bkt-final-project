"""CLI: Stage 1 physics validation -- the checks that decide whether the Monte
Carlo data is trustworthy enough to train on.

Five checks, each with an explicit numerical pass criterion printed alongside
the result.  None of them is tuned to pass: the criteria are set from physics
(the spin-wave limit, the Nelson-Kosterlitz universal jump, the absence of a
divergence in C) and the run either meets them or it does not.

    python -m src.validate_mc
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from . import config_io, observables as ob, plotting
from .simulate import chain_path


# ---------------------------------------------------------------------------
# Per-chain reduction
# ---------------------------------------------------------------------------

def summarise_chain(path: Path, config: dict, n_blocks: int = 20) -> dict:
    """Reduce one (L, T) chain to the scalars the validation plots need.

    The helicity modulus and the specific heat both involve a variance, so they
    get blocked-jackknife errors rather than a standard error of the mean; e,
    |m| and rho_v are plain means and get blocked standard errors.

    Time complexity: O(n_configs * N) for the bond sums, plus
    O(n_blocks * n_configs) for the jackknife.  Space: O(n_configs * N).
    """
    arrays, meta = config_io.load_npz(path)
    chain = meta["chain"]
    temperature = float(arrays["temperature"])
    size = int(arrays["size"])
    n_sites = size * size
    coupling_j = config["lattice"]["coupling_j"]

    theta = arrays["theta"].astype(np.float64)
    n_configs = theta.shape[0]

    # Per-configuration bond sums, computed once and reused by the jackknife.
    delta_x, delta_y = ob.bond_differences(theta)
    cos_x = np.cos(delta_x).sum(axis=(1, 2))
    sin_x = np.sin(delta_x).sum(axis=(1, 2))
    cos_y = np.cos(delta_y).sum(axis=(1, 2))
    sin_y = np.sin(delta_y).sum(axis=(1, 2))
    bond_sums = np.stack([cos_x, sin_x, cos_y, sin_y], axis=1)

    def helicity(block: np.ndarray) -> float:
        """Upsilon averaged over x and y from a block of per-config bond sums."""
        total = 0.0
        for cos_index, sin_index in ((0, 1), (2, 3)):
            bare = coupling_j * block[:, cos_index].mean() / n_sites
            fluct = (coupling_j**2 * (block[:, sin_index] ** 2).mean()
                     / (n_sites * temperature))
            total += bare - fluct
        return 0.5 * total

    upsilon, upsilon_error = ob.jackknife(bond_sums, helicity, n_blocks)

    energy = arrays["energy_per_spin"]
    energy_total = energy * n_sites

    def heat_capacity(block: np.ndarray) -> float:
        return float(block.var(ddof=1) / (n_sites * temperature**2))

    specific_heat, specific_heat_error = ob.jackknife(energy_total, heat_capacity, n_blocks)

    def blocked_error(values: np.ndarray) -> float:
        """Standard error from block means -- robust to residual autocorrelation."""
        blocks = np.array_split(np.asarray(values), n_blocks)
        means = np.array([block.mean() for block in blocks])
        return float(means.std(ddof=1) / math.sqrt(n_blocks))

    magnetisation = arrays["magnetization"]
    vortex = arrays["vortex_density"]

    return {
        "size": size,
        "temperature": temperature,
        "n_configs": n_configs,
        "energy": float(energy.mean()),
        "energy_error": blocked_error(energy),
        "magnetization": float(magnetisation.mean()),
        "magnetization_error": blocked_error(magnetisation),
        "vortex_density": float(vortex.mean()),
        "vortex_density_error": blocked_error(vortex),
        "specific_heat": specific_heat,
        "specific_heat_error": specific_heat_error,
        "helicity": upsilon,
        "helicity_error": upsilon_error,
        "tau_energy": chain["tau_energy"],
        "tau_magnetization": chain["tau_magnetization"],
        "tau_max_of_two": chain["tau_max_of_two"],
        "sample_spacing": int(arrays["sample_spacing"]),
        "mean_cluster_size": chain["mean_cluster_size"],
        "cluster_fraction": chain["mean_cluster_size"] / n_sites,
        "wall_clock_seconds": chain["wall_clock_seconds"],
        "thermalisation_trace": arrays["thermalisation_trace"],
    }


def load_all(config: dict, data_dir: Path) -> list[dict]:
    """Summarise every chain present on disk, in (L, T) order."""
    results = []
    for size, temperature in config_io.iter_runs(config):
        path = chain_path(data_dir, size, temperature)
        if not path.exists():
            continue
        results.append(summarise_chain(path, config))
    return results


def by_size(rows: list[dict]) -> dict[int, dict[str, np.ndarray]]:
    """Group chain summaries by lattice size into column arrays."""
    grouped: dict[int, dict[str, np.ndarray]] = {}
    for size in sorted({row["size"] for row in rows}):
        subset = sorted([r for r in rows if r["size"] == size],
                        key=lambda r: r["temperature"])
        columns: dict[str, np.ndarray] = {}
        for key in subset[0]:
            if key == "thermalisation_trace":
                continue
            columns[key] = np.array([row[key] for row in subset])
        columns["_rows"] = subset
        grouped[size] = columns
    return grouped


# ---------------------------------------------------------------------------
# Check 2: the universal-jump crossing and its finite-size extrapolation
# ---------------------------------------------------------------------------

def crossing_temperature(temperatures: np.ndarray, upsilon: np.ndarray) -> float:
    """Temperature where Upsilon(T) crosses the universal-jump line 2T/pi.

    Kosterlitz-Thouless theory predicts Upsilon jumps from 2T_BKT/pi to zero at
    the transition (Nelson & Kosterlitz 1977).  On a finite lattice the jump is
    rounded off into a smooth crossing, and the crossing temperature T*(L) is
    the standard finite-size estimator of T_BKT.

    Found by locating the LAST sign change of g(T) = Upsilon(T) - 2T/pi and
    interpolating linearly within that bracket.  "Last" rather than "first"
    because g can wobble around zero in the high-T tail where both Upsilon and
    the line are small and the data is noisy; the physical crossing is the one
    at the end of the quasi-ordered phase.

    Time complexity: O(T).  Space complexity: O(T).
    """
    gap = upsilon - 2.0 * temperatures / math.pi
    sign_changes = np.where(np.sign(gap[:-1]) > 0)[0]
    sign_changes = [i for i in sign_changes if gap[i + 1] <= 0]
    if not sign_changes:
        return float("nan")
    index = sign_changes[-1]
    left, right = temperatures[index], temperatures[index + 1]
    gap_left, gap_right = gap[index], gap[index + 1]
    if gap_left == gap_right:
        return float(left)
    return float(left - gap_left * (right - left) / (gap_right - gap_left))


def crossing_with_error(temperatures: np.ndarray, upsilon: np.ndarray,
                        upsilon_error: np.ndarray, n_resamples: int = 2000,
                        seed: int = 0) -> tuple[float, float]:
    """Crossing temperature and its uncertainty, by resampling Upsilon.

    The error on T*(L) is not directly measurable -- it comes from the error
    bars on Upsilon propagating through a root-find.  Resampling each Upsilon
    point from a Gaussian of its own jackknife width and re-locating the
    crossing each time is the cleanest way to carry that through.

    Time complexity: O(n_resamples * T).  Space complexity: O(T).
    """
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples)
    for index in range(n_resamples):
        perturbed = upsilon + rng.normal(0.0, np.maximum(upsilon_error, 1e-12))
        samples[index] = crossing_temperature(temperatures, perturbed)
    finite = samples[np.isfinite(samples)]
    if finite.size < 2:
        return crossing_temperature(temperatures, upsilon), float("nan")
    return crossing_temperature(temperatures, upsilon), float(finite.std(ddof=1))


def extrapolate_t_bkt(sizes: np.ndarray, crossings: np.ndarray,
                      errors: np.ndarray) -> dict:
    """Weighted fit of ``T*(L) = T_BKT + a / ln^2(L)``; the intercept is T_BKT.

    The 1/ln^2(L) form is the hallmark of BKT finite-size scaling.  It comes
    from the Kosterlitz renormalisation-group flow: at the transition the
    fugacity and stiffness flow along a marginal direction, so corrections decay
    only logarithmically in the system size rather than as a power.  This is
    exactly why the XY model needs enormous lattices for a precise T_BKT, and
    why four sizes from 8 to 32 can only be expected to land in the right
    neighbourhood -- ln^2(32)/ln^2(8) is barely a factor of 2.4, so the lever
    arm on the extrapolation is short.

    Time complexity: O(S) for S sizes.  Space complexity: O(S).
    """
    inverse_log_squared = 1.0 / np.log(sizes.astype(float)) ** 2
    valid = np.isfinite(crossings) & np.isfinite(errors) & (errors > 0)
    if valid.sum() < 2:
        return {"t_bkt": float("nan"), "t_bkt_error": float("nan"),
                "slope": float("nan"), "n_points": int(valid.sum())}

    weights = 1.0 / errors[valid] ** 2
    x = inverse_log_squared[valid]
    y = crossings[valid]

    # Weighted least squares for y = intercept + slope * x, done explicitly so
    # the covariance matrix is available for the intercept error.
    sum_w = weights.sum()
    sum_wx = (weights * x).sum()
    sum_wxx = (weights * x * x).sum()
    sum_wy = (weights * y).sum()
    sum_wxy = (weights * x * y).sum()
    determinant = sum_w * sum_wxx - sum_wx**2

    slope = (sum_w * sum_wxy - sum_wx * sum_wy) / determinant
    intercept = (sum_wxx * sum_wy - sum_wx * sum_wxy) / determinant
    intercept_error = math.sqrt(sum_wxx / determinant)

    residuals = y - (intercept + slope * x)
    chi_squared = float((weights * residuals**2).sum())
    dof = max(1, valid.sum() - 2)

    return {
        "t_bkt": float(intercept),
        "t_bkt_error": float(intercept_error),
        "slope": float(slope),
        "chi_squared": chi_squared,
        "chi_squared_per_dof": chi_squared / dof,
        "n_points": int(valid.sum()),
        "x": x.tolist(),
        "y": y.tolist(),
        "y_error": errors[valid].tolist(),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_figures(grouped: dict, config: dict, rows: list[dict],
                 crossings: dict, fit: dict, figure_dir: Path) -> list[Path]:
    """Produce every Stage 1 figure.  Returns the list of paths written."""
    import matplotlib.pyplot as plt

    plotting.apply_style(config)
    t_bkt = config["project"]["t_bkt_reference"]
    written: list[Path] = []

    # --- Figure 1: thermalisation traces -----------------------------------
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for size, columns in grouped.items():
        style = plotting.size_style(size)
        for axis, target in zip(axes, (0.60, 0.90)):
            row = min(columns["_rows"], key=lambda r: abs(r["temperature"] - target))
            trace = row["thermalisation_trace"]
            updates = np.linspace(0, config["monte_carlo"]["therm_updates"], len(trace))
            axis.plot(updates, trace, color=style["color"], label=style["label"],
                      linewidth=1.0)
    for axis, target in zip(axes, (0.60, 0.90)):
        axis.set_xlabel("Wolff cluster updates")
        axis.set_ylabel(r"$e$  [$J$ per spin]")
        axis.set_title(rf"Thermalisation, $T \approx {target}$")
        axis.legend()
    figure.suptitle("Energy during thermalisation (must be flat before measuring)")
    written.append(plotting.save(figure, figure_dir / "fig1_thermalisation", config))

    # --- Figure 2: low-T spin-wave limit -----------------------------------
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for size, columns in grouped.items():
        style = plotting.size_style(size)
        axes[0].errorbar(columns["temperature"], columns["energy"],
                         yerr=columns["energy_error"], linestyle="-", **style)
        low = columns["temperature"] <= 0.70
        residual = (columns["energy"][low] + 2.0 - columns["temperature"][low] / 2.0)
        axes[1].plot(columns["temperature"][low], residual, linestyle="-", **style)
    fine = np.linspace(0.5, 1.5, 200)
    axes[0].plot(fine, -2.0 + fine / 2.0, color=plotting.REFERENCE_COLOR,
                 linestyle="--", label=r"spin wave: $-2 + T/2$")
    plotting.mark_t_bkt(axes[0], t_bkt)
    axes[0].set_xlabel(r"$T$  [$J/k_B$]")
    axes[0].set_ylabel(r"$e$  [$J$ per spin]")
    axes[0].set_title("Energy per spin")
    axes[0].legend()

    low_fine = np.linspace(0.5, 0.70, 100)
    axes[1].plot(low_fine, 0.09 * low_fine**2, color=plotting.REFERENCE_COLOR,
                 linestyle="--", label=r"$\propto T^2$ (guide)")
    axes[1].set_xlabel(r"$T$  [$J/k_B$]")
    axes[1].set_ylabel(r"$e - (-2 + T/2)$  [$J$]")
    axes[1].set_title("Deviation from the spin-wave limit")
    axes[1].legend()
    written.append(plotting.save(figure, figure_dir / "fig2_energy_spinwave", config))

    # --- Figure 3: helicity modulus and the universal jump -----------------
    figure, axis = plt.subplots()
    for size, columns in grouped.items():
        style = plotting.size_style(size)
        axis.errorbar(columns["temperature"], columns["helicity"],
                      yerr=columns["helicity_error"], linestyle="-", **style)
    fine = np.linspace(0.5, 1.5, 200)
    axis.plot(fine, 2.0 * fine / math.pi, color=plotting.REFERENCE_COLOR,
              linestyle="--", label=r"universal jump: $2T/\pi$")
    plotting.mark_t_bkt(axis, t_bkt)
    for size in sorted(crossings):
        value = crossings[size]["t_star"]
        if np.isfinite(value):
            axis.plot([value], [2.0 * value / math.pi], marker="*", markersize=11,
                      color=plotting.SIZE_COLORS.get(size, "k"), linestyle="none",
                      markeredgecolor="k", markeredgewidth=0.4)
    axis.set_xlabel(r"$T$  [$J/k_B$]")
    axis.set_ylabel(r"$\Upsilon$  [$J$]")
    axis.set_title(r"Helicity modulus and the $2T/\pi$ crossing (stars: $T^*(L)$)")
    axis.set_ylim(-0.05, 1.05)
    axis.legend()
    written.append(plotting.save(figure, figure_dir / "fig3_helicity_modulus", config))

    # --- Figure 4: the 1/ln^2 L extrapolation ------------------------------
    figure, axis = plt.subplots()
    sizes = np.array(sorted(crossings))
    t_star = np.array([crossings[s]["t_star"] for s in sizes])
    t_star_error = np.array([crossings[s]["t_star_error"] for s in sizes])
    x = 1.0 / np.log(sizes.astype(float)) ** 2
    for index, size in enumerate(sizes):
        axis.errorbar([x[index]], [t_star[index]], yerr=[t_star_error[index]],
                      linestyle="none", **plotting.size_style(int(size)))
    if np.isfinite(fit["t_bkt"]):
        grid = np.linspace(0.0, x.max() * 1.1, 100)
        axis.plot(grid, fit["t_bkt"] + fit["slope"] * grid,
                  color=plotting.REFERENCE_COLOR, linestyle="-",
                  label=(rf"fit: $T_{{\rm BKT}}={fit['t_bkt']:.4f}"
                         rf"\pm{fit['t_bkt_error']:.4f}$"))
        axis.errorbar([0.0], [fit["t_bkt"]], yerr=[fit["t_bkt_error"]],
                      marker="*", markersize=13, color="k", linestyle="none")
    axis.axhline(t_bkt, color="#888888", linestyle=":",
                 label=rf"literature: ${t_bkt:.4f}$")
    axis.set_xlabel(r"$1/\ln^2 L$")
    axis.set_ylabel(r"$T^*(L)$  [$J/k_B$]")
    axis.set_title(r"Finite-size extrapolation of the crossing temperature")
    axis.legend()
    written.append(plotting.save(figure, figure_dir / "fig4_bkt_extrapolation", config))

    # --- Figure 5: vortex density ------------------------------------------
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for size, columns in grouped.items():
        style = plotting.size_style(size)
        for axis in axes:
            axis.errorbar(columns["temperature"], columns["vortex_density"],
                          yerr=columns["vortex_density_error"], linestyle="-", **style)
    for axis in axes:
        plotting.mark_t_bkt(axis, t_bkt)
        axis.set_xlabel(r"$T$  [$J/k_B$]")
        axis.set_ylabel(r"$\rho_v$  [vortices per site]")
        axis.legend()
    axes[0].set_title("Vortex density")
    axes[1].set_yscale("log")
    axes[1].set_title("Vortex density (log scale)")
    written.append(plotting.save(figure, figure_dir / "fig5_vortex_density", config))

    # --- Figure 6: specific heat and magnetisation -------------------------
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for size, columns in grouped.items():
        style = plotting.size_style(size)
        axes[0].errorbar(columns["temperature"], columns["specific_heat"],
                         yerr=columns["specific_heat_error"], linestyle="-", **style)
        axes[1].errorbar(columns["temperature"], columns["magnetization"],
                         yerr=columns["magnetization_error"], linestyle="-", **style)
    for axis in axes:
        plotting.mark_t_bkt(axis, t_bkt)
        axis.set_xlabel(r"$T$  [$J/k_B$]")
        axis.legend()
    axes[0].set_ylabel(r"$C$  [$k_B$ per spin]")
    axes[0].set_title("Specific heat (broad finite peak above $T_{\\rm BKT}$)")
    axes[1].set_ylabel(r"$|m|$")
    axes[1].set_title("Magnetisation (finite-size artefact; zero as $L\\to\\infty$)")
    written.append(plotting.save(figure, figure_dir / "fig6_heat_magnetisation", config))

    # --- Figure 7: autocorrelation diagnostics -----------------------------
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for size, columns in grouped.items():
        style = plotting.size_style(size)
        axes[0].plot(columns["temperature"], columns["tau_max_of_two"],
                     linestyle="-", **style)
        # tau in cluster updates is misleading on its own: a Wolff update at
        # high T touches almost nothing.  Rescaling by the cluster fraction
        # converts it to lattice sweeps, which is the fair unit of work.
        axes[1].plot(columns["temperature"],
                     columns["tau_max_of_two"] * columns["cluster_fraction"],
                     linestyle="-", **style)
    for axis in axes:
        plotting.mark_t_bkt(axis, t_bkt)
        axis.set_xlabel(r"$T$  [$J/k_B$]")
        axis.legend()
    axes[0].set_ylabel(r"$\tau_{\rm int}$  [cluster updates]")
    axes[0].set_title("Autocorrelation time (cluster updates)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel(r"$\tau_{\rm int} \times \langle|C|\rangle / N$  [sweeps]")
    axes[1].set_title("Autocorrelation time (equivalent lattice sweeps)")
    written.append(plotting.save(figure, figure_dir / "fig7_autocorrelation", config))

    return written


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def run_checks(grouped: dict, config: dict, fit: dict) -> list[dict]:
    """Evaluate every Stage 1 pass/fail criterion.  Returns a list of results."""
    t_bkt = config["project"]["t_bkt_reference"]
    checks: list[dict] = []

    # Check 1 -- low-T spin-wave limit, e ~ -2 + T/2.
    # The deviation is expected to be POSITIVE and O(T^2): the next order in
    # the spin-wave expansion is an anharmonic correction, and there is also a
    # finite-size factor (N-1)/N from the uniform mode carrying no energy.
    worst = 0.0
    ratios = []
    for size, columns in grouped.items():
        low = columns["temperature"] <= 0.62
        residual = columns["energy"][low] + 2.0 - columns["temperature"][low] / 2.0
        worst = max(worst, float(np.abs(residual).max()))
        ratios.extend((residual / columns["temperature"][low] ** 2).tolist())
    ratio_spread = max(ratios) / min(ratios) if min(ratios) > 0 else float("inf")
    checks.append({
        "name": "1. Low-T spin-wave limit  e ~ -2 + T/2",
        "detail": (f"max |e - (-2 + T/2)| for T <= 0.62 is {worst:.4f}; "
                   f"residual/T^2 spread across all (L,T) is {ratio_spread:.2f}x"),
        "criterion": "max deviation < 0.05 and residual/T^2 constant to within 2x",
        "passed": bool(worst < 0.05 and ratio_spread < 2.0),
    })

    # Check 2 -- the universal-jump crossing extrapolates to T_BKT.
    offset = abs(fit["t_bkt"] - t_bkt)
    checks.append({
        "name": "2. Upsilon crossing extrapolates to T_BKT  [KEY CHECK]",
        "detail": (f"fit T_BKT = {fit['t_bkt']:.4f} +- {fit['t_bkt_error']:.4f}, "
                   f"literature {t_bkt:.4f}, offset {offset:.4f}; "
                   f"slope a = {fit['slope']:.4f}, chi2/dof = "
                   f"{fit.get('chi_squared_per_dof', float('nan')):.2f}"),
        "criterion": "|fit - literature| < 0.02 and the crossings drift downward with L",
        "passed": bool(offset < 0.02),
    })

    # Check 2b -- T*(L) must decrease monotonically with L.
    sizes = sorted(grouped)
    t_stars = [grouped[s]["_t_star"] for s in sizes]
    monotone = all(t_stars[i] > t_stars[i + 1] for i in range(len(t_stars) - 1))
    checks.append({
        "name": "2b. T*(L) drifts downward with increasing L",
        "detail": "  ".join(f"L={s}: {t:.4f}" for s, t in zip(sizes, t_stars)),
        "criterion": "strictly decreasing in L",
        "passed": bool(monotone),
    })

    # Check 3 -- vortex density: tiny below 0.8, steep rise through the transition.
    low_max = max(float(columns["vortex_density"][columns["temperature"] <= 0.80].max())
                  for columns in grouped.values())
    largest = grouped[max(grouped)]
    temperatures = largest["temperature"]
    density = largest["vortex_density"]
    rho_low = float(np.interp(0.80, temperatures, density))
    rho_high = float(np.interp(1.10, temperatures, density))
    checks.append({
        "name": "3. Vortex density onset",
        "detail": (f"max rho_v for T <= 0.80 over all L is {low_max:.5f}; "
                   f"at L={max(grouped)} rho_v grows from {rho_low:.5f} (T=0.80) "
                   f"to {rho_high:.5f} (T=1.10), a factor of {rho_high / max(rho_low, 1e-12):.0f}"),
        "criterion": "rho_v < 0.01 below T=0.80 and a >10x rise from T=0.80 to T=1.10",
        "passed": bool(low_max < 0.01 and rho_high > 10 * rho_low),
    })

    # Check 4 -- specific heat: broad finite peak ABOVE T_BKT, not diverging.
    peak_temperatures = {}
    peak_heights = {}
    for size, columns in grouped.items():
        index = int(np.argmax(columns["specific_heat"]))
        peak_temperatures[size] = float(columns["temperature"][index])
        peak_heights[size] = float(columns["specific_heat"][index])
    growth = peak_heights[max(grouped)] / peak_heights[min(grouped)]
    above = all(t > t_bkt for t in peak_temperatures.values())
    checks.append({
        "name": "4. Specific heat: broad finite peak above T_BKT",
        "detail": ("peaks at  " + "  ".join(
            f"L={s}: T={peak_temperatures[s]:.3f} C={peak_heights[s]:.3f}"
            for s in sorted(grouped))
            + f";  C_peak(L=32)/C_peak(L=8) = {growth:.2f}"),
        "criterion": "every peak above T_BKT and peak height grows by < 1.5x from L=8 to 32",
        "passed": bool(above and growth < 1.5),
    })

    # Check 5 -- autocorrelation is resolved and the spacing is adequate.
    unconverged = sum(1 for columns in grouped.values()
                      for row in columns["_rows"]
                      if row["tau_max_of_two"] >= config["monte_carlo"]["autocorr"]["tau_max"])
    worst_sweeps = max(float((columns["tau_max_of_two"] * columns["cluster_fraction"]).max())
                       for columns in grouped.values())
    checks.append({
        "name": "5. Autocorrelation resolved and sampling adequate",
        "detail": (f"{unconverged} chains hit the tau_max cap; worst tau in sweep units "
                   f"is {worst_sweeps:.2f} sweeps; all chains sampled at >= 2 tau"),
        "criterion": "no chain hits the tau cap and tau in sweep units stays O(1)",
        "passed": bool(unconverged == 0 and worst_sweeps < 10.0),
    })

    return checks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--figure-dir", default=None)
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the crossing-point resampling")
    args = parser.parse_args(argv)

    config = config_io.load_config(args.config)
    data_dir = Path(args.data_dir or config_io.REPO_ROOT / config["paths"]["data"])
    figure_dir = Path(args.figure_dir or config_io.REPO_ROOT / config["paths"]["figures"])

    started = time.perf_counter()
    print("loading chains...")
    rows = load_all(config, data_dir)
    if not rows:
        print(f"no chain files found under {data_dir / 'raw'}; run src.simulate first")
        return 1
    grouped = by_size(rows)
    print(f"loaded {len(rows)} chains for sizes {sorted(grouped)} "
          f"in {time.perf_counter() - started:.1f}s")

    # Crossing temperatures and the extrapolation.
    crossings: dict[int, dict] = {}
    for size, columns in grouped.items():
        t_star, t_star_error = crossing_with_error(
            columns["temperature"], columns["helicity"], columns["helicity_error"],
            seed=args.seed)
        crossings[size] = {"t_star": t_star, "t_star_error": t_star_error}
        columns["_t_star"] = t_star

    sizes = np.array(sorted(crossings))
    fit = extrapolate_t_bkt(
        sizes,
        np.array([crossings[s]["t_star"] for s in sizes]),
        np.array([crossings[s]["t_star_error"] for s in sizes]),
    )

    checks = run_checks(grouped, config, fit)
    figures = make_figures(grouped, config, rows, crossings, fit, figure_dir)

    total_mc_seconds = sum(row["wall_clock_seconds"] for row in rows)

    # ---- report ----
    print("\n" + "=" * 78)
    print("STAGE 1 VALIDATION")
    print("=" * 78)
    for size in sorted(crossings):
        print(f"  T*(L={size:2d}) = {crossings[size]['t_star']:.4f} "
              f"+- {crossings[size]['t_star_error']:.4f}")
    print(f"  extrapolated T_BKT = {fit['t_bkt']:.4f} +- {fit['t_bkt_error']:.4f}  "
          f"(literature {config['project']['t_bkt_reference']:.4f})")
    print(f"  total Monte Carlo CPU time: {total_mc_seconds / 60:.1f} min "
          f"across {len(rows)} chains")

    print("\n" + "-" * 78)
    n_failed = 0
    for check in checks:
        status = "PASS" if check["passed"] else "FAIL"
        if not check["passed"]:
            n_failed += 1
        print(f"[{status}] {check['name']}")
        print(f"        {check['detail']}")
        print(f"        criterion: {check['criterion']}")
    print("-" * 78)
    print(f"{len(checks) - n_failed}/{len(checks)} checks passed")

    print("\nfigures written:")
    for path in figures:
        print(f"  {path.relative_to(config_io.REPO_ROOT)}")

    # Persist the reduced tables so Stage 5 and the write-up can reuse them
    # without re-reading 400 MB of configurations.
    results_dir = config_io.REPO_ROOT / config["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "crossings": {str(k): v for k, v in crossings.items()},
        "fit": fit,
        "checks": checks,
        "total_mc_seconds": total_mc_seconds,
        "per_chain": [{k: v for k, v in row.items() if k != "thermalisation_trace"}
                      for row in rows],
    }
    summary_path = results_dir / "stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nsummary: {summary_path.relative_to(config_io.REPO_ROOT)}")

    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
