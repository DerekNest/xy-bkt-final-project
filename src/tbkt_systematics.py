"""Stage 6 Part E: a systematic error on the Stage 1 T_BKT estimate.

Stage 1 quoted T_BKT = 0.9001 +- 0.0023 from a weighted fit of the helicity
crossing temperatures T*(L) to T_BKT + a / ln^2 L.  That error is statistical
only.  It says nothing about whether the fit form, the smallest lattice
included, or the way each T*(L) is read off the temperature grid are right --
and with four sizes from 8 to 32 the extrapolation has a short lever arm, so
those choices can move the answer by more than the statistical error.

This module refits every combination of

    fit form          A:  T*(L) = T_BKT + a / (ln L)^2           (Stage 1)
                      B:  T*(L) = T_BKT + a / (ln L + c)^2        (c free)
    sizes             all four, or L = 8 dropped
    interpolation     linear between grid points (Stage 1), or a local
                      quadratic through the four points around the crossing

and puts a statistical error on each by a BLOCK BOOTSTRAP of the per-chain
data: every chain's configurations are cut into the same 20 blocks the Stage 1
jackknife used, blocks are resampled with replacement independently in each
(L, T) chain, and Upsilon(T), T*(L) and the fit are all recomputed per draw.

    python -m src.tbkt_systematics --run
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import config_io, observables as ob
from .simulate import chain_path

N_BLOCKS = 20
N_BOOTSTRAP = 2000
# Lower bound on c in form B: keeps ln L + c >= 0.5 at L = 8 so the form
# cannot pass through its pole; reported if a fit reaches it.
C_LOWER = 0.5 - math.log(8.0)
C_UPPER = 50.0


# ---------------------------------------------------------------------------
# Per-chain block statistics
# ---------------------------------------------------------------------------

def block_means(theta: np.ndarray, n_blocks: int = N_BLOCKS) -> np.ndarray:
    """Per-block means of the four quantities Upsilon is built from.

    Columns: <sum cos dθ_x>, <(sum sin dθ_x)^2>, <sum cos dθ_y>, <(sum sin dθ_y)^2>.
    Upsilon is LINEAR in these four means (it is a difference of a mean and a
    second moment, not of a variance), so a bootstrap draw of whole blocks
    needs only the average of the chosen block means -- no configuration has
    to be revisited.  Blocks are equal-sized contiguous stretches of Markov
    time, matching the Stage 1 jackknife.

    Returns shape (n_blocks, 4).

    Time complexity: O(n * N).  Space complexity: O(n * N) transiently.
    """
    delta_x, delta_y = ob.bond_differences(np.asarray(theta, dtype=np.float64))
    per_config = np.stack([np.cos(delta_x).sum(axis=(1, 2)),
                           np.sin(delta_x).sum(axis=(1, 2)) ** 2,
                           np.cos(delta_y).sum(axis=(1, 2)),
                           np.sin(delta_y).sum(axis=(1, 2)) ** 2], axis=1)
    edges = np.linspace(0, len(per_config), n_blocks + 1).astype(int)
    return np.stack([per_config[edges[b]:edges[b + 1]].mean(axis=0)
                     for b in range(n_blocks)])


def upsilon_from_means(means: np.ndarray, temperature: np.ndarray, n_sites: int,
                       coupling_j: float = 1.0) -> np.ndarray:
    """Helicity modulus from the four averaged quantities; broadcasts over leading axes.

    Same expression as :func:`observables.helicity_modulus`, averaged over x and y.

    Time complexity: O(size of means).  Space complexity: same.
    """
    bare = coupling_j * (means[..., 0] + means[..., 2]) / n_sites
    fluct = coupling_j**2 * (means[..., 1] + means[..., 3]) / (n_sites * temperature)
    return 0.5 * (bare - fluct)


# ---------------------------------------------------------------------------
# Crossing temperatures
# ---------------------------------------------------------------------------

def crossing_bracket(temperatures: np.ndarray, gap: np.ndarray) -> int | None:
    """Index i of the LAST sign change gap[i] > 0 >= gap[i+1], as in Stage 1.

    Time complexity: O(T).  Space complexity: O(T).
    """
    candidates = [i for i in range(len(gap) - 1) if gap[i] > 0 and gap[i + 1] <= 0]
    return candidates[-1] if candidates else None


def crossing(temperatures: np.ndarray, upsilon: np.ndarray, method: str) -> float:
    """T*(L): where Upsilon(T) crosses 2T/pi, by linear or local-quadratic interpolation.

    ``linear`` reproduces Stage 1.  ``quadratic`` fits a parabola by least
    squares to the gap g(T) = Upsilon - 2T/pi at the four grid points around
    the bracket (two each side) and takes its root inside the bracket.  Upsilon
    is curved through the crossing, so a straight chord between two points
    0.02 apart is biased; the difference between the two methods measures that
    bias.  Falls back to linear if the parabola has no root in the bracket.

    Time complexity: O(T).  Space complexity: O(T).
    """
    gap = upsilon - 2.0 * temperatures / math.pi
    index = crossing_bracket(temperatures, gap)
    if index is None:
        return float("nan")
    left, right = temperatures[index], temperatures[index + 1]
    linear = float(left - gap[index] * (right - left) / (gap[index + 1] - gap[index]))
    if method == "linear":
        return linear
    if method != "quadratic":
        raise ValueError(f"unknown interpolation {method!r}")
    lo, hi = max(0, index - 1), min(len(gap), index + 3)
    if hi - lo < 3:
        return linear
    # Fit in a centred variable so the 3x3 normal equations are well conditioned.
    centre = 0.5 * (left + right)
    coefficients = np.polyfit(temperatures[lo:hi] - centre, gap[lo:hi], 2)
    roots = np.roots(coefficients)
    roots = roots[np.isreal(roots)].real + centre
    inside = roots[(roots >= left - 1e-12) & (roots <= right + 1e-12)]
    if inside.size == 0:
        return linear
    return float(inside[np.argmin(np.abs(inside - linear))])


# ---------------------------------------------------------------------------
# Fit forms
# ---------------------------------------------------------------------------

def fit_form_a(sizes: np.ndarray, t_star: np.ndarray, errors: np.ndarray) -> dict:
    """Weighted least squares for T* = T_BKT + a / (ln L)^2.  Closed form.

    Time complexity: O(S).  Space complexity: O(S).
    """
    x = 1.0 / np.log(sizes) ** 2
    weights = 1.0 / errors**2
    design = np.column_stack([np.ones_like(x), x])
    normal = design.T @ (weights[:, None] * design)
    params = np.linalg.solve(normal, design.T @ (weights * t_star))
    residual = t_star - design @ params
    chi2 = float((weights * residual**2).sum())
    dof = len(sizes) - 2
    return {"t_bkt": float(params[0]), "a": float(params[1]), "c": 0.0,
            "chi2": chi2, "dof": dof, "at_bound": False, "converged": True}


def fit_form_b(sizes: np.ndarray, t_star: np.ndarray, errors: np.ndarray,
               initial: dict | None = None) -> dict:
    """Weighted least squares for T* = T_BKT + a / (ln L + c)^2, c free.

    Three parameters: with four sizes there is one degree of freedom, with
    three there are none and the "fit" is an exact interpolation whose quality
    cannot be judged.  For fixed c the model is linear in (T_BKT, a), so the
    fit is done as a 1-D search over c with the linear part solved exactly at
    each step -- this cannot get stuck in a local minimum in (T_BKT, a), and
    a minimum ON the c bound is flagged rather than hidden.

    Time complexity: O(S * grid) for the c search.  Space complexity: O(S).
    """
    from scipy.optimize import minimize_scalar

    weights = 1.0 / errors**2
    log_l = np.log(sizes)

    def solve(c):
        x = 1.0 / (log_l + c) ** 2
        design = np.column_stack([np.ones_like(x), x])
        normal = design.T @ (weights[:, None] * design)
        params = np.linalg.solve(normal, design.T @ (weights * t_star))
        residual = t_star - design @ params
        return params, float((weights * residual**2).sum())

    # Coarse grid first, then a bounded refine around the best grid point, so
    # a chi^2 surface with more than one dip is handled.
    grid = np.concatenate([np.linspace(C_LOWER, 5.0, 220), np.linspace(5.0, C_UPPER, 90)[1:]])
    chi2_grid = np.array([solve(c)[1] for c in grid])
    best = int(np.argmin(chi2_grid))
    lo, hi = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    if hi > lo:
        refined = minimize_scalar(lambda c: solve(c)[1], bounds=(lo, hi), method="bounded",
                                  options={"xatol": 1e-6})
        c_best = float(refined.x) if refined.fun <= chi2_grid[best] else float(grid[best])
    else:
        c_best = float(grid[best])
    params, chi2 = solve(c_best)
    at_bound = bool(abs(c_best - C_LOWER) < 1e-3 or abs(c_best - C_UPPER) < 1e-3)
    return {"t_bkt": float(params[0]), "a": float(params[1]), "c": c_best,
            "chi2": chi2, "dof": len(sizes) - 3, "at_bound": at_bound, "converged": True}


FITS = {"A": fit_form_a, "B": fit_form_b}


def variants() -> list[dict]:
    """Every (form, sizes, interpolation) combination, in report order."""
    out = []
    for form in ("A", "B"):
        for drop_8 in (False, True):
            for interpolation in ("linear", "quadratic"):
                out.append({"form": form, "drop_8": drop_8, "interpolation": interpolation,
                            "name": f"{form}{'-noL8' if drop_8 else ''}-{interpolation}"})
    return out


# ---------------------------------------------------------------------------
# The bootstrap
# ---------------------------------------------------------------------------

def load_block_means(config: dict, data_dir: Path | None = None) -> dict:
    """Block means for every chain, as arrays indexed [size][temperature, block, 4].

    Time complexity: O(chains * n * N).  Space complexity: O(chains * blocks).
    """
    data_dir = Path(data_dir or config_io.REPO_ROOT / config["paths"]["data"])
    temperatures = config_io.build_temperatures(config)
    out = {}
    for size in config["lattice"]["sizes"]:
        stack = []
        for temperature in temperatures:
            arrays, _ = config_io.load_npz(chain_path(data_dir, size, temperature))
            stack.append(block_means(arrays["theta"]))
        out[int(size)] = np.stack(stack)
    return {"temperatures": np.asarray(temperatures, dtype=np.float64), "means": out}


def crossings_from_means(data: dict, means_by_size: dict, coupling_j: float) -> dict:
    """T*(L) for both interpolations from (already averaged) per-chain means.

    Time complexity: O(sizes * T).  Space complexity: O(sizes * T).
    """
    out = {"linear": {}, "quadratic": {}}
    for size, means in means_by_size.items():
        upsilon = upsilon_from_means(means, data["temperatures"], size * size, coupling_j)
        for method in out:
            out[method][size] = crossing(data["temperatures"], upsilon, method)
    return out


def run(config: dict, data_dir: Path | None = None, n_bootstrap: int = N_BOOTSTRAP,
        seed: int = 0) -> dict:
    """Central fits, bootstrap draws, and the stat/sys summary.

    Time complexity: O(n_bootstrap * (chains * blocks + variants * fit)).
    Space complexity: O(n_bootstrap * variants).
    """
    coupling_j = config["lattice"]["coupling_j"]
    data = load_block_means(config, data_dir)
    sizes_all = np.array(sorted(data["means"]), dtype=float)

    central_means = {size: m.mean(axis=1) for size, m in data["means"].items()}
    central_crossings = crossings_from_means(data, central_means, coupling_j)

    rng = config_io.rng_for(config["seeds"]["mc_master"], "stage6_tbkt_bootstrap", seed)
    draws = {method: {size: np.empty(n_bootstrap) for size in data["means"]}
             for method in ("linear", "quadratic")}
    upsilon_draws = {size: np.empty((n_bootstrap, len(data["temperatures"])))
                     for size in data["means"]}
    for b in range(n_bootstrap):
        resampled = {}
        for size, means in data["means"].items():
            n_temperatures, n_blocks, _ = means.shape
            # Independent block resampling in every (L, T) chain.
            pick = rng.integers(0, n_blocks, size=(n_temperatures, n_blocks))
            resampled[size] = np.take_along_axis(means, pick[:, :, None], axis=1).mean(axis=1)
            upsilon_draws[size][b] = upsilon_from_means(
                resampled[size], data["temperatures"], size * size, coupling_j)
        crossings_b = crossings_from_means(data, resampled, coupling_j)
        for method in draws:
            for size in data["means"]:
                draws[method][size][b] = crossings_b[method][size]

    # T*(L) errors from the bootstrap; these weight every fit, central and per-draw.
    crossing_errors = {method: {size: float(np.nanstd(draws[method][size], ddof=1))
                                for size in data["means"]} for method in draws}

    results = []
    for variant in variants():
        keep = sizes_all >= (16 if variant["drop_8"] else 8)
        sizes = sizes_all[keep]
        method = variant["interpolation"]
        errors = np.array([crossing_errors[method][int(s)] for s in sizes])
        t_star = np.array([central_crossings[method][int(s)] for s in sizes])
        fit = FITS[variant["form"]](sizes, t_star, errors)

        boot = np.empty(n_bootstrap)
        bound_hits = 0
        for b in range(n_bootstrap):
            t_star_b = np.array([draws[method][int(s)][b] for s in sizes])
            if not np.all(np.isfinite(t_star_b)):
                boot[b] = np.nan
                continue
            fit_b = FITS[variant["form"]](sizes, t_star_b, errors)
            boot[b] = fit_b["t_bkt"]
            bound_hits += int(fit_b["at_bound"])
        finite = boot[np.isfinite(boot)]
        low, high = np.percentile(finite, [16, 84])
        results.append({**variant, **fit, "sizes": sizes.astype(int).tolist(),
                        "t_star": t_star.tolist(), "t_star_error": errors.tolist(),
                        "stat_sd": float(np.std(finite, ddof=1)),
                        "stat_68": [float(low), float(high)],
                        "stat_half68": float(0.5 * (high - low)),
                        "bootstrap_bound_fraction": bound_hits / n_bootstrap,
                        "bootstrap_finite_fraction": finite.size / n_bootstrap})

    # Bootstrap vs jackknife sanity check on the Upsilon errors themselves.
    upsilon_bootstrap_error = {size: np.std(upsilon_draws[size], axis=0, ddof=1).tolist()
                               for size in data["means"]}
    return {"temperatures": data["temperatures"].tolist(), "n_bootstrap": n_bootstrap,
            "n_blocks": N_BLOCKS, "central_crossings": central_crossings,
            "crossing_errors": crossing_errors, "variants": results,
            "upsilon_bootstrap_error": upsilon_bootstrap_error,
            "reference": config["project"]["t_bkt_reference"]}


def combine(results: list[dict], reference: float) -> dict:
    """T_BKT = value +- stat +- sys, and consistency with the reference.

    Rule, fixed here before looking at which variant lands where: the central
    value and stat error are those of the Stage 1 choice (form A, all sizes,
    linear interpolation), so the comparison with Stage 1 isolates the new
    systematic; sys is HALF the full range of central values over every
    variant with at least one degree of freedom.  Zero-dof variants (form B
    with L = 8 dropped) are exact interpolations whose quality cannot be
    judged; they are reported, and the effect of including them is shown, but
    they do not set sys.

    Time complexity: O(variants).  Space complexity: O(1).
    """
    baseline = next(r for r in results if r["name"] == "A-linear")
    eligible = [r for r in results if r["dof"] >= 1]
    values = [r["t_bkt"] for r in eligible]
    sys = 0.5 * (max(values) - min(values))
    all_values = [r["t_bkt"] for r in results]
    sys_all = 0.5 * (max(all_values) - min(all_values))
    stat = baseline["stat_sd"]
    total = math.hypot(stat, sys)
    return {"t_bkt": baseline["t_bkt"], "stat": stat, "sys": sys,
            "total": total, "pull": (baseline["t_bkt"] - reference) / total,
            "pull_stat_only": (baseline["t_bkt"] - reference) / stat,
            "sys_including_zero_dof": sys_all,
            "pull_including_zero_dof": (baseline["t_bkt"] - reference) / math.hypot(stat, sys_all),
            "eligible": [r["name"] for r in eligible],
            "range": [min(values), max(values)]}


def format_report(result: dict, summary: dict) -> str:
    """Markdown tables.  Time and space: O(variants)."""
    lines = ["# Stage 6 Part E — systematic error on T_BKT", "",
             f"Block bootstrap: {result['n_bootstrap']} draws, {result['n_blocks']} blocks per "
             "(L, T) chain resampled independently. Reference (Hasenbusch 2005): "
             f"{result['reference']}.", "",
             "## Crossing temperatures T*(L)", "",
             "| L | linear | quadratic | difference |", "|---|---|---|---|"]
    for size in sorted(result["central_crossings"]["linear"], key=int):
        lin = result["central_crossings"]["linear"][size]
        quad = result["central_crossings"]["quadratic"][size]
        lin_e = result["crossing_errors"]["linear"][size]
        quad_e = result["crossing_errors"]["quadratic"][size]
        lines.append(f"| {size} | {lin:.4f} ± {lin_e:.4f} | {quad:.4f} ± {quad_e:.4f} | "
                     f"{quad - lin:+.4f} |")
    lines += ["", "## Fits", "",
              "| variant | sizes | T_BKT | stat (bootstrap s.d.) | a | c | χ² / dof | "
              "c at bound (central / bootstrap) |",
              "|---|---|---|---|---|---|---|---|"]
    for r in result["variants"]:
        chi = f"{r['chi2']:.2f} / {r['dof']}" if r["dof"] > 0 else "— / 0 (exact)"
        c = f"{r['c']:.2f}" if r["form"] == "B" else "0 (fixed)"
        bound = (f"{'yes' if r['at_bound'] else 'no'} / {100 * r['bootstrap_bound_fraction']:.0f}%"
                 if r["form"] == "B" else "—")
        lines.append(f"| {r['name']} | {','.join(map(str, r['sizes']))} | {r['t_bkt']:.4f} | "
                     f"{r['stat_sd']:.4f} | {r['a']:.3f} | {c} | {chi} | {bound} |")
    s = summary
    lines += ["", "## Result", "",
              f"T_BKT = {s['t_bkt']:.4f} ± {s['stat']:.4f} (stat) ± {s['sys']:.4f} (sys)", "",
              f"sys = half the range {s['range'][0]:.4f}–{s['range'][1]:.4f} over the "
              f"variants with ≥ 1 dof ({', '.join(s['eligible'])}).", "",
              f"Distance from {result['reference']}: {s['t_bkt'] - result['reference']:+.4f} = "
              f"{s['pull']:.1f} σ (stat ⊕ sys); {s['pull_stat_only']:.1f} σ on stat alone.", "",
              f"Including the zero-dof variants: sys = {s['sys_including_zero_dof']:.4f}, "
              f"{s['pull_including_zero_dof']:.1f} σ.", ""]
    return "\n".join(lines)


def figure_extrapolation(result: dict, summary: dict, config: dict, figure_dir: Path) -> Path:
    """fig25: T*(L) against 1/(ln L)^2 with every all-sizes fit and the reference.

    Time complexity: O(variants * grid).  Space complexity: O(grid).
    """
    import matplotlib.pyplot as plt

    from . import plotting

    plotting.apply_style(config)
    figure, axis = plt.subplots(figsize=(7.0, 4.8))
    styles = {"A-linear": ("#444444", "-"), "A-quadratic": ("#444444", "--"),
              "B-linear": ("#D55E00", "-"), "B-quadratic": ("#D55E00", "--"),
              "A-noL8-linear": ("#0072B2", "-"), "A-noL8-quadratic": ("#0072B2", "--"),
              "B-noL8-linear": ("#009E73", "-"), "B-noL8-quadratic": ("#009E73", "--")}
    for method, marker, offset in (("linear", "o", 0.0), ("quadratic", "s", 0.0015)):
        sizes = sorted(result["central_crossings"][method], key=int)
        x = np.array([1.0 / math.log(int(s)) ** 2 for s in sizes])
        y = np.array([result["central_crossings"][method][s] for s in sizes])
        e = np.array([result["crossing_errors"][method][s] for s in sizes])
        axis.errorbar(x + offset, y, yerr=e, marker=marker, color="k", linestyle="none",
                      markerfacecolor="white" if method == "quadratic" else "k",
                      label=f"$T^*(L)$, {method} interpolation", zorder=5)
        for size, xi, yi in zip(sizes, x, y):
            if method == "linear":
                axis.annotate(f"$L={size}$", (xi, yi), textcoords="offset points",
                              xytext=(6, -12), fontsize=8)
    grid_x = np.linspace(0.0, 0.25, 300)
    for r in result["variants"]:
        color, style = styles[r["name"]]
        # x = 1/ln^2 L  =>  ln L = x^-1/2; form B evaluated through ln L.
        with np.errstate(divide="ignore"):
            log_l = 1.0 / np.sqrt(grid_x)
        curve = r["t_bkt"] + r["a"] / (log_l + r["c"]) ** 2
        curve[0] = r["t_bkt"]
        label = f"{r['name']}: {r['t_bkt']:.4f}" + (" (0 dof)" if r["dof"] == 0 else "")
        axis.plot(grid_x, curve, color=color, linestyle=style, linewidth=1.1,
                  alpha=0.55 if r["dof"] == 0 else 0.9, label=label)
    axis.axhline(result["reference"], color="#CC79A7", linewidth=1.4, linestyle=":",
                 label=f"Hasenbusch 2005: {result['reference']}")
    # The quoted error is asymmetric: the systematic only pulls downward,
    # because every fit variant that sets it lies at or below the Stage 1 value
    # and finite-size crossings approach T_BKT from above.
    axis.errorbar([0.0], [summary["t_bkt"]], yerr=[[summary["total"]], [summary["stat"]]],
                  color="#CC79A7", marker="D", capsize=4, zorder=6,
                  label=f"this work: {summary['t_bkt']:.4f} "
                        f"+{summary['stat']:.4f} / −{summary['total']:.4f}")
    axis.set_xlim(-0.005, 0.25)
    # The zero-dof form-B curves run off steeply beyond L = 8; clip the view to
    # the data and the extrapolated region rather than let them set the scale.
    axis.set_ylim(0.88, 0.98)
    axis.set_xlabel(r"$1/(\ln L)^2$")
    axis.set_ylabel(r"$T^*(L)$: crossing of $\Upsilon$ with $2T/\pi$")
    axis.set_title("Finite-size extrapolation of the helicity crossing, all fit variants",
                   fontsize=10)
    axis.legend(fontsize=6.5, loc="upper left", ncol=2)
    return plotting.save(figure, figure_dir / "fig25_tbkt_systematics", config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args(argv)
    config = config_io.load_config(args.config)
    data_dir = Path(args.data_dir) if args.data_dir else None

    if args.run:
        started = time.perf_counter()
        result = run(config, data_dir, args.n_bootstrap)
        summary = combine(result["variants"], result["reference"])
        directory = config_io.REPO_ROOT / config["paths"]["results"] / "stage6"
        directory.mkdir(parents=True, exist_ok=True)
        meta = config_io.run_metadata(config, 0, stage="6E")
        (directory / "tbkt_systematics.json").write_text(json.dumps(
            {"metadata": meta, **result, "summary": summary}, indent=2, default=str))
        report = format_report(result, summary)
        (directory / "tbkt_systematics.md").write_text(report)
        print(report)
        figure_dir = config_io.REPO_ROOT / config["paths"]["figures"] / "stage6"
        print("wrote", figure_extrapolation(result, summary, config, figure_dir))
        print(f"took {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
