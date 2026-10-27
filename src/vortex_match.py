"""Stage 6 Part D: are recovered vortices in the right PLACES?

The density slope asks whether a reconstruction has the right NUMBER of
vortices.  At latent_dim 32-64 it comes back to 0.2-0.34, so the question
becomes whether those vortices sit where the original's did, or are just the
right count scattered anywhere.  This runs ``observables.match_vortices`` (a
match is a same-sign defect within one plaquette, Chebyshev, periodic) on the
full L = 16 test split for the latent_dim 32 and 64 models.

Precision and recall need a chance level to mean anything: above T_BKT the
vortex density is high enough that a 3x3 neighbourhood often contains a
same-sign defect by accident.  So every number is reported beside a SHUFFLED
baseline -- each reconstruction scored against the original of a different
configuration at the same temperature, which keeps both densities exactly and
destroys only the spatial correspondence.

    python -m src.vortex_match --run
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import config_io, dataset as data_module, hardware, observables as ob
from . import probes

SIZE = 16
LATENT_DIMS = (32, 64)


def f1_score(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall; NaN if either is undefined.

    Time complexity: O(1).  Space complexity: O(1).
    """
    if not (np.isfinite(precision) and np.isfinite(recall)):
        return float("nan")
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def shuffled_partners(temperature: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each row, the index of a DIFFERENT row at the same temperature.

    A cyclic shift by a random non-zero offset within each temperature group
    guarantees nobody is paired with themselves.

    Time complexity: O(n).  Space complexity: O(n).
    """
    partner = np.empty(len(temperature), dtype=np.int64)
    for t in np.unique(temperature):
        rows = np.flatnonzero(temperature == t)
        if len(rows) < 2:
            raise ValueError(f"temperature {t} has fewer than two rows to shuffle")
        shift = int(rng.integers(1, len(rows)))
        partner[rows] = np.roll(rows, shift)
    return partner


def match_statistics(original: np.ndarray, reconstructed: np.ndarray,
                     rows: np.ndarray | None = None) -> dict:
    """Precision, recall and F1 pooled over ``rows`` (all rows if None).

    Pooled means total matched / total defects over the whole set, the same
    convention as :func:`observables.match_vortices`, so configurations with
    many defects weigh more -- which is the right weighting for "what fraction
    of vortices are recovered".

    Time complexity: O(n * N).  Space complexity: O(n * N).
    """
    if rows is not None:
        original, reconstructed = original[rows], reconstructed[rows]
    result = ob.match_vortices(original, reconstructed)
    result["f1"] = f1_score(result["precision"], result["recall"])
    # The matching is reachability, so one reconstructed defect can recover two
    # adjacent originals.  A strict one-to-one pairing can use each matched
    # reconstruction AND each matched original at most once, so its recall is
    # bounded by min(matched originals, matched reconstructions) / originals.
    if result["n_original"] > 0 and result["n_reconstructed"] > 0:
        matched_reconstructed = result["precision"] * result["n_reconstructed"]
        result["recall_one_to_one_bound"] = min(
            result["recall"], matched_reconstructed / result["n_original"])
    else:
        result["recall_one_to_one_bound"] = float("nan")
    return result


def run(config: dict, data_dir=None, results_dir=None, seed: int = 0) -> dict:
    """Every Part D model on the full L = 16 test split, with the shuffled baseline.

    Time complexity: O(models * n * N * C).  Space complexity: O(n * N).
    """
    import torch

    from . import analyze

    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    test_set = data_module.XYDataset(config, SIZE, "test", data_dir)
    theta = test_set.angles().astype(np.float64)
    temperature = test_set.label("temperature")
    t_bkt = config["project"]["t_bkt_reference"]
    regimes = {"all": None, "below_T_BKT": np.flatnonzero(temperature < t_bkt),
               "above_T_BKT": np.flatnonzero(temperature >= t_bkt)}
    rng = config_io.rng_for(config["seeds"]["mc_master"], "stage6_vortex_match", seed)
    partner = shuffled_partners(temperature, rng)
    rho_original = ob.vortex_density(theta)

    rows = []
    for latent_dim in LATENT_DIMS:
        for kind, beta_kl in (("pca", 0.0), ("ae", 0.0), ("vae", 1.0)):
            for model_seed in (config["seeds"]["model"][:1] if kind == "pca"
                               else config["seeds"]["model"]):
                started = time.perf_counter()
                model = analyze.load_trained(kind, SIZE, beta_kl, model_seed, config,
                                             device, results_dir, latent_dim)
                _, reconstructed = analyze.encode_and_reconstruct(model, kind, theta, device)
                reconstructed = reconstructed.astype(np.float64)
                record = {"latent_dim": latent_dim, "kind": kind, "beta_kl": beta_kl,
                          "seed": model_seed,
                          **{f"density_{k}": v for k, v in analyze.vortex_preservation(
                              rho_original, ob.vortex_density(reconstructed)).items()}}
                for regime, subset in regimes.items():
                    record[regime] = match_statistics(theta, reconstructed, subset)
                    shuffled_original = theta[partner]
                    record[regime + "_shuffled"] = match_statistics(
                        shuffled_original, reconstructed, subset)
                record["seconds"] = time.perf_counter() - started
                rows.append(record)
                print(f"ld={latent_dim} {kind:<3} seed={model_seed}  slope="
                      f"{record['density_slope']:.3f}  P/R/F1 = "
                      f"{record['all']['precision']:.3f}/{record['all']['recall']:.3f}/"
                      f"{record['all']['f1']:.3f}  shuffled P/R = "
                      f"{record['all_shuffled']['precision']:.3f}/"
                      f"{record['all_shuffled']['recall']:.3f}  "
                      f"{record['seconds']:.1f}s", flush=True)
    return {"size": SIZE, "n_test": int(len(theta)), "rows": rows,
            "partner_seed": seed, "t_bkt_split": t_bkt}


def summarise(result: dict) -> str:
    """Markdown table, seed mean ± s.d.  Time and space: O(rows)."""
    lines = [f"# Stage 6 Part D — location-matched vortices, L = {result['size']}", "",
             f"Full test split (n = {result['n_test']}). Match: same-sign defect within one "
             "plaquette (Chebyshev, periodic). Shuffled: each reconstruction scored against "
             "the original of a different configuration at the same T (chance level). "
             "Seed mean ± s.d.; PCA is one deterministic run.", ""]
    for regime in ("all", "below_T_BKT", "above_T_BKT"):
        lines += [f"## {regime}", "",
                  "| latent_dim | model | density slope | precision | recall | F1 | "
                  "recall, one-to-one bound | "
                  "shuffled precision | shuffled recall | shuffled F1 | "
                  "originals / reconstructed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        groups: dict[tuple, list[dict]] = {}
        for row in result["rows"]:
            groups.setdefault((row["latent_dim"], row["kind"]), []).append(row)
        for (latent_dim, kind), members in groups.items():
            def fmt(values):
                values = np.asarray(values, dtype=float)
                if len(values) == 1:
                    return f"{values[0]:.3f}"
                return f"{np.nanmean(values):.3f} ± {np.nanstd(values, ddof=1):.3f}"
            name = {"pca": "PCA", "ae": "AE", "vae": "β-VAE β_KL=1"}[kind]
            lines.append(
                f"| {latent_dim} | {name} | {fmt([m['density_slope'] for m in members])} | "
                + " | ".join(fmt([m[regime][key] for m in members])
                             for key in ("precision", "recall", "f1",
                                         "recall_one_to_one_bound"))
                + " | "
                + " | ".join(fmt([m[regime + '_shuffled'][key] for m in members])
                             for key in ("precision", "recall", "f1"))
                + f" | {np.mean([m[regime]['n_original'] for m in members]):.0f} / "
                  f"{np.mean([m[regime]['n_reconstructed'] for m in members]):.0f} |")
        lines.append("")
    return "\n".join(lines)


def pick_example(theta: np.ndarray, temperature: np.ndarray, target: float = 1.10) -> int:
    """The test configuration shown in the figure, chosen by a fixed rule.

    The temperature bin nearest ``target`` (just above T_BKT, where pairs are
    unbinding), and within it the configuration with the MEDIAN original
    defect count -- chosen without looking at any reconstruction, so the
    example cannot be cherry-picked for a flattering match.

    Time complexity: O(n * N).  Space complexity: O(n * N).
    """
    bin_t = temperature[np.argmin(np.abs(temperature - target))]
    rows = np.flatnonzero(np.isclose(temperature, bin_t))
    counts = np.abs(ob.vortex_field(theta[rows])).sum(axis=(1, 2))
    return int(rows[np.argsort(counts, kind="stable")[len(rows) // 2]])


def figure_matched_vortices(config: dict, figure_dir: Path, data_dir=None,
                            results_dir=None, latent_dim: int = 64) -> Path:
    """fig24: one original beside its AE and β-VAE reconstructions at latent_dim 64.

    Filled markers are matched defects, crosses are unmatched ones (missed in
    the original panel, spurious in the reconstruction panels); red is a vortex
    (+1) and blue an antivortex (-1).  Seed 0 of each model.

    Time complexity: O(N).  Space complexity: O(N).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import torch

    from . import analyze, plotting

    plotting.apply_style(config)
    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    test_set = data_module.XYDataset(config, SIZE, "test", data_dir)
    temperature = test_set.label("temperature")
    theta_all = test_set.angles().astype(np.float64)
    pick = pick_example(theta_all, temperature)
    original = theta_all[pick:pick + 1]

    seed = config["seeds"]["model"][0]
    reconstructions = {}
    for kind, beta_kl, label in (("ae", 0.0, "AE"), ("vae", 1.0, r"β-VAE $\beta_{\rm KL}=1$")):
        model = analyze.load_trained(kind, SIZE, beta_kl, seed, config, device,
                                     results_dir, latent_dim)
        reconstructions[label] = analyze.encode_and_reconstruct(
            model, kind, original, device)[1].astype(np.float64)

    figure, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), constrained_layout=True)
    panels = [("original", original)] + list(reconstructions.items())
    w_original = ob.vortex_field(original)[0]
    for axis, (label, field) in zip(axes, panels):
        windings = ob.vortex_field(field)[0]
        if label == "original":
            # A defect in the original counts as matched if EITHER reconstruction finds it;
            # the per-model status is shown in the reconstruction panels.
            matched = np.zeros_like(w_original, dtype=bool)
            for other in reconstructions.values():
                matched |= ob.vortex_match_masks(original, other)[0][0]
            stats_text = (f"{int(np.abs(windings).sum())} defects "
                          "(filled: recovered by AE or β-VAE)")
        else:
            original_matched, matched = (mask[0] for mask in ob.vortex_match_masks(original, field))
            n_rec = int(np.abs(windings).sum())
            stats_text = (f"{n_rec} defects: {int(matched.sum())} matched, "
                          f"{n_rec - int(matched.sum())} spurious; "
                          f"{int(original_matched.sum())}/{int(np.abs(w_original).sum())} "
                          "originals recovered")
        rows_grid, cols_grid = np.mgrid[0:SIZE, 0:SIZE]
        axis.quiver(cols_grid, rows_grid, np.cos(field[0]), np.sin(field[0]),
                    np.mod(field[0], 2 * math.pi), cmap="twilight", clim=(0, 2 * math.pi),
                    pivot="mid", scale=SIZE * 1.5, width=0.005, headwidth=3, alpha=0.8)
        for charge, colour in ((1, "#D62728"), (-1, "#1F77B4")):
            for is_matched in (True, False):
                found = np.argwhere((windings == charge) & (matched == is_matched))
                if not found.size:
                    continue
                if is_matched:
                    axis.scatter(found[:, 1] + 0.5, found[:, 0] + 0.5, s=80, color=colour,
                                 edgecolors="k", linewidths=0.6, marker="o", zorder=4)
                else:
                    axis.scatter(found[:, 1] + 0.5, found[:, 0] + 0.5, s=80, color=colour,
                                 linewidths=2.0, marker="x", zorder=4)
        axis.set_title(f"{label}\n{stats_text}", fontsize=9)
        axis.set_xlim(-1, SIZE); axis.set_ylim(-1, SIZE)
        axis.set_aspect("equal"); axis.set_xticks([]); axis.set_yticks([]); axis.grid(False)

    legend = [Line2D([], [], marker="o", color="#D62728", markeredgecolor="k", linestyle="none",
                     label="vortex, matched"),
              Line2D([], [], marker="x", color="#D62728", linestyle="none", markeredgewidth=2,
                     label="vortex, unmatched"),
              Line2D([], [], marker="o", color="#1F77B4", markeredgecolor="k", linestyle="none",
                     label="antivortex, matched"),
              Line2D([], [], marker="x", color="#1F77B4", linestyle="none", markeredgewidth=2,
                     label="antivortex, unmatched")]
    figure.legend(handles=legend, loc="lower center", ncol=4, fontsize=8,
                  bbox_to_anchor=(0.5, -0.06))
    figure.suptitle(f"Location-matched vortices, $L={SIZE}$, latent_dim {latent_dim}, seed {seed}: "
                    f"test configuration at $T={temperature[pick]:.2f}$ "
                    "(median defect count in its bin, chosen before reconstruction)", fontsize=10)
    return plotting.save(figure, figure_dir / f"fig24_matched_vortices_L{SIZE:02d}_ld{latent_dim}",
                         config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--figure", action="store_true")
    args = parser.parse_args(argv)

    config = config_io.load_config(args.config)
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None
    directory = probes.output_dir(config, results_dir)
    directory.mkdir(parents=True, exist_ok=True)

    if args.run:
        result = run(config, data_dir, results_dir)
        meta = config_io.run_metadata(config, result["partner_seed"], stage="6D")
        (directory / "vortex_match.json").write_text(
            json.dumps({"metadata": meta, **result}, indent=2, default=str))
        tables = summarise(result)
        (directory / "vortex_match_tables.md").write_text(tables)
        print(tables)
    if args.figure:
        figure_dir = config_io.REPO_ROOT / config["paths"]["figures"] / "stage6"
        print("wrote", figure_matched_vortices(config, figure_dir, data_dir, results_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
