"""Stage 6 Part C: multivariate mutual information with the KSG estimator.

Stage 5 reported I(z; y) as the MAXIMUM over latent dimensions of a univariate
estimate, after subtracting per-temperature means from both sides of a
temperature-pooled sample.  That has two separate problems:

  * per-dimension: information spread across dimensions (the radius |z| of an
    orientation code) is invisible, so the number depends on how well each
    code's axes happen to line up with the target;
  * pooled residuals: removing the per-T MEAN does not remove the dependence
    on T.  The SPREAD of both the latent and the observable changes with T, so
    pooled residuals are still statistically dependent through temperature,
    and a mutual-information estimator sees that dependence.

This module replaces both.  It estimates I(z; y) between the FULL latent and a
scalar target with the Kraskov-Stogbauer-Grassberger estimator (algorithm 1),
separately inside each temperature bin, and averages over bins weighted by bin
size.  Inside one bin every configuration comes from the same ensemble, so no
residualisation is needed at all.

    python -m src.mutual_info --calibrate   # estimator bias at n = 300, d = 1..64
    python -m src.mutual_info --run         # every Part B model -> results/stage6/
    python -m src.mutual_info --summarise   # tables and figures

Reference: A. Kraskov, H. Stogbauer and P. Grassberger, Phys. Rev. E 69,
066138 (2004), eq. (8).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma

from . import config_io, dataset as data_module, hardware
from . import probes

K_VALUES = (3, 5, 10)
TARGETS = ("vortex_density", "magnetization", "energy_per_spin")
N_NULL = 5                     # within-bin shuffles per (model, target), at k = 5
NULL_K = 5
# Tie-breaking jitter, as a fraction of the target's within-bin s.d.  rho_v is
# a vortex COUNT divided by N, so many configurations share exactly the same
# value; KSG needs distinct points.  1e-6 s.d. is far below the 1/N spacing of
# the count, so it separates ties without moving any point across a gap.
JITTER = 1e-6


# ---------------------------------------------------------------------------
# The estimator
# ---------------------------------------------------------------------------

def ksg_mutual_info(x: np.ndarray, y: np.ndarray, k: int = 3) -> float:
    """KSG algorithm 1 estimate of I(X; Y) in nats.

        I = psi(k) + psi(n) - < psi(n_x + 1) + psi(n_y + 1) >

    For each point, eps_i is the max-norm distance to its k-th neighbour in
    the JOINT space; n_x (n_y) counts the other points strictly closer than
    eps_i in the x (y) marginal.  Using the same eps in both marginals is what
    makes the biases of the two marginal entropy estimates largely cancel,
    which is why KSG beats a sum of three separate entropy estimates.

    The caller standardises x and y: the max-norm compares coordinates
    directly, so their relative scale matters to the estimator (though not to
    the true MI).  The result can be slightly negative from sampling noise and
    is returned unclipped, so averages over bins stay unbiased.

    Time complexity: O(n log n) per tree query at low d, approaching O(n^2 d)
    at high d where the tree degenerates to brute force.  Space: O(n (d + k)).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(y, dtype=np.float64).reshape(len(x), -1)
    n = len(x)
    if n <= k:
        raise ValueError(f"need more than k = {k} points, got {n}")

    joint = np.hstack([x, y])
    distances, _ = cKDTree(joint).query(joint, k=k + 1, p=np.inf)
    eps = distances[:, k]                       # column 0 is the point itself
    # Strictly closer than eps: shrink the radius by one ulp.
    radius = np.nextafter(eps, 0.0)
    n_x = cKDTree(x).query_ball_point(x, r=radius, p=np.inf, return_length=True) - 1
    n_y = cKDTree(y).query_ball_point(y, r=radius, p=np.inf, return_length=True) - 1
    return float(digamma(k) + digamma(n) - np.mean(digamma(n_x + 1) + digamma(n_y + 1)))


def prepare_bin(z: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    """Standardise one temperature bin; return ``None`` if the target is constant.

    Zero-variance latent columns (collapsed VAE units) are dropped: they carry
    no information and would only add a constant coordinate.  A constant
    target (rho_v = 0 for every configuration in the coldest bins at small L)
    has zero entropy, so I(z; y) = 0 exactly and no estimate is needed.

    Time complexity: O(n d).  Space complexity: O(n d).
    """
    y = np.asarray(y, dtype=np.float64)
    if y.std() < 1e-12:
        return None
    z = np.asarray(z, dtype=np.float64)
    keep = z.std(axis=0) > 1e-12
    z = z[:, keep]
    if z.shape[1] == 0:
        return None
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    y = (y - y.mean()) / y.std()
    y = y + JITTER * rng.uniform(-1.0, 1.0, size=y.shape)
    return z, y


def within_temperature_mi(z: np.ndarray, y: np.ndarray, temperature: np.ndarray,
                          k_values=K_VALUES, n_null: int = 0, seed: int = 0) -> dict:
    """KSG I(z; y) inside each temperature bin, then the bin-size-weighted mean.

    Optionally also a permutation null: y shuffled WITHIN each bin, which keeps
    both marginals exactly and destroys only the dependence.  Its spread is the
    estimator's noise floor at this n and d.

    Returns {"per_bin": {k: array over bins}, "mean": {k: float},
    "null": array of n_null weighted means, "n_per_bin": array, "temperatures"}.

    Time complexity: O(T * (|k| + n_null) * cost of one KSG call).
    Space complexity: O(n d).
    """
    rng = np.random.default_rng(seed)
    grid = np.unique(temperature)
    counts = np.array([(temperature == t).sum() for t in grid])
    per_bin = {k: np.zeros(len(grid)) for k in k_values}
    null = np.zeros((n_null, len(grid)))
    for index, t in enumerate(grid):
        rows = temperature == t
        prepared = prepare_bin(z[rows], y[rows], rng)
        if prepared is None:
            continue                                  # MI is exactly zero
        z_bin, y_bin = prepared
        for k in k_values:
            per_bin[k][index] = ksg_mutual_info(z_bin, y_bin, k)
        for draw in range(n_null):
            null[draw, index] = ksg_mutual_info(z_bin, rng.permutation(y_bin), NULL_K)
    weights = counts / counts.sum()
    return {"per_bin": per_bin,
            "mean": {k: float(per_bin[k] @ weights) for k in k_values},
            "null": null @ weights if n_null else np.zeros(0),
            "n_per_bin": counts, "temperatures": grid}


# ---------------------------------------------------------------------------
# Reproducing the Stage 5 estimator, to explain where its numbers came from
# ---------------------------------------------------------------------------

def stage5_style_mi(z: np.ndarray, y: np.ndarray, temperature: np.ndarray,
                    pooled: bool, multivariate: bool, k: int = 3, seed: int = 0) -> float:
    """One cell of the 2x2 decomposition of the Stage 5 -> Stage 6 change.

    pooled=True       residualise both sides by per-T mean, pool all T (Stage 5)
    pooled=False      estimate inside each T bin and average (Stage 6)
    multivariate=False  max over dimensions of a univariate KSG (Stage 5)
    multivariate=True   KSG on the full z (Stage 6)

    The Stage 5 numbers came from sklearn on a 5000-row subsample with k = 3;
    this uses the same KSG estimator throughout so that the two factors can be
    separated cleanly from estimator differences.

    Time complexity: O(d * T * cost of one KSG call).  Space: O(n d).
    """
    from .analyze import residualise_by_temperature

    def estimate(z_part, y_part, temp_part):
        if pooled:
            rng = np.random.default_rng(seed)
            prepared = prepare_bin(residualise_by_temperature(z_part, temp_part),
                                   residualise_by_temperature(y_part, temp_part), rng)
            return 0.0 if prepared is None else ksg_mutual_info(*prepared, k)
        return within_temperature_mi(z_part, y_part, temp_part, (k,), seed=seed)["mean"][k]

    if multivariate:
        return estimate(z, y, temperature)
    live = [d for d in range(z.shape[1]) if z[:, d].std() > 1e-12]
    return max(estimate(z[:, [d]], y, temperature) for d in live)


# ---------------------------------------------------------------------------
# Calibration: how biased is KSG at n = 300 as d grows?
# ---------------------------------------------------------------------------

def calibrate(dims=(1, 4, 8, 16, 32, 64), true_mi=(0.05, 0.2), n: int = 300,
              repeats: int = 20, k_values=K_VALUES, seed: int = 0) -> list[dict]:
    """KSG on a Gaussian with known MI, embedded in d dimensions.

    z = [x, noise_1 .. noise_{d-1}], with corr(x, y) = rho set so that
    -1/2 ln(1 - rho^2) equals the requested MI; the noise columns carry no
    information.  Two embeddings: AXIS (as written) and ROTATED (a random
    orthogonal mix of all d columns, so the information is spread over every
    dimension, as in an isotropic VAE code).  The max-norm is not rotation
    invariant, so the two can differ.  n = 300 matches one test-split bin.

    Time complexity: O(|dims| * |mi| * repeats * |k| * n^2 d).  Space: O(n d).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for mi in true_mi:
        rho = np.sqrt(1.0 - np.exp(-2.0 * mi))
        for d in dims:
            for embedding in ("axis", "rotated"):
                if embedding == "rotated" and d == 1:
                    continue
                estimates = {k: [] for k in k_values}
                for _ in range(repeats):
                    x = rng.normal(size=n)
                    y = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n)
                    z = np.column_stack([x, rng.normal(size=(n, d - 1))])
                    if embedding == "rotated":
                        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
                        z = z @ q
                    z = (z - z.mean(0)) / z.std(0)
                    yy = (y - y.mean()) / y.std()
                    for k in k_values:
                        estimates[k].append(ksg_mutual_info(z, yy, k))
                rows.append({"true_mi": mi, "d": d, "embedding": embedding, "n": n,
                             **{f"k{k}_mean": float(np.mean(v)) for k, v in estimates.items()},
                             **{f"k{k}_sd": float(np.std(v)) for k, v in estimates.items()}})
    return rows


# ---------------------------------------------------------------------------
# Driving the run over the Part B models
# ---------------------------------------------------------------------------

def run_model(config: dict, row: dict, device, data_dir=None, results_dir=None) -> dict:
    """Within-T KSG for one trained model, all three targets, on the TEST split.

    Time complexity: O(T * targets * (|k| + N_NULL) * KSG).  Space: O(n d).
    """
    full = data_module.XYDataset(config, row["size"], None, data_dir)
    latent, split_codes = probes.extract_latents(config, row, device, data_dir, results_dir)
    test = split_codes == data_module.SPLIT_CODES["test"]
    labels = full.labels[full.indices][test]
    temperature = labels[:, data_module.LABEL_COLUMNS.index("temperature")]
    z = latent[test].astype(np.float64)
    seed = config_io.derive_seed(config["seeds"]["mc_master"], "stage6_ksg", row["size"],
                                 row["kind"], row["beta_kl"], row["latent_dim"],
                                 row["seed"]) % (2**31)
    out = {"model": row, "seed_used": seed, "targets": {}}
    for name in TARGETS:
        y = labels[:, data_module.LABEL_COLUMNS.index(name)]
        result = within_temperature_mi(z, y, temperature, n_null=N_NULL, seed=seed)
        out["targets"][name] = {
            "mean": {str(k): v for k, v in result["mean"].items()},
            "per_bin": {str(k): v.tolist() for k, v in result["per_bin"].items()},
            "null": result["null"].tolist()}
    out["n_per_bin"] = result["n_per_bin"].tolist()
    out["temperatures"] = result["temperatures"].tolist()
    return out


def decomposition(config: dict, device, data_dir=None, results_dir=None) -> list[dict]:
    """The 2x2 (pooled vs binned) x (per-dim max vs full z) table, L = 32, ld 4.

    Run for PCA and AE seed 0 -- the pair behind the Stage 5 "0.172 vs 0.029".

    Time complexity: O(4 * d * T * KSG).  Space complexity: O(n d).
    """
    rows = []
    for kind in ("pca", "ae"):
        row = {"size": 32, "kind": kind, "beta_kl": 0.0,
               "latent_dim": int(config["models"]["latent_dim"]), "seed": 0}
        full = data_module.XYDataset(config, 32, None, data_dir)
        latent, split_codes = probes.extract_latents(config, row, device, data_dir, results_dir)
        test = split_codes == data_module.SPLIT_CODES["test"]
        labels = full.labels[full.indices][test]
        temperature = labels[:, data_module.LABEL_COLUMNS.index("temperature")]
        y = labels[:, data_module.LABEL_COLUMNS.index("vortex_density")]
        z = latent[test].astype(np.float64)
        for pooled in (True, False):
            for multivariate in (False, True):
                rows.append({"kind": kind, "pooled_residuals": pooled,
                             "multivariate": multivariate,
                             "mi": stage5_style_mi(z, y, temperature, pooled, multivariate)})
    return rows


def summarise(config: dict, results_dir=None) -> dict:
    """Seed mean +- s.d. per (L, model, target, k), with the null floor.

    Time complexity: O(models).  Space complexity: O(models).
    """
    directory = probes.output_dir(config, results_dir) / "ksg"
    groups: dict[tuple, list[dict]] = {}
    for row in probes.model_list(config):
        path = directory / f"L{row['size']:02d}" / f"{probes.model_name(row)}_seed{row['seed']}.json"
        if path.exists():
            groups.setdefault((row["size"], probes.model_name(row)), []).append(
                json.loads(path.read_text()))
    cells = []
    for (size, name), members in groups.items():
        model = members[0]["model"]
        for target in TARGETS:
            entry = {"size": size, "model": name, "kind": model["kind"],
                     "beta_kl": model["beta_kl"], "latent_dim": model["latent_dim"],
                     "target": target, "n_seeds": len(members),
                     "n_per_bin": members[0]["n_per_bin"]}
            for k in K_VALUES:
                values = [m["targets"][target]["mean"][str(k)] for m in members]
                entry[f"k{k}_mean"] = float(np.mean(values))
                entry[f"k{k}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            null = np.concatenate([m["targets"][target]["null"] for m in members])
            entry["null_mean"] = float(null.mean())
            entry["null_sd"] = float(null.std(ddof=1))
            entry["k_spread"] = float(max(entry[f"k{k}_mean"] for k in K_VALUES)
                                      - min(entry[f"k{k}_mean"] for k in K_VALUES))
            cells.append(entry)
    return {"cells": cells}


def format_tables(summary: dict, decomposition_rows: list[dict] | None,
                  calibration_rows: list[dict] | None) -> str:
    """Markdown report tables.  Time and space: O(cells)."""
    lines = ["# Stage 6 Part C — within-temperature KSG mutual information", "",
             "I(z; y | T) in nats: KSG (algorithm 1, max-norm) on the full standardised "
             "latent, estimated inside each temperature bin of the TEST split "
             "(n = 300 per bin, 32 bins) and averaged with bin-size weights. "
             "Seed mean ± s.d. Null: y shuffled within bins (k = 5), mean ± s.d. over "
             f"{N_NULL} shuffles × seeds.", ""]
    cells = summary["cells"]
    for size in sorted({c["size"] for c in cells}):
        lines += [f"## L = {size}", "",
                  "| model | target | k=3 | k=5 | k=10 | k spread | null (k=5) |",
                  "|---|---|---|---|---|---|---|"]
        for c in (c for c in cells if c["size"] == size):
            def fmt(k):
                sd = c[f"k{k}_sd"]
                return f"{c[f'k{k}_mean']:.3f}" + (f" ± {sd:.3f}" if sd is not None else "")
            flag = " ⚠" if c["latent_dim"] >= 16 else (" †" if c["latent_dim"] == 8 else "")
            lines.append(f"| {c['model']}{flag} | {c['target']} | {fmt(3)} | {fmt(5)} | "
                         f"{fmt(10)} | {c['k_spread']:.3f} | "
                         f"{c['null_mean']:.3f} ± {c['null_sd']:.3f} |")
        lines.append("")
    lines += ["⚠ latent_dim ≥ 16: KSG at n = 300 per bin recovers only ~5-30% of a known "
              "MI at these dimensions (calibration table below), and the |m| reference "
              "collapses here even though Part B's MLP recovers |m| better than at "
              "latent_dim 4. Not interpretable, even as a ranking. "
              "(The brief asked for the flag at 32 and 64; the calibration extends it to 16.)",
              "† latent_dim 8: biased low by roughly half at this n.", ""]
    if decomposition_rows:
        lines += ["## Where the Stage 5 'PCA 0.172 vs AE 0.029' came from (L = 32, ld 4, "
                  "seed 0, target ρ_v, KSG k = 3)", "",
                  "| model | pooled residuals, per-dim max (Stage 5) | pooled, full z | "
                  "within-T bins, per-dim max | within-T bins, full z (Stage 6) |",
                  "|---|---|---|---|---|"]
        for kind in ("pca", "ae"):
            get = {(r["pooled_residuals"], r["multivariate"]): r["mi"]
                   for r in decomposition_rows if r["kind"] == kind}
            lines.append(f"| {kind} | {get[(True, False)]:.3f} | {get[(True, True)]:.3f} | "
                         f"{get[(False, False)]:.3f} | {get[(False, True)]:.3f} |")
        lines.append("")
    if calibration_rows:
        lines += ["## Calibration: KSG on a Gaussian with known MI, n = 300", "",
                  "| true MI | d | embedding | k=3 | k=5 | k=10 |", "|---|---|---|---|---|---|"]
        for r in calibration_rows:
            lines.append(f"| {r['true_mi']} | {r['d']} | {r['embedding']} | "
                         + " | ".join(f"{r[f'k{k}_mean']:.3f} ± {r[f'k{k}_sd']:.3f}"
                                      for k in K_VALUES) + " |")
        lines.append("")
    return "\n".join(lines)


def figure_per_temperature(config: dict, figure_dir: Path, results_dir=None,
                           size: int = 32) -> Path:
    """fig23: I(z; y | T) against T for PCA, AE and beta-VAE (ld 4), k = 5.

    Time complexity: O(models * T).  Space complexity: O(T).
    """
    import matplotlib.pyplot as plt

    from . import plotting

    plotting.apply_style(config)
    directory = probes.output_dir(config, results_dir) / "ksg" / f"L{size:02d}"
    styles = {"pca_ld4": ("PCA", "#444444"), "ae_ld4": ("AE", "#0072B2"),
              "vae_betakl1_ld4": ("β-VAE β_KL=1", "#D55E00"),
              "vae_betakl100_ld4": ("β-VAE β_KL=100", "#009E73")}
    titles = {"vortex_density": r"$I(z;\rho_v\,|\,T)$",
              "magnetization": r"$I(z;|m|\,|\,T)$",
              "energy_per_spin": r"$I(z;e\,|\,T)$"}
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, target in zip(axes, TARGETS):
        for name, (label, color) in styles.items():
            files = sorted(directory.glob(f"{name}_seed*.json"))
            if not files:
                continue
            records = [json.loads(f.read_text()) for f in files]
            grid = np.array(records[0]["temperatures"])
            curves = np.array([r["targets"][target]["per_bin"][str(NULL_K)] for r in records])
            axis.errorbar(grid, curves.mean(0),
                          yerr=curves.std(0, ddof=1) if len(curves) > 1 else None,
                          color=color, marker="o", markersize=3, label=label)
        axis.axhline(0.0, color="0.3", linewidth=0.8)
        plotting.mark_t_bkt(axis, config["project"]["t_bkt_reference"], label=target == TARGETS[0])
        axis.set_xlabel("$T$")
        axis.set_title(titles[target])
    axes[0].set_ylabel("KSG MI per bin (nats), $k=5$")
    axes[0].legend(fontsize=8)
    figure.suptitle(f"Within-temperature mutual information, full latent, $L={size}$ "
                    "(test split, n = 300 per bin; bars: s.d. over seeds)", fontsize=10)
    figure.tight_layout()
    return plotting.save(figure, figure_dir / f"fig23_ksg_per_temperature_L{size:02d}", config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--summarise", action="store_true")
    args = parser.parse_args(argv)

    config = config_io.load_config(args.config)
    import torch
    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None
    directory = probes.output_dir(config, results_dir)
    meta = config_io.run_metadata(config, 0, stage="6C")

    if args.calibrate:
        started = time.perf_counter()
        rows = calibrate()
        (directory / "ksg_calibration.json").parent.mkdir(parents=True, exist_ok=True)
        (directory / "ksg_calibration.json").write_text(
            json.dumps({"metadata": meta, "rows": rows}, indent=2, default=str))
        print(format_tables({"cells": []}, None, rows))
        print(f"calibration took {time.perf_counter() - started:.0f}s")

    if args.run:
        rows = probes.model_list(config)
        started = time.perf_counter()
        for index, row in enumerate(rows, start=1):
            t0 = time.perf_counter()
            result = run_model(config, row, device, data_dir, results_dir)
            path = (directory / "ksg" / f"L{row['size']:02d}"
                    / f"{probes.model_name(row)}_seed{row['seed']}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"metadata": config_io.run_metadata(
                config, row["seed"], stage="6C"), **result}, indent=2, default=str))
            means = result["targets"]
            print(f"[{index:2d}/{len(rows)}] L={row['size']} {probes.model_name(row):<18} "
                  f"seed={row['seed']}  I(z;rho_v|T) k=3/5/10 = "
                  + "/".join(f"{means['vortex_density']['mean'][str(k)]:.3f}" for k in K_VALUES)
                  + f"  |m| k5={means['magnetization']['mean']['5']:.3f}"
                  + f"  e k5={means['energy_per_spin']['mean']['5']:.3f}"
                  + f"  {time.perf_counter() - t0:.1f}s", flush=True)
        decomposition_rows = decomposition(config, device, data_dir, results_dir)
        (directory / "ksg_decomposition.json").write_text(
            json.dumps({"metadata": meta, "rows": decomposition_rows}, indent=2, default=str))
        print(f"total {(time.perf_counter() - started) / 60:.1f} min")

    if args.summarise:
        summary = summarise(config, results_dir)
        (directory / "ksg_summary.json").write_text(
            json.dumps({"metadata": meta, **summary}, indent=2, default=str))
        decomposition_path = directory / "ksg_decomposition.json"
        calibration_path = directory / "ksg_calibration.json"
        tables = format_tables(
            summary,
            json.loads(decomposition_path.read_text())["rows"] if decomposition_path.exists() else None,
            json.loads(calibration_path.read_text())["rows"] if calibration_path.exists() else None)
        (directory / "ksg_tables.md").write_text(tables)
        print(tables)
        figure_dir = config_io.REPO_ROOT / config["paths"]["figures"] / "stage6"
        for size in (16, 32):
            print("wrote", figure_per_temperature(config, figure_dir, results_dir, size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
