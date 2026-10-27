"""Stage 6 Part B3: does z add anything beyond energy AND the global modes?

Part B2 found that z improves the prediction of the within-temperature vortex
count once the energy is known -- but only nonlinearly, with a suppressor
signature, and partly reproduced by |m| alone.  The open question is whether
z holds vortex information, or holds GLOBAL modes that let a flexible probe
split the energy into vortex and non-vortex parts.  This module conditions on
those global modes explicitly:

    C = [ energy residual, |m| residual, P(k) at the 3 lowest k-shells ]
    Delta R^2 = R^2(rho_v | [z, C]) - R^2(rho_v | C)

P(k) is the spin power spectrum at wavevector k,

    P(k) = sum_a |s_a(k)|^2 = ( |psi(k)|^2 + |psi(-k)|^2 ) / 2,
    psi(k) = (1/N) sum_r exp(i theta_r) exp(-i k.r),

for the real two-component spin field s = (cos theta, sin theta).  It is
invariant under global spin rotation (theta -> theta + c multiplies psi by a
phase) and under lattice translation, as every target here is.  k = 0 gives
|m|^2.  The three shells are k L / 2pi in {(1,0),(0,1)}, {(1,1),(1,-1)} and
{(2,0),(0,2)}: six features, fixed before the run.  All covariates are
residualised within temperature against train-split means, like the targets.

    python -m src.global_control --estimate
    python -m src.global_control --run
    python -m src.global_control --summarise
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import config_io, dataset as data_module, hardware
from . import energy_control as ec
from . import probes

# (row, col) wave-number pairs in units of 2 pi / L; the partner -k is added
# inside low_k_power.  Order: shell 1, shell 2, shell 3.
LOW_K = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0))


def low_k_power(theta: np.ndarray, modes=LOW_K) -> np.ndarray:
    """Rotation- and translation-invariant spin power at the lowest wavevectors.

    Returns shape (n, len(modes)).  For a uniform field every k != 0 entry is
    0; for a plane wave theta = 2 pi q.r / L the power sits entirely at the
    pair {+q, -q} (see the tests).

    Time complexity: O(n N log N) for the FFTs.  Space complexity: O(n N).
    """
    theta = np.asarray(theta, dtype=np.float64)
    n_sites = theta.shape[-1] * theta.shape[-2]
    psi = np.fft.fft2(np.exp(1j * theta), axes=(-2, -1)) / n_sites
    power = np.abs(psi) ** 2
    out = np.empty((theta.shape[0], len(modes)))
    for column, (row, col) in enumerate(modes):
        # numpy's FFT index wraps, so -k is simply (-row, -col) mod L.
        out[:, column] = 0.5 * (power[:, row, col] + power[:, -row, -col])
    return out


def fourier_cache_path(config: dict, size: int, data_dir: Path | None = None) -> Path:
    base = Path(data_dir or config_io.REPO_ROOT / config["paths"]["data"])
    return base / "stage6_fourier" / f"L{size:02d}_low_k_power.npy"


def size_low_k_power(config: dict, size: int, data_dir: Path | None = None) -> np.ndarray:
    """Low-k power for every split-assigned configuration of one size, cached.

    Time complexity: O(n N log N).  Space complexity: O(n * modes).
    """
    cache = fourier_cache_path(config, size, data_dir)
    if cache.exists():
        return np.load(cache)
    full = data_module.XYDataset(config, size, None, data_dir)
    chunks = [low_k_power(np.asarray(full.theta[full.indices[start:start + 8192]]))
              for start in range(0, len(full), 8192)]
    out = np.concatenate(chunks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def global_covariates(config: dict, size: int, shared: dict,
                      data_dir: Path | None = None) -> np.ndarray:
    """[energy resid, |m| resid, 6 low-k powers resid], train-mean residualised.

    Time complexity: O(n * (modes + T)).  Space complexity: O(n * modes).
    """
    is_train = shared["split"] == data_module.SPLIT_CODES["train"]
    power = size_low_k_power(config, size, data_dir)
    power_resid = np.column_stack([
        probes.residualise_with_train_means(power[:, j], shared["temperature"], is_train)
        for j in range(power.shape[1])])
    return np.column_stack([shared["targets"]["energy_resid"],
                            shared["targets"]["abs_m_resid"], power_resid])


def run_model(config: dict, row: dict, device, shared: dict, covariates: np.ndarray,
              data_dir=None, results_dir=None) -> dict:
    """Delta R^2 of z over the global covariate set, for one trained model.

    Time complexity: two Part B probe runs.  Space complexity: O(n * d^2).
    """
    latent, split_codes = probes.extract_latents(config, row, device, data_dir, results_dir)
    masks = {s: split_codes == data_module.SPLIT_CODES[s] for s in ("train", "val", "test")}
    z = {s: latent[m] for s, m in masks.items()}
    target = {s: shared["targets"]["rho_v_resid"][m] for s, m in masks.items()}
    covariate = {s: covariates[m] for s, m in masks.items()}
    seed = config_io.derive_seed(config["seeds"]["mc_master"], "stage6_global_control",
                                 row["size"], row["kind"], row["beta_kl"],
                                 row["latent_dim"], row["seed"]) % (2**31)
    predictions = ec.delta_r2_predictions(z, covariate, target, seed)
    arrays, scores = {}, {}
    for probe, pair in predictions.items():
        for key, prediction in pair.items():
            arrays[f"rho_v_resid__{probe}__{key}"] = prediction.astype(np.float32)
        scores[probe] = {"alone": probes.r2_score(target["test"], pair["alone"]),
                         "with_z": probes.r2_score(target["test"], pair["with_z"])}
    path = (probes.output_dir(config, results_dir) / "global_control" / f"L{row['size']:02d}"
            / f"{probes.model_name(row)}_seed{row['seed']}.npz")
    config_io.save_npz(path, config, row["seed"], arrays, stage="6B3", model=row,
                       probe_seed=seed, scores=scores, covariates=[
                           "energy_resid", "abs_m_resid",
                           *[f"P{mode}" for mode in LOW_K]])
    return scores


def summarise(config: dict, data_dir=None, results_dir=None, seed: int = 0) -> dict:
    """Seed mean +- s.d. and paired-bootstrap CI of Delta R^2, as in Part B2.

    Time complexity: O(cells * n_resamples * n).  Space: O(n_resamples * n).
    """
    groups: dict[tuple, list[dict]] = {}
    for row in probes.model_list(config):
        groups.setdefault((row["size"], probes.model_name(row)), []).append(row)
    cells = []
    for size in sorted({key[0] for key in groups}):
        shared = probes.size_targets(config, size, data_dir)
        test = shared["split"] == data_module.SPLIT_CODES["test"]
        rng = config_io.rng_for(config["seeds"]["mc_master"], "stage6_bootstrap", size, seed)
        resamples = probes.block_bootstrap_indices(shared["temperature"][test],
                                                   probes.BOOTSTRAP_BLOCK,
                                                   probes.BOOTSTRAP_RESAMPLES, rng)
        y = shared["targets"]["rho_v_resid"][test]
        for (group_size, name), members in groups.items():
            if group_size != size:
                continue
            loaded = [config_io.load_npz(path)[0] for path in (
                probes.output_dir(config, results_dir) / "global_control" / f"L{size:02d}"
                / f"{name}_seed{row['seed']}.npz" for row in members) if path.exists()]
            if not loaded:
                continue
            for probe in probes.PROBES:
                alone = np.stack([a[f"rho_v_resid__{probe}__alone"] for a in loaded]
                                 ).astype(np.float64)
                with_z = np.stack([a[f"rho_v_resid__{probe}__with_z"] for a in loaded]
                                  ).astype(np.float64)
                r2_alone = [probes.r2_score(y, p) for p in alone]
                r2_with = [probes.r2_score(y, p) for p in with_z]
                deltas = np.array(r2_with) - np.array(r2_alone)
                low, high = np.percentile(ec.bootstrap_delta(y, alone, with_z, resamples),
                                          [2.5, 97.5])
                cells.append({
                    "size": size, "model": name, "kind": members[0]["kind"],
                    "latent_dim": members[0]["latent_dim"], "beta_kl": members[0]["beta_kl"],
                    "target": "rho_v_resid", "probe": probe, "n_seeds": len(loaded),
                    "r2_alone": float(np.mean(r2_alone)), "r2_with_z": float(np.mean(r2_with)),
                    "delta_mean": float(deltas.mean()),
                    "delta_sd": float(deltas.std(ddof=1)) if len(deltas) > 1 else None,
                    "ci_low": float(low), "ci_high": float(high)})
    return {"cells": cells}


def format_tables(summary: dict) -> str:
    """Markdown report.  Time and space: O(cells)."""
    lines = ["# Stage 6 Part B3 — z beyond energy, |m| and the lowest Fourier modes", "",
             "ΔR² = R²(ρ_v resid | [z, C]) − R²(ρ_v resid | C), C = [energy, |m|, P(k) at "
             "three lowest shells], all within-T residuals. Test split, seed mean ± s.d. "
             "[paired block-bootstrap 95% CI].", ""]
    for size in sorted({c["size"] for c in summary["cells"]}):
        lines += [f"## L = {size}", "",
                  "| model | probe | R² C alone | R² with z | ΔR² [95% CI] |",
                  "|---|---|---|---|---|"]
        for c in summary["cells"]:
            if c["size"] != size:
                continue
            sd = f" ± {c['delta_sd']:.4f}" if c["delta_sd"] is not None else ""
            flag = "" if ec.eligible(c) else " (not eligible)"
            lines.append(f"| {c['model']} | {c['probe']}{flag} | {c['r2_alone']:.4f} | "
                         f"{c['r2_with_z']:.4f} | {c['delta_mean']:+.4f}{sd} "
                         f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] |")
        lines.append("")
    lines += ["## Pre-registered verdict (eligible probes)", "",
              "| L | model | z adds beyond C? | best probe | best ΔR² [95% CI] |",
              "|---|---|---|---|---|"]
    for v in ec.verdicts(summary):
        lines.append(f"| {v['size']} | {v['model']} | {'yes' if v['vortex_specific'] else 'no'} | "
                     f"{v['best_probe']} | {v['best_delta']:+.4f} "
                     f"[{v['best_ci'][0]:+.4f}, {v['best_ci'][1]:+.4f}] |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--summarise", action="store_true")
    args = parser.parse_args(argv)
    config = config_io.load_config(args.config)
    import torch
    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None
    rows = probes.model_list(config)
    shared, covariates = {}, {}

    def prepare(size):
        if size not in shared:
            shared[size] = probes.size_targets(config, size, data_dir)
            covariates[size] = global_covariates(config, size, shared[size], data_dir)

    if args.estimate:
        # The two extremes, timed without saving: L = 32 latent_dim 4 and
        # L = 16 latent_dim 64 (widest joint input).  Fourier features are cached.
        timings = {}
        for row in (next(r for r in rows if r["size"] == 32 and r["kind"] == "vae"),
                    next(r for r in rows if r["latent_dim"] == 64 and r["kind"] == "vae")):
            t0 = time.perf_counter()
            prepare(row["size"])
            prep = time.perf_counter() - t0
            latent, split_codes = probes.extract_latents(config, row, device, data_dir,
                                                         results_dir)
            masks = {s: split_codes == data_module.SPLIT_CODES[s]
                     for s in ("train", "val", "test")}
            t1 = time.perf_counter()
            ec.delta_r2_predictions({s: latent[m] for s, m in masks.items()},
                                    {s: covariates[row["size"]][m] for s, m in masks.items()},
                                    {s: shared[row["size"]]["targets"]["rho_v_resid"][m]
                                     for s, m in masks.items()}, 0)
            timings[row["latent_dim"]] = time.perf_counter() - t1
            print(f"L={row['size']} latent_dim={row['latent_dim']}: setup {prep:.0f}s, "
                  f"probes {timings[row['latent_dim']]:.0f}s", flush=True)
        n_high = sum(1 for r in rows if r["latent_dim"] >= 32)
        total = timings[4] * (len(rows) - n_high) + timings[64] * n_high
        print(f"{len(rows)} models -> estimated {total / 60:.0f} min (upper bound)")
        return 0

    if args.run:
        started = time.perf_counter()
        for index, row in enumerate(rows, start=1):
            t0 = time.perf_counter()
            prepare(row["size"])
            scores = run_model(config, row, device, shared[row["size"]],
                               covariates[row["size"]], data_dir, results_dir)
            print(f"[{index:2d}/{len(rows)}] L={row['size']} {probes.model_name(row):<18} "
                  f"seed={row['seed']}  R² C-alone (mlp) {scores['mlp']['alone']:.4f}; "
                  f"ΔR² quad {scores['quadratic']['with_z'] - scores['quadratic']['alone']:+.4f}, "
                  f"mlp {scores['mlp']['with_z'] - scores['mlp']['alone']:+.4f}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        print(f"total {(time.perf_counter() - started) / 60:.1f} min")

    if args.summarise:
        summary = summarise(config, data_dir, results_dir)
        summary["verdicts"] = ec.verdicts(summary)
        directory = probes.output_dir(config, results_dir)
        meta = config_io.run_metadata(config, 0, stage="6B3")
        (directory / "global_control_summary.json").write_text(
            json.dumps({"metadata": meta, **summary}, indent=2, default=str))
        tables = format_tables(summary)
        (directory / "global_control_tables.md").write_text(tables)
        print(tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
