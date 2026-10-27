"""Stage 6 Part B2: does the latent know anything about vortices beyond energy?

Within one temperature the vortex count and the energy are correlated --
every vortex costs energy -- and Part B found the latent predicts the same
small amount of each.  So the vortex signal might be nothing but the energy
signal.  This module asks directly: does adding z to the energy residual
improve the prediction of the rho_v residual?

    Delta R^2 = R^2(rho_v | [z, e]) - R^2(rho_v | e)

with the same probe family on both sides, and the reverse control
R^2(e | [z, rho_v]) - R^2(e | rho_v).  The decision rule was committed before
the run (docs/stage_6.md, Part B2).

    python -m src.energy_control --run
    python -m src.energy_control --summarise
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import config_io, dataset as data_module, hardware
from . import probes

# (target, covariate) pairs: the primary question, then the reverse control.
DIRECTIONS = (("rho_v_resid", "energy_resid"), ("energy_resid", "rho_v_resid"))


def delta_r2_predictions(z: dict, covariate: dict, target: dict, seed: int,
                         probe_names=probes.PROBES) -> dict:
    """Test predictions of ``target`` from the covariate alone and from [z, covariate].

    ``z``, ``covariate`` and ``target`` are dicts keyed by split
    ("train", "val", "test").  Each probe is fit twice with identical settings
    -- once on the 1-D covariate, once on z with the covariate appended as one
    more column -- so the difference isolates what z adds.  Standardisation
    happens inside :func:`probes.run_probes`, so the covariate column is on
    the same footing as each latent dimension.

    Returns {probe: {"alone": test_prediction, "with_z": test_prediction}}.

    Time complexity: two Part B probe runs.  Space complexity: O(n * d^2).
    """
    # A covariate may be one column (Part B2) or several (Part B3's global set).
    alone_x = {s: covariate[s].reshape(len(covariate[s]), -1) for s in covariate}
    joint_x = {s: np.column_stack([z[s], alone_x[s]]) for s in z}
    y_train, y_val = {"y": target["train"]}, {"y": target["val"]}
    alone = probes.run_probes(alone_x["train"], alone_x["val"], alone_x["test"],
                              y_train, y_val, seed, probe_names)
    joint = probes.run_probes(joint_x["train"], joint_x["val"], joint_x["test"],
                              y_train, y_val, seed, probe_names)
    return {p: {"alone": alone[p]["y"]["test_prediction"],
                "with_z": joint[p]["y"]["test_prediction"]} for p in probe_names}


def bootstrap_delta(target: np.ndarray, alone: np.ndarray, with_z: np.ndarray,
                    resamples: np.ndarray) -> np.ndarray:
    """Seed-mean Delta R^2 per bootstrap draw, paired.

    ``alone`` and ``with_z`` have shape (n_seeds, n).  Both terms of the
    difference and every seed use the same resampled rows in a draw, so the
    shared noise from which test rows happen to be drawn cancels in the
    difference rather than inflating its spread.

    Time complexity: O(n_resamples * n_seeds * n).  Space: O(n_seeds * n).
    """
    return (probes.bootstrap_r2(target, with_z, resamples)
            - probes.bootstrap_r2(target, alone, resamples))


def run_model(config: dict, row: dict, device, shared: dict, data_dir=None,
              results_dir=None) -> dict:
    """Both directions for one trained model; saves test predictions.

    Time complexity: four Part B probe runs.  Space complexity: O(n * d^2).
    """
    latent, split_codes = probes.extract_latents(config, row, device, data_dir, results_dir)
    masks = {s: split_codes == data_module.SPLIT_CODES[s] for s in ("train", "val", "test")}
    z = {s: latent[m] for s, m in masks.items()}
    targets = shared["targets"]
    seed = config_io.derive_seed(config["seeds"]["mc_master"], "stage6_energy_control",
                                 row["size"], row["kind"], row["beta_kl"],
                                 row["latent_dim"], row["seed"]) % (2**31)
    arrays, scores = {}, {}
    for target_name, covariate_name in DIRECTIONS:
        target = {s: targets[target_name][m] for s, m in masks.items()}
        covariate = {s: targets[covariate_name][m] for s, m in masks.items()}
        predictions = delta_r2_predictions(z, covariate, target, seed)
        for probe, pair in predictions.items():
            for key, prediction in pair.items():
                arrays[f"{target_name}__{probe}__{key}"] = prediction.astype(np.float32)
            scores[f"{target_name}__{probe}"] = {
                "alone": probes.r2_score(target["test"], pair["alone"]),
                "with_z": probes.r2_score(target["test"], pair["with_z"])}
    path = (probes.output_dir(config, results_dir) / "energy_control" / f"L{row['size']:02d}"
            / f"{probes.model_name(row)}_seed{row['seed']}.npz")
    config_io.save_npz(path, config, row["seed"], arrays, stage="6B2", model=row,
                       probe_seed=seed, scores=scores)
    return scores


def summarise(config: dict, data_dir=None, results_dir=None, seed: int = 0) -> dict:
    """Seed mean +- s.d. and paired-bootstrap 95% CI of Delta R^2 per cell.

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
        for (group_size, name), members in groups.items():
            if group_size != size:
                continue
            loaded = []
            for row in members:
                path = (probes.output_dir(config, results_dir) / "energy_control"
                        / f"L{size:02d}" / f"{name}_seed{row['seed']}.npz")
                if path.exists():
                    loaded.append(config_io.load_npz(path)[0])
            if not loaded:
                continue
            for target_name, covariate_name in DIRECTIONS:
                y = shared["targets"][target_name][test]
                for probe in probes.PROBES:
                    alone = np.stack([a[f"{target_name}__{probe}__alone"] for a in loaded]
                                     ).astype(np.float64)
                    with_z = np.stack([a[f"{target_name}__{probe}__with_z"] for a in loaded]
                                      ).astype(np.float64)
                    r2_alone = [probes.r2_score(y, p) for p in alone]
                    r2_with = [probes.r2_score(y, p) for p in with_z]
                    deltas = np.array(r2_with) - np.array(r2_alone)
                    draws = bootstrap_delta(y, alone, with_z, resamples)
                    low, high = np.percentile(draws, [2.5, 97.5])
                    cells.append({
                        "size": size, "model": name, "kind": members[0]["kind"],
                        "latent_dim": members[0]["latent_dim"],
                        "beta_kl": members[0]["beta_kl"], "target": target_name,
                        "covariate": covariate_name, "probe": probe,
                        "n_seeds": len(loaded),
                        "r2_alone": float(np.mean(r2_alone)),
                        "r2_with_z": float(np.mean(r2_with)),
                        "delta_mean": float(deltas.mean()),
                        "delta_sd": float(deltas.std(ddof=1)) if len(deltas) > 1 else None,
                        "ci_low": float(low), "ci_high": float(high)})
    return {"cells": cells}


def eligible(cell: dict) -> bool:
    """The pre-registered probes: quadratic and MLP always, kNN at latent_dim <= 16."""
    return cell["probe"] in ("quadratic", "mlp") or (
        cell["probe"] == "knn" and cell["latent_dim"] <= 16)


def verdicts(summary: dict) -> list[dict]:
    """Apply the pre-registered rule per model row, for the primary direction.

    Time complexity: O(cells).  Space complexity: O(rows).
    """
    rows: dict[tuple, list[dict]] = {}
    for cell in summary["cells"]:
        if cell["target"] == "rho_v_resid" and eligible(cell):
            rows.setdefault((cell["size"], cell["model"]), []).append(cell)
    out = []
    for (size, model), cells in rows.items():
        best = max(cells, key=lambda c: c["delta_mean"])
        out.append({"size": size, "model": model,
                    "vortex_specific": any(c["ci_low"] > 0 for c in cells),
                    "best_probe": best["probe"], "best_delta": best["delta_mean"],
                    "best_ci": [best["ci_low"], best["ci_high"]]})
    return out


def format_tables(summary: dict) -> str:
    """Markdown report.  Time and space: O(cells)."""
    lines = ["# Stage 6 Part B2 — energy-controlled probe", "",
             "ΔR² = R²(target | [z, covariate]) − R²(target | covariate), test split, "
             "seed mean ± s.d. [paired block-bootstrap 95% CI].", ""]
    for target_name, covariate_name in DIRECTIONS:
        for size in sorted({c["size"] for c in summary["cells"]}):
            lines += [f"## L = {size}: {target_name} from {covariate_name} (+ z)", "",
                      "| model | probe | R² covariate alone | R² with z | ΔR² [95% CI] |",
                      "|---|---|---|---|---|"]
            for c in summary["cells"]:
                if c["size"] != size or c["target"] != target_name:
                    continue
                sd = f" ± {c['delta_sd']:.4f}" if c["delta_sd"] is not None else ""
                flag = "" if eligible(c) else " (not eligible)"
                lines.append(f"| {c['model']} | {c['probe']}{flag} | {c['r2_alone']:.4f} | "
                             f"{c['r2_with_z']:.4f} | {c['delta_mean']:+.4f}{sd} "
                             f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] |")
            lines.append("")
    lines += ["## Pre-registered verdict (ρ_v residual, eligible probes)", "",
              "| L | model | vortex-specific info? | best probe | best ΔR² [95% CI] |",
              "|---|---|---|---|---|"]
    for v in verdicts(summary):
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
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--summarise", action="store_true")
    args = parser.parse_args(argv)
    config = config_io.load_config(args.config)
    import torch
    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None

    if args.run:
        rows = probes.model_list(config)
        shared = {}
        started = time.perf_counter()
        for index, row in enumerate(rows, start=1):
            t0 = time.perf_counter()
            shared.setdefault(row["size"], probes.size_targets(config, row["size"], data_dir))
            scores = run_model(config, row, device, shared[row["size"]], data_dir, results_dir)
            mlp = scores["rho_v_resid__mlp"]
            quad = scores["rho_v_resid__quadratic"]
            print(f"[{index:2d}/{len(rows)}] L={row['size']} {probes.model_name(row):<18} "
                  f"seed={row['seed']}  rho_v: e-alone {quad['alone']:.4f}; "
                  f"ΔR² quad {quad['with_z'] - quad['alone']:+.4f}, "
                  f"mlp {mlp['with_z'] - mlp['alone']:+.4f}  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
        print(f"total {(time.perf_counter() - started) / 60:.1f} min")

    if args.summarise:
        summary = summarise(config, data_dir, results_dir)
        summary["verdicts"] = verdicts(summary)
        directory = probes.output_dir(config, results_dir)
        meta = config_io.run_metadata(config, 0, stage="6B2")
        (directory / "energy_control_summary.json").write_text(
            json.dumps({"metadata": meta, **summary}, indent=2, default=str))
        tables = format_tables(summary)
        (directory / "energy_control_tables.md").write_text(tables)
        print(tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
