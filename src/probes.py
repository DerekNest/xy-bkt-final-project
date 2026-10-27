"""Stage 6 Part B: nonlinear probes on the full latent code.

Stage 5 asked whether a straight line through z predicts the vortex density,
and found it does not.  For these codes that test is blind by construction: z
is dominated by the magnetisation ORIENTATION (m_x, m_y) = |m| (cos phi, sin phi),
phi is uniform under the O(2) symmetry, and so every radially symmetric target
(|m|, T, rho_v) has zero covariance with z.  This module asks the question
properly, with four probes of increasing flexibility:

    linear      OLS on z                               (the Stage 5 baseline)
    quadratic   ridge on [z, |z|, z_i^2, z_i z_j]      (radius and pair products)
    knn         k-nearest-neighbour regression on z    (any smooth function)
    mlp         two hidden layers, early-stopped on val

Every probe is fit on TRAIN latents, has its hyperparameters chosen on VAL,
and is scored on TEST.  Targets are residualised within temperature against
TRAIN-split means only, so no test statistic leaks into the target.

    python -m src.probes --estimate     # benchmark, print the time estimate
    python -m src.probes --run          # all models -> results/stage6/probes/
    python -m src.probes --summarise    # tables -> results/stage6/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import config_io, dataset as data_module, hardware

PROBES = ("linear", "quadratic", "knn", "mlp")
# Residual targets first (the physics question), then the pooled sanity check.
TARGETS = ("rho_v_resid", "abs_m_resid", "energy_resid", "temperature")
TARGET_LABELS = {"rho_v_resid": "vortex_density", "abs_m_resid": "magnetization",
                 "energy_resid": "energy_per_spin", "temperature": "temperature"}

KNN_GRID = (5, 10, 20, 50, 100, 200)
# Ridge strengths, in units of the number of training rows: the eigenvalues of
# X^T X for standardised features are O(n_train), so this grid spans "barely
# regularised" to "shrunk almost to the mean" independently of n.
RIDGE_GRID = tuple(np.logspace(-7, 1, 17))

MLP_HIDDEN = 64
MLP_LR = 1e-3
MLP_BATCH = 256
MLP_MAX_EPOCHS = 300
MLP_PATIENCE = 20

BOOTSTRAP_BLOCK = 30
BOOTSTRAP_RESAMPLES = 1000


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def residualise_with_train_means(values: np.ndarray, temperature: np.ndarray,
                                 is_train: np.ndarray) -> np.ndarray:
    """Subtract the per-temperature TRAIN mean from every row, in every split.

    The Stage 5 version subtracted each split's own per-T mean, so the test
    target depended on test statistics.  Here the conditional mean is learned
    from train rows only and then applied unchanged to val and test, exactly as
    any other fitted preprocessing step would be.  A consequence worth stating:
    the test residuals need not average to zero within a temperature -- they
    average to (test mean - train mean), which is real sampling difference
    between two stretches of the same Markov chain, not an error.

    Raises if some temperature has no training rows, since there would be no
    honest mean to subtract.

    Time complexity: O(n * T) for T distinct temperatures.  Space: O(n).
    """
    values = np.asarray(values, dtype=np.float64)
    is_train = np.asarray(is_train, dtype=bool)
    out = np.empty_like(values)
    for t in np.unique(temperature):
        rows = temperature == t
        train_rows = rows & is_train
        if not train_rows.any():
            raise ValueError(f"temperature {t} has no training rows to take a mean from")
        out[rows] = values[rows] - values[train_rows].mean()
    return out


def build_targets(labels: dict[str, np.ndarray], is_train: np.ndarray) -> dict[str, np.ndarray]:
    """The four probe targets for one lattice size, over all splits at once.

    Time complexity: O(n * T).  Space complexity: O(n).
    """
    temperature = labels["temperature"]
    targets = {}
    for name in TARGETS:
        raw = np.asarray(labels[TARGET_LABELS[name]], dtype=np.float64)
        if name == "temperature":
            targets[name] = raw                      # pooled: deliberately NOT residualised
        else:
            targets[name] = residualise_with_train_means(raw, temperature, is_train)
    return targets


# ---------------------------------------------------------------------------
# Feature maps and scoring
# ---------------------------------------------------------------------------

def quadratic_features(z: np.ndarray) -> np.ndarray:
    """[z, |z|, z_i^2, z_i z_j (i < j)] for a standardised latent.

    The norm is included explicitly, even though |z|^2 is already the sum of
    the z_i^2 columns, because the RADIUS -- not its square -- is what an
    orientation code stores |m| in, and a linear model cannot take a square
    root.  Width is 2d + 1 + d(d-1)/2: 15 at d = 4, 2145 at d = 64.

    Time complexity: O(n * d^2).  Space complexity: O(n * d^2).
    """
    z = np.asarray(z, dtype=np.float64)
    n, d = z.shape
    upper_i, upper_j = np.triu_indices(d, k=1)
    return np.concatenate([
        z,
        np.linalg.norm(z, axis=1, keepdims=True),
        z**2,
        z[:, upper_i] * z[:, upper_j],
    ], axis=1)


def r2_score(target: np.ndarray, prediction: np.ndarray) -> float:
    """Coefficient of determination 1 - SSE/SST, with SST about the target's own mean.

    Can be negative: a probe that predicts worse than the constant mean scores
    below zero, and that is reported as-is rather than clipped.

    Time complexity: O(n).  Space complexity: O(1) beyond the inputs.
    """
    target = np.asarray(target, dtype=np.float64)
    total = float(((target - target.mean()) ** 2).sum())
    if total <= 0:
        return float("nan")
    return float(1.0 - ((target - prediction) ** 2).sum() / total)


def standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Centre and scale every column by TRAIN mean and s.d.

    Zero-variance columns (a collapsed VAE dimension, an unused PCA direction)
    keep unit scale so they stay exactly zero instead of becoming NaN.

    Time complexity: O(n * d).  Space complexity: O(n * d).
    """
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return [(array - mean) / scale for array in (train, *others)]


# ---------------------------------------------------------------------------
# The four probes.  Each takes (train, val, test) features and a dict of
# targets, and returns {target: {"test_prediction", "val_r2", "hyper"}}.
# ---------------------------------------------------------------------------

def probe_linear(x_train, x_val, x_test, y_train: dict, y_val: dict) -> dict:
    """Ordinary least squares with an intercept.  No hyperparameter.

    Time complexity: O(n * d^2).  Space complexity: O(n * d).
    """
    design = np.column_stack([x_train, np.ones(len(x_train))])
    stacked = np.column_stack([y_train[name] for name in y_train])
    coefficients, *_ = np.linalg.lstsq(design, stacked, rcond=None)
    out = {}
    for column, name in enumerate(y_train):
        weights = coefficients[:, column]
        val_prediction = x_val @ weights[:-1] + weights[-1]
        out[name] = {"test_prediction": x_test @ weights[:-1] + weights[-1],
                     "val_r2": r2_score(y_val[name], val_prediction), "hyper": None}
    return out


def probe_ridge(x_train, x_val, x_test, y_train: dict, y_val: dict,
                grid=RIDGE_GRID) -> dict:
    """Ridge regression, with the strength chosen on val separately per target.

    Features and targets are centred on the train mean (so the intercept is not
    penalised) and features are scaled to unit train variance.  The whole
    regularisation path comes from ONE eigendecomposition of X^T X:

        w(alpha) = V diag(1 / (lambda + alpha)) V^T X^T y,

    so trying 17 strengths for 4 targets costs barely more than one fit.

    Time complexity: O(n * p^2 + p^3) for p features.  Space: O(n * p + p^2).
    """
    x_train, x_val, x_test = standardise(x_train, x_val, x_test)
    n_train = len(x_train)
    gram = x_train.T @ x_train
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.clip(eigenvalues, 0.0, None)        # round-off can go slightly negative

    out = {}
    for name in y_train:
        offset = y_train[name].mean()
        projected = eigenvectors.T @ (x_train.T @ (y_train[name] - offset))
        best = None
        for strength in grid:
            alpha = strength * n_train
            weights = eigenvectors @ (projected / (eigenvalues + alpha))
            score = r2_score(y_val[name], x_val @ weights + offset)
            if best is None or score > best[0]:
                best = (score, strength, weights)
        score, strength, weights = best
        out[name] = {"test_prediction": x_test @ weights + offset, "val_r2": score,
                     "hyper": {"alpha_over_n": float(strength)}}
    return out


def probe_quadratic(z_train, z_val, z_test, y_train: dict, y_val: dict) -> dict:
    """Ridge on the quadratic/radial feature map of the standardised latent.

    Time complexity: O(n * d^4 + d^6) through the p = O(d^2) feature width.
    Space complexity: O(n * d^2 + d^4).
    """
    return probe_ridge(quadratic_features(z_train), quadratic_features(z_val),
                       quadratic_features(z_test), y_train, y_val)


def probe_knn(z_train, z_val, z_test, y_train: dict, y_val: dict,
              grid=KNN_GRID) -> dict:
    """k-nearest-neighbour regression, k chosen on val separately per target.

    The neighbour lists are computed ONCE at the largest k, and every smaller
    k is a prefix of them, so the whole grid costs one neighbour search for
    val and one for test.

    Time complexity: O(n_query * n_train * d) for the brute-force search at
    high d (a tree at low d is faster).  Space: O(n_query * k_max).
    """
    from sklearn.neighbors import NearestNeighbors

    k_max = max(grid)
    search = NearestNeighbors(n_neighbors=k_max).fit(z_train)
    _, val_neighbours = search.kneighbors(z_val)
    _, test_neighbours = search.kneighbors(z_test)

    out = {}
    for name in y_train:
        values = y_train[name]
        # Cumulative sums over the sorted neighbour lists give the mean over
        # the first k neighbours for every k at once.
        val_cumulative = np.cumsum(values[val_neighbours], axis=1)
        best = max(grid, key=lambda k: r2_score(y_val[name], val_cumulative[:, k - 1] / k))
        test_prediction = values[test_neighbours[:, :best]].mean(axis=1)
        out[name] = {"test_prediction": test_prediction,
                     "val_r2": r2_score(y_val[name], val_cumulative[:, best - 1] / best),
                     "hyper": {"k": int(best)}}
    return out


def probe_mlp(z_train, z_val, z_test, y_train: dict, y_val: dict, seed: int) -> dict:
    """Two-hidden-layer MLP, early-stopped on val loss; one network per target.

    The architecture is fixed in advance (64-64 ReLU, Adam 1e-3, batch 256) and
    NOT tuned, so val is used only to decide when to stop -- the weights with
    the best val loss are restored at the end.  Targets are scaled to unit
    train variance so one learning rate suits all four.  Runs on CPU: at this
    size the MPS launch overhead exceeds the arithmetic.

    Time complexity: O(epochs * n * (d * H + H^2)).  Space: O(n * d + H^2).
    """
    import torch
    from torch import nn

    torch.set_num_threads(4)
    inputs = {split: torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
              for split, array in (("train", z_train), ("val", z_val), ("test", z_test))}
    out = {}
    for index, name in enumerate(y_train):
        torch.manual_seed(seed * 100 + index)
        generator = torch.Generator().manual_seed(seed * 100 + index)
        offset, scale = y_train[name].mean(), y_train[name].std()
        scale = scale if scale > 1e-12 else 1.0
        target_train = torch.from_numpy(((y_train[name] - offset) / scale).astype(np.float32))
        target_val = torch.from_numpy(((y_val[name] - offset) / scale).astype(np.float32))

        network = nn.Sequential(nn.Linear(z_train.shape[1], MLP_HIDDEN), nn.ReLU(),
                                nn.Linear(MLP_HIDDEN, MLP_HIDDEN), nn.ReLU(),
                                nn.Linear(MLP_HIDDEN, 1))
        optimiser = torch.optim.Adam(network.parameters(), lr=MLP_LR)
        best_loss, best_state, best_epoch, stale = np.inf, None, 0, 0
        n_train = len(target_train)
        for epoch in range(MLP_MAX_EPOCHS):
            network.train()
            order = torch.randperm(n_train, generator=generator)
            for start in range(0, n_train, MLP_BATCH):
                batch = order[start:start + MLP_BATCH]
                optimiser.zero_grad()
                loss = ((network(inputs["train"][batch]).squeeze(1) - target_train[batch]) ** 2).mean()
                loss.backward()
                optimiser.step()
            network.eval()
            with torch.no_grad():
                val_loss = float(((network(inputs["val"]).squeeze(1) - target_val) ** 2).mean())
            if val_loss < best_loss - 1e-6:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = {k: v.clone() for k, v in network.state_dict().items()}
            else:
                stale += 1
                if stale >= MLP_PATIENCE:
                    break
        network.load_state_dict(best_state)
        network.eval()
        with torch.no_grad():
            val_prediction = network(inputs["val"]).squeeze(1).numpy() * scale + offset
            test_prediction = network(inputs["test"]).squeeze(1).numpy() * scale + offset
        out[name] = {"test_prediction": test_prediction.astype(np.float64),
                     "val_r2": r2_score(y_val[name], val_prediction),
                     "hyper": {"best_epoch": int(best_epoch), "epochs_run": int(epoch + 1)}}
    return out


def run_probes(z_train, z_val, z_test, y_train: dict, y_val: dict, seed: int,
               probes=PROBES) -> dict:
    """All requested probes on one latent code.  z is standardised here, once.

    Returns {probe: {target: {...}, "seconds": float}}.

    Time complexity: dominated by the MLP, O(epochs * n * H^2), or by the
    quadratic ridge at large d, O(n * d^4).  Space: O(n * d^2).
    """
    z_train, z_val, z_test = standardise(z_train, z_val, z_test)
    results = {}
    for probe in probes:
        started = time.perf_counter()
        if probe == "linear":
            result = probe_linear(z_train, z_val, z_test, y_train, y_val)
        elif probe == "quadratic":
            result = probe_quadratic(z_train, z_val, z_test, y_train, y_val)
        elif probe == "knn":
            result = probe_knn(z_train, z_val, z_test, y_train, y_val)
        elif probe == "mlp":
            result = probe_mlp(z_train, z_val, z_test, y_train, y_val, seed)
        else:
            raise ValueError(f"unknown probe {probe!r}")
        result["seconds"] = time.perf_counter() - started
        results[probe] = result
    return results


# ---------------------------------------------------------------------------
# Block bootstrap over the test split
# ---------------------------------------------------------------------------

def block_bootstrap_indices(temperature: np.ndarray, block: int, n_resamples: int,
                            rng: np.random.Generator) -> np.ndarray:
    """Resampled test-row indices, drawn by contiguous blocks WITHIN each temperature.

    Stored configurations are only 2 tau_int apart, so neighbours in Markov
    time are still mildly correlated and an i.i.d. bootstrap would make the CI
    too narrow.  Rows of one temperature are contiguous in Markov order in the
    test split, so cutting them into blocks of ``block`` rows and resampling
    whole blocks keeps that short-range correlation inside each draw.
    Resampling within temperature keeps every T equally represented, as in the
    real test split.

    Returns shape (n_resamples, n_rows_drawn).

    Time complexity: O(n_resamples * n).  Space: O(n_resamples * n).
    """
    blocks = []
    for t in np.unique(temperature):
        rows = np.flatnonzero(temperature == t)
        blocks.append([rows[start:start + block] for start in range(0, len(rows), block)])
    draws = []
    for _ in range(n_resamples):
        picked = []
        for per_temperature in blocks:
            for choice in rng.integers(0, len(per_temperature), size=len(per_temperature)):
                picked.append(per_temperature[choice])
        draws.append(np.concatenate(picked))
    # Blocks can differ in length at the end of a temperature, so pad by
    # truncating every draw to the shortest; the loss is at most a few rows.
    shortest = min(len(draw) for draw in draws)
    return np.stack([draw[:shortest] for draw in draws])


def bootstrap_r2(target: np.ndarray, predictions: np.ndarray,
                 resamples: np.ndarray) -> np.ndarray:
    """Seed-mean R² for every bootstrap draw.

    ``predictions`` has shape (n_seeds, n).  The SAME resampled rows are used
    for every seed in a draw, so the spread reflects test-set sampling of the
    seed-averaged score, not a mixture of the two.

    Time complexity: O(n_resamples * n_seeds * n).  Space: O(n_seeds * n).
    """
    predictions = np.atleast_2d(predictions)
    out = np.empty(len(resamples))
    for draw, rows in enumerate(resamples):
        y = target[rows]
        total = ((y - y.mean()) ** 2).sum()
        residual = ((y[None, :] - predictions[:, rows]) ** 2).sum(axis=1)
        out[draw] = float(np.mean(1.0 - residual / total))
    return out


# ---------------------------------------------------------------------------
# Driving the run over the trained models
# ---------------------------------------------------------------------------

def model_list(config: dict) -> list[dict]:
    """Every (L, kind, beta_kl, latent_dim, seed) the Part B brief asks for.

    Time complexity: O(models).  Space complexity: O(models).
    """
    seeds = config["seeds"]["model"]
    default_latent = int(config["models"]["latent_dim"])
    rows = []

    def add(size, kind, beta_kl, latent_dim):
        for seed in (seeds[:1] if kind == "pca" else seeds):
            rows.append({"size": size, "kind": kind, "beta_kl": beta_kl,
                         "latent_dim": latent_dim, "seed": seed})

    for size in (16, 32):
        add(size, "pca", 0.0, default_latent)
        add(size, "ae", 0.0, default_latent)
        for beta_kl in (0.01, 1.0, 10.0, 100.0):
            add(size, "vae", beta_kl, default_latent)
    for latent_dim in (8, 16, 32, 64):
        add(16, "pca", 0.0, latent_dim)
        add(16, "ae", 0.0, latent_dim)
        add(16, "vae", 1.0, latent_dim)
    return rows


def model_name(row: dict) -> str:
    """Row label shared by the per-model files and the summary tables."""
    name = row["kind"] if row["kind"] != "vae" else f"vae_betakl{row['beta_kl']:g}"
    return f"{name}_ld{row['latent_dim']}"


def output_dir(config: dict, results_dir: Path | None = None) -> Path:
    base = Path(results_dir or config_io.REPO_ROOT / config["paths"]["results"])
    return base / "stage6"


def latent_cache_path(config: dict, row: dict, data_dir: Path | None = None) -> Path:
    """Latents are derived data, cached under data/ (git-ignored), not results/."""
    base = Path(data_dir or config_io.REPO_ROOT / config["paths"]["data"])
    return (base / "stage6_latents" / f"L{row['size']:02d}"
            / f"{model_name(row)}_seed{row['seed']}.npy")


def extract_latents(config: dict, row: dict, device, data_dir: Path | None = None,
                    results_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Encode every train/val/test configuration of one size with one model.

    Returns ``(latent, split_codes)`` over the rows with a split assignment, in
    dataset order.  Cached, because the MLP is the only expensive step and a
    re-run of the probes should not re-encode 64 000 lattices per model.

    Time complexity: O(n * N * C).  Space complexity: O(n * d).
    """
    from . import analyze

    full = data_module.XYDataset(config, row["size"], None, data_dir)
    split_codes = full.split_codes[full.indices]
    cache = latent_cache_path(config, row, data_dir)
    if cache.exists():
        return np.load(cache), split_codes

    model = analyze.load_trained(row["kind"], row["size"], row["beta_kl"], row["seed"],
                                 config, device, results_dir, row["latent_dim"])
    chunks = []
    for start in range(0, len(full), 8192):
        theta = np.asarray(full.theta[full.indices[start:start + 8192]], dtype=np.float64)
        if row["kind"] == "pca":
            chunks.append(model.encode(data_module.encode(theta)))
        else:
            latent, _ = analyze.encode_and_reconstruct(model, row["kind"], theta, device)
            chunks.append(latent)
    latent = np.concatenate(chunks).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, latent)
    return latent, split_codes


def size_targets(config: dict, size: int, data_dir: Path | None = None) -> dict:
    """Targets and split codes for one lattice size, shared by all its models.

    Time complexity: O(n * T).  Space complexity: O(n).
    """
    full = data_module.XYDataset(config, size, None, data_dir)
    split_codes = full.split_codes[full.indices]
    labels = {name: full.labels[full.indices, data_module.LABEL_COLUMNS.index(name)]
              for name in data_module.LABEL_COLUMNS}
    is_train = split_codes == data_module.SPLIT_CODES["train"]
    return {"targets": build_targets(labels, is_train), "split": split_codes,
            "temperature": labels["temperature"]}


def run_one(config: dict, row: dict, device, shared: dict, data_dir=None,
            results_dir=None, overwrite: bool = False) -> dict:
    """Probe one trained model and save its test predictions with provenance.

    Time complexity: see :func:`run_probes`.  Space complexity: O(n * d^2).
    """
    path = (output_dir(config, results_dir) / "probes" / f"L{row['size']:02d}"
            / f"{model_name(row)}_seed{row['seed']}.npz")
    if path.exists() and not overwrite:
        return {"cached": True, "path": path}

    latent, split_codes = extract_latents(config, row, device, data_dir, results_dir)
    assert np.array_equal(split_codes, shared["split"])
    masks = {name: split_codes == data_module.SPLIT_CODES[name]
             for name in ("train", "val", "test")}
    targets = shared["targets"]
    y = {split: {name: targets[name][mask] for name in TARGETS}
         for split, mask in masks.items()}

    probe_seed = config_io.derive_seed(config["seeds"]["mc_master"], "stage6_probes",
                                       row["size"], row["kind"], row["beta_kl"],
                                       row["latent_dim"], row["seed"]) % (2**31)
    results = run_probes(latent[masks["train"]], latent[masks["val"]], latent[masks["test"]],
                         y["train"], y["val"], probe_seed)

    arrays, summary = {}, {}
    for probe in PROBES:
        summary[probe] = {"seconds": results[probe]["seconds"]}
        for name in TARGETS:
            entry = results[probe][name]
            arrays[f"{probe}__{name}"] = entry["test_prediction"].astype(np.float32)
            summary[probe][name] = {
                "test_r2": r2_score(y["test"][name], entry["test_prediction"]),
                "val_r2": entry["val_r2"], "hyper": entry["hyper"]}
    config_io.save_npz(path, config, row["seed"], arrays, stage="6B", model=row,
                       probe_seed=probe_seed, summary=summary)
    return {"cached": False, "path": path, "summary": summary,
            "seconds": sum(results[p]["seconds"] for p in PROBES)}


# ---------------------------------------------------------------------------
# Aggregation into the report tables
# ---------------------------------------------------------------------------

def summarise(config: dict, data_dir=None, results_dir=None, seed: int = 0) -> dict:
    """Seed mean +- s.d. and block-bootstrap 95% CI for every (model, probe, target).

    Time complexity: O(cells * n_resamples * n).  Space: O(n_resamples * n).
    """
    rows = model_list(config)
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["size"], model_name(row))
        groups.setdefault(key, []).append(row)

    summary = {"block": BOOTSTRAP_BLOCK, "n_resamples": BOOTSTRAP_RESAMPLES, "cells": []}
    for size in sorted({row["size"] for row in rows}):
        shared = size_targets(config, size, data_dir)
        test = shared["split"] == data_module.SPLIT_CODES["test"]
        temperature = shared["temperature"][test]
        rng = config_io.rng_for(config["seeds"]["mc_master"], "stage6_bootstrap", size, seed)
        resamples = block_bootstrap_indices(temperature, BOOTSTRAP_BLOCK,
                                            BOOTSTRAP_RESAMPLES, rng)
        for (group_size, name), members in groups.items():
            if group_size != size:
                continue
            loaded = []
            for row in members:
                path = (output_dir(config, results_dir) / "probes" / f"L{size:02d}"
                        / f"{name}_seed{row['seed']}.npz")
                if path.exists():
                    loaded.append(config_io.load_npz(path))
            if not loaded:
                continue
            for probe in PROBES:
                for target in TARGETS:
                    y = shared["targets"][target][test]
                    predictions = np.stack([arrays[f"{probe}__{target}"].astype(np.float64)
                                            for arrays, _ in loaded])
                    per_seed = [r2_score(y, p) for p in predictions]
                    draws = bootstrap_r2(y, predictions, resamples)
                    low, high = np.percentile(draws, [2.5, 97.5])
                    summary["cells"].append({
                        "size": size, "model": name, "kind": members[0]["kind"],
                        "beta_kl": members[0]["beta_kl"],
                        "latent_dim": members[0]["latent_dim"], "probe": probe,
                        "target": target, "n_seeds": len(per_seed),
                        "r2_per_seed": per_seed, "r2_mean": float(np.mean(per_seed)),
                        "r2_sd": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
                        "ci_low": float(low), "ci_high": float(high),
                        "hyper": [meta["summary"][probe][target]["hyper"]
                                  for _, meta in loaded],
                    })
        summary.setdefault("energy_only_rho_v", {})[size] = energy_only_rho_v(shared)
    return summary


def energy_only_rho_v(shared: dict) -> dict:
    """How much of the rho_v residual the energy residual ALONE predicts.

    The pre-registered diagnostic: vortices cost energy, so a probe that
    recovers energy could partly recover rho_v through that correlation alone.
    Uses the same kNN probe on the 1-D energy residual (train/val/test as usual).

    Time complexity: O(n log n) with a tree in 1-D.  Space: O(n * k_max).
    """
    split = shared["split"]
    masks = [split == data_module.SPLIT_CODES[name] for name in ("train", "val", "test")]
    energy = shared["targets"]["energy_resid"]
    rho = shared["targets"]["rho_v_resid"]
    x = [energy[mask][:, None] for mask in masks]
    y = [{"rho_v_resid": rho[mask]} for mask in masks]
    knn = probe_knn(*standardise(*x), y[0], y[1])["rho_v_resid"]
    linear = probe_linear(*x, y[0], y[1])["rho_v_resid"]
    return {"knn_r2": r2_score(y[2]["rho_v_resid"], knn["test_prediction"]),
            "knn_k": knn["hyper"]["k"],
            "linear_r2": r2_score(y[2]["rho_v_resid"], linear["test_prediction"])}


def format_tables(summary: dict) -> str:
    """Markdown: one table per (L, target), probes as columns, models as rows.

    Time complexity: O(cells).  Space complexity: O(cells).
    """
    lines = ["# Stage 6 Part B — probe test R²", "",
             f"Seed mean ± s.d. [block-bootstrap 95% CI on the seed mean; "
             f"blocks of {summary['block']}, {summary['n_resamples']} resamples]. "
             "PCA is deterministic: one run, no s.d.", ""]
    cells = summary["cells"]
    for size in sorted({c["size"] for c in cells}):
        for target in TARGETS:
            lines += [f"## L = {size}, target: {target}", "",
                      "| model | " + " | ".join(PROBES) + " |",
                      "|---|" + "---|" * len(PROBES)]
            models = list(dict.fromkeys(c["model"] for c in cells if c["size"] == size))
            for model in models:
                entries = []
                for probe in PROBES:
                    cell = next(c for c in cells if c["size"] == size and c["model"] == model
                                and c["probe"] == probe and c["target"] == target)
                    sd = f" ± {cell['r2_sd']:.3f}" if cell["r2_sd"] is not None else ""
                    entries.append(f"{cell['r2_mean']:.3f}{sd} "
                                   f"[{cell['ci_low']:.3f}, {cell['ci_high']:.3f}]")
                lines.append(f"| {model} | " + " | ".join(entries) + " |")
            lines.append("")
        diagnostic = summary["energy_only_rho_v"][size]
        lines += [f"Energy-only diagnostic, L = {size}: ρ_v residual predicted from the "
                  f"energy residual alone, kNN R² = {diagnostic['knn_r2']:.3f} "
                  f"(k = {diagnostic['knn_k']}), linear R² = {diagnostic['linear_r2']:.3f}.", ""]
    return "\n".join(lines)


PROBE_STYLE = {"linear": ("#444444", "o"), "quadratic": ("#0072B2", "s"),
               "knn": ("#009E73", "^"), "mlp": ("#D55E00", "D")}
TARGET_TITLES = {"rho_v_resid": r"$\rho_v$ residual (primary)",
                 "abs_m_resid": r"$|m|$ residual (reference)",
                 "energy_resid": r"energy residual (reference)",
                 "temperature": r"$T$, pooled (sanity)"}


def figure_probes(summary: dict, config: dict, figure_dir: Path, size: int,
                  sweep: bool = False) -> Path:
    """fig22: test R² of every probe, one panel per target, models along x.

    ``sweep=False`` shows the latent_dim 4 grid at one L (PCA, AE, β-VAE by
    β_KL); ``sweep=True`` shows the L = 16 latent_dim sweep instead.  The
    dashed line at R² = 0.05 is the pre-registered recovery threshold.

    Time complexity: O(cells).  Space complexity: O(cells).
    """
    import matplotlib.pyplot as plt

    from . import plotting

    plotting.apply_style(config)
    cells = [c for c in summary["cells"] if c["size"] == size]
    if sweep:
        cells = [c for c in cells if c["kind"] in ("pca", "ae") or c["beta_kl"] == 1.0]
        order = [f"{kind}_ld{d}" for d in (4, 8, 16, 32, 64)
                 for kind in ("pca", "ae", "vae_betakl1")]
    else:
        cells = [c for c in cells if c["latent_dim"] == 4]
        order = ["pca_ld4", "ae_ld4"] + [f"vae_betakl{b:g}_ld4" for b in (0.01, 1, 10, 100)]
    order = [name for name in order if any(c["model"] == name for c in cells)]

    figure, axes = plt.subplots(len(TARGETS), 1, figsize=(7.5, 9.0), sharex=True)
    offsets = np.linspace(-0.27, 0.27, len(PROBES))
    for axis, target in zip(axes, TARGETS):
        for offset, probe in zip(offsets, PROBES):
            color, marker = PROBE_STYLE[probe]
            for x, name in enumerate(order):
                cell = next(c for c in cells if c["model"] == name and c["probe"] == probe
                            and c["target"] == target)
                axis.errorbar(x + offset, cell["r2_mean"],
                              yerr=[[cell["r2_mean"] - cell["ci_low"]],
                                    [cell["ci_high"] - cell["r2_mean"]]],
                              color=color, marker=marker, linestyle="none",
                              label=probe if x == 0 else None)
        axis.axhline(0.0, color="0.3", linewidth=0.8)
        axis.axhline(0.05, color="0.3", linewidth=0.8, linestyle="--")
        axis.set_ylabel("test $R^2$")
        axis.set_title(TARGET_TITLES[target], fontsize=10, loc="left")
        low = min(-0.05, min(c["ci_low"] for c in cells if c["target"] == target) - 0.02)
        axis.set_ylim(max(low, -0.3), 1.0 if target in ("temperature", "abs_m_resid")
                      else max(0.15, max(c["ci_high"] for c in cells
                                         if c["target"] == target) + 0.02))
    labels = [name.replace("vae_betakl", "β-VAE β_KL=").replace("_ld", "\nld ")
              .replace("pca", "PCA").replace("ae", "AE") for name in order]
    axes[-1].set_xticks(range(len(order)))
    axes[-1].set_xticklabels(labels, fontsize=7)
    axes[0].legend(ncol=4, loc="upper right", fontsize=8)
    what = "latent_dim sweep" if sweep else r"latent_dim 4"
    figure.suptitle(f"Probe test $R^2$ on the latent code, $L={size}$, {what}\n"
                    "(bars: block-bootstrap 95% CI on the seed mean; "
                    "dashed: pre-registered 0.05 threshold; kNN below −0.3 clipped)",
                    fontsize=9)
    figure.tight_layout()
    suffix = "_sweep" if sweep else ""
    return plotting.save(figure, figure_dir / f"fig22_probes_L{size:02d}{suffix}", config)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--summarise", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = config_io.load_config(args.config)
    import torch
    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None
    rows = model_list(config)
    shared = {}

    if args.estimate:
        # Time the two extremes -- latent_dim 4 at L = 32 (largest encoding
        # work) and latent_dim 64 at L = 16 (widest probe features) -- without
        # saving any probe result, then cost each model at the nearer rate.
        # The latents ARE cached, since the real run reuses them.
        timings = {}
        for probe_row in (next(r for r in rows if r["size"] == 32 and r["kind"] == "vae"),
                          next(r for r in rows if r["latent_dim"] == 64 and r["kind"] == "vae")):
            size = probe_row["size"]
            shared.setdefault(size, size_targets(config, size, data_dir))
            started = time.perf_counter()
            latent, split_codes = extract_latents(config, probe_row, device, data_dir, results_dir)
            encode_seconds = time.perf_counter() - started
            masks = {n: split_codes == data_module.SPLIT_CODES[n] for n in ("train", "val", "test")}
            y = {s: {t: shared[size]["targets"][t][m] for t in TARGETS} for s, m in masks.items()}
            probe_results = run_probes(latent[masks["train"]], latent[masks["val"]],
                                       latent[masks["test"]], y["train"], y["val"], 0)
            timings[(size, probe_row["latent_dim"])] = (encode_seconds, {
                p: probe_results[p]["seconds"] for p in PROBES})
            print(f"L={size} latent_dim={probe_row['latent_dim']}: encode {encode_seconds:.1f}s, "
                  + ", ".join(f"{p} {probe_results[p]['seconds']:.1f}s" for p in PROBES), flush=True)
        low = sum(timings[(32, 4)][1].values()) + timings[(32, 4)][0]
        high = sum(timings[(16, 64)][1].values()) + timings[(16, 64)][0]
        n_high = sum(1 for r in rows if r["latent_dim"] >= 32)
        total = low * (len(rows) - n_high) + high * n_high
        print(f"{len(rows)} models -> estimated {total / 60:.0f} min "
              f"(latent_dim >= 32 models costed at the latent_dim 64 rate, the rest at "
              f"the L=32 latent_dim 4 rate: an upper bound)")
        return 0

    if args.run:
        started = time.perf_counter()
        for index, row in enumerate(rows, start=1):
            size = row["size"]
            shared.setdefault(size, size_targets(config, size, data_dir))
            result = run_one(config, row, device, shared[size], data_dir, results_dir,
                             args.overwrite)
            if result["cached"]:
                print(f"[{index:2d}/{len(rows)}] L={size} {model_name(row)} seed={row['seed']} cached")
                continue
            scores = result["summary"]
            print(f"[{index:2d}/{len(rows)}] L={size} {model_name(row):<18} seed={row['seed']} "
                  f"rho_v R² lin/quad/knn/mlp = "
                  + "/".join(f"{scores[p]['rho_v_resid']['test_r2']:.3f}" for p in PROBES)
                  + f"  |m| mlp={scores['mlp']['abs_m_resid']['test_r2']:.3f}"
                  + f"  {result['seconds']:.0f}s", flush=True)
        print(f"total {(time.perf_counter() - started) / 60:.1f} min")

    if args.summarise:
        summary = summarise(config, data_dir, results_dir)
        directory = output_dir(config, results_dir)
        directory.mkdir(parents=True, exist_ok=True)
        meta = config_io.run_metadata(config, 0, stage="6B")
        (directory / "probes_summary.json").write_text(
            json.dumps({"metadata": meta, **summary}, indent=2, default=str))
        tables = format_tables(summary)
        (directory / "probes_tables.md").write_text(tables)
        print(tables)
        figure_dir = config_io.REPO_ROOT / config["paths"]["figures"] / "stage6"
        for size, sweep in ((16, False), (32, False), (16, True)):
            print("wrote", figure_probes(summary, config, figure_dir, size, sweep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
