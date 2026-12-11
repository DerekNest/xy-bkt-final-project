"""Stage 5: what the latent codes keep, and what they throw away.

For every trained run this computes, on the held-out TEST split:

  * the latent code mu(x) and its dependence on temperature;
  * how strongly each latent dimension tracks |m|, rho_v and e, by Pearson
    correlation (linear) and mutual information (any dependence);
  * vortex preservation -- decode the reconstruction, count its vortices, and
    compare rho_v(reconstruction) with rho_v(original).  This is the central
    measurement of the project;
  * reconstruction error resolved by temperature;
  * active latent dimensions, both thresholded and threshold-free.

Per-run results are cached to ``results/analysis/`` so the figures can be
rebuilt without re-running the models.

    python -m src.analyze --estimate
    python -m src.analyze --run        # analyse all 124 runs
    python -m src.analyze --figures    # build the figures from the cache
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config_io, dataset as data_module, hardware, models, observables as ob
from .train import run_directory

OBSERVABLES = ("magnetization", "vortex_density", "energy_per_spin")


# ---------------------------------------------------------------------------
# Loading trained models
# ---------------------------------------------------------------------------

def load_trained(kind: str, size: int, beta_kl: float, seed: int, config: dict,
                 device: torch.device, results_dir: Path | None = None,
                 latent_dim: int | None = None):
    """Rebuild a trained model from its checkpoint.

    Loads the BEST-validation state, which is what ``train.py`` stores under
    ``state_dict`` (the final-epoch weights are kept separately). Stage 5 must
    analyse the model that was actually selected, not the last one trained.

    Time complexity: O(P) in the parameter count.  Space: O(P).
    """
    directory = run_directory(config, size, kind, beta_kl, seed, results_dir, latent_dim)
    if kind == "pca":
        stored = np.load(directory / "pca.npz")
        model = models.build_model("pca", size, config, latent_dim)
        model.pca.components_ = stored["components"]
        model.pca.mean_ = stored["mean"]
        model.pca.explained_variance_ratio_ = stored["explained_variance_ratio"]
        model.pca.n_components_ = stored["components"].shape[0]
        return model

    checkpoint = torch.load(directory / "model.pt", map_location=device,
                            weights_only=True)
    model = models.build_model(kind, size, config, latent_dim).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def encode_and_reconstruct(model, kind: str, theta: np.ndarray, device: torch.device,
                           batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(latent, reconstructed_angles)`` for a stack of configurations.

    The reconstruction is converted straight back to ANGLES with atan2.  That
    is the representation the vortex counter needs, and it is insensitive to
    any residual non-unit magnitude in the decoder output.

    Time complexity: O(n * N * C).  Space complexity: O(n * N).
    """
    if kind == "pca":
        inputs = data_module.encode(theta)
        latent = model.encode(inputs)
        reconstruction = model.reconstruct(inputs)
        return latent, data_module.decode(reconstruction)

    latents, angles = [], []
    for start in range(0, theta.shape[0], batch_size):
        # float32 at the device boundary: MPS has no float64 at all, and the
        # networks are float32 throughout anyway.  The angles are kept in
        # float64 on the numpy side because the plaquette winding sum is a
        # difference of four nearly-cancelling terms.
        chunk = np.ascontiguousarray(theta[start:start + batch_size], dtype=np.float32)
        chunk = torch.from_numpy(chunk).to(device)
        batch = torch.stack([torch.cos(chunk), torch.sin(chunk)], dim=1)
        latents.append(model.encode(batch).cpu().numpy())
        output = model.reconstruct(batch)
        angles.append(torch.atan2(output[:, 1], output[:, 0]).cpu().numpy())
    return np.concatenate(latents), np.concatenate(angles)


# ---------------------------------------------------------------------------
# Latent-physics association
# ---------------------------------------------------------------------------

def pearson_matrix(latent: np.ndarray, targets: dict[str, np.ndarray]) -> np.ndarray:
    """|Pearson r| between every latent dimension and every observable.

    The ABSOLUTE value is taken because the sign of a latent axis is arbitrary
    -- negating a dimension is a symmetry of both the AE and the VAE -- so the
    sign carries no information and averaging signed values over seeds would
    cancel real structure to zero.

    Returns shape (latent_dim, n_observables).  A dimension with zero variance
    (a collapsed one) yields NaN, which is propagated rather than silently
    zeroed: "undefined" and "uncorrelated" are different statements.

    Time complexity: O(latent_dim * n_obs * n).  Space: O(latent_dim * n_obs).
    """
    result = np.full((latent.shape[1], len(targets)), np.nan)
    for dim in range(latent.shape[1]):
        column = latent[:, dim]
        if np.std(column) < 1e-12:
            continue
        for index, name in enumerate(targets):
            target = targets[name]
            if np.std(target) < 1e-12:
                continue
            result[dim, index] = abs(np.corrcoef(column, target)[0, 1])
    return result


def mutual_info_matrix(latent: np.ndarray, targets: dict[str, np.ndarray],
                       n_neighbors: int, seed: int,
                       subsample: int = 5000) -> np.ndarray:
    """Mutual information between every latent dimension and every observable.

    Pearson sees only linear association.  The latent of a VAE trained on
    configurations spanning a phase transition has no reason to encode rho_v
    linearly -- a dimension could track it through any monotone or even
    non-monotone map and show |r| ~ 0 while being fully informative.  Mutual
    information catches that; reporting both is the point.

    Estimated with sklearn's k-nearest-neighbour estimator (Kraskov et al.),
    which returns a value in nats and is non-negative by construction (small
    negative estimates are clipped to 0 by sklearn itself).

    Subsampled to ``subsample`` configurations: the kNN estimator is
    O(n log n) per pair and there are 124 runs x 4 dimensions x 3 observables
    of them.  The subsample is drawn with a fixed seed so the estimate is
    reproducible.

    Time complexity: O(latent_dim * n_obs * m log m) for m = subsample.
    Space complexity: O(m * latent_dim).
    """
    from sklearn.feature_selection import mutual_info_regression

    rng = np.random.default_rng(seed)
    n_samples = latent.shape[0]
    if n_samples > subsample:
        picks = rng.choice(n_samples, subsample, replace=False)
        latent = latent[picks]
        targets = {k: v[picks] for k, v in targets.items()}

    result = np.full((latent.shape[1], len(targets)), np.nan)
    # A collapsed dimension is constant; sklearn would return 0, but 0 means
    # "independent" and the truth is "carries nothing at all".  Keep them NaN.
    live = [d for d in range(latent.shape[1]) if np.std(latent[:, d]) > 1e-12]
    if not live:
        return result
    for index, name in enumerate(targets):
        scores = mutual_info_regression(latent[:, live], targets[name],
                                        n_neighbors=n_neighbors, random_state=seed)
        for position, dim in enumerate(live):
            result[dim, index] = scores[position]
    return result


def residualise_by_temperature(values: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Subtract the per-temperature mean, leaving only within-T variation.

    This is the control that stops the analysis overclaiming.  rho_v is a steep
    monotone function of T, so ANY latent that encodes temperature will show a
    strong association with rho_v without encoding anything about vortices as
    such.  Removing the temperature-conditional mean from both the latent and
    the observable leaves the question that actually matters: at a FIXED
    temperature, where every configuration is drawn from the same equilibrium
    ensemble, does the latent still track how many vortices this particular
    configuration happens to contain?

    Time complexity: O(n + T).  Space complexity: O(n).
    """
    values = np.asarray(values, dtype=np.float64)
    out = values.copy()
    for t in np.unique(temperature):
        mask = temperature == t
        out[mask] = values[mask] - values[mask].mean(axis=0)
    return out


# ---------------------------------------------------------------------------
# The central measurement: vortex preservation
# ---------------------------------------------------------------------------

def vortex_preservation(original_rho: np.ndarray, reconstructed_rho: np.ndarray) -> dict:
    """Compare the vortex density of reconstructions with that of the originals.

    Three complementary numbers, because no single one is adequate:

    * ``slope`` -- least-squares slope of rho_v(recon) on rho_v(orig) through
      the origin.  1 means vortices are preserved on average, 0 means they are
      all gone.  Forced through the origin because a vortex-free input must
      give a vortex-free output; an intercept would be unphysical.
    * ``ratio`` -- mean(rho_recon) / mean(rho_orig), the bulk preservation
      fraction.  Insensitive to per-configuration scatter.
    * ``pearson`` -- correlation between the two.  A model could preserve the
      AVERAGE density while placing vortices at random, which would show as
      slope ~ 1 but low correlation.  Distinguishing those two failure modes
      is the point of reporting all three.

    Time complexity: O(n).  Space complexity: O(1).
    """
    original_rho = np.asarray(original_rho, dtype=np.float64)
    reconstructed_rho = np.asarray(reconstructed_rho, dtype=np.float64)
    denominator = float((original_rho**2).sum())
    slope = float((original_rho * reconstructed_rho).sum() / denominator) if denominator > 0 else np.nan
    mean_original = float(original_rho.mean())
    ratio = float(reconstructed_rho.mean() / mean_original) if mean_original > 0 else np.nan
    if np.std(original_rho) > 1e-12 and np.std(reconstructed_rho) > 1e-12:
        correlation = float(np.corrcoef(original_rho, reconstructed_rho)[0, 1])
    else:
        correlation = np.nan
    return {
        "slope": slope,
        "ratio": ratio,
        "pearson": correlation,
        "mean_original": mean_original,
        "mean_reconstructed": float(reconstructed_rho.mean()),
    }


# ---------------------------------------------------------------------------
# Per-run analysis
# ---------------------------------------------------------------------------

def analysis_path(config: dict, size: int, kind: str, beta_kl: float, seed: int,
                  results_dir: Path | None = None,
                  latent_dim: int | None = None) -> Path:
    """Cache path, mirroring run_directory's latent_dim suffix rule."""
    base = Path(results_dir or config_io.REPO_ROOT / config["paths"]["results"])
    name = (f"vae_betakl{beta_kl:g}_seed{seed}" if kind == "vae"
            else f"{kind}_seed{seed}")
    if latent_dim is not None and int(latent_dim) != int(config["models"]["latent_dim"]):
        name = f"{name}_ld{int(latent_dim)}"
    return base / "analysis" / f"L{size:02d}" / f"{name}.npz"


def analyse_run(kind: str, size: int, beta_kl: float, seed: int, config: dict,
                device: torch.device, data_dir: Path | None = None,
                results_dir: Path | None = None, overwrite: bool = False,
                latent_dim: int | None = None) -> dict:
    """Compute every Stage 5 quantity for one trained run, on the test split.

    Time complexity: O(n_test * N * C) for the forward pass, plus
    O(latent_dim * n_obs * m log m) for the mutual information.
    Space complexity: O(n_test * N).
    """
    output = analysis_path(config, size, kind, beta_kl, seed, results_dir, latent_dim)
    if output.exists() and not overwrite:
        arrays, meta = config_io.load_npz(output)
        return {**meta["summary"], "arrays": arrays, "cached": True}

    started = time.perf_counter()
    test_set = data_module.XYDataset(config, size, "test", data_dir)
    theta = test_set.angles().astype(np.float64)
    temperature = test_set.label("temperature")
    targets = {name: test_set.label(name) for name in OBSERVABLES}

    model = load_trained(kind, size, beta_kl, seed, config, device, results_dir,
                         latent_dim)
    latent, reconstructed = encode_and_reconstruct(model, kind, theta, device)

    # --- vortex preservation, the central measurement ---
    rho_original = ob.vortex_density(theta)
    rho_reconstructed = ob.vortex_density(reconstructed)
    preservation = vortex_preservation(rho_original, rho_reconstructed)

    # --- per-configuration reconstruction error, in the training units ---
    inputs = data_module.encode(theta)
    predicted = data_module.encode(reconstructed)
    sse = ((inputs - predicted) ** 2).reshape(len(theta), -1).sum(axis=1)

    # --- latent-physics association ---
    settings = config["analysis"]
    pearson = pearson_matrix(latent, targets)
    mutual_info = mutual_info_matrix(latent, targets, settings["mutual_info_neighbors"],
                                     settings["mutual_info_seed"])
    # Temperature is not one of the three required observables but it is the
    # control parameter, so it is tracked too.
    # Within-temperature control: residualise both sides against T so that a
    # latent which merely encodes temperature cannot masquerade as one that
    # encodes vortex physics.
    latent_resid = residualise_by_temperature(latent, temperature)
    targets_resid = {k: residualise_by_temperature(v, temperature)
                     for k, v in targets.items()}
    pearson_within = pearson_matrix(latent_resid, targets_resid)
    mutual_info_within = mutual_info_matrix(latent_resid, targets_resid,
                                            settings["mutual_info_neighbors"],
                                            settings["mutual_info_seed"])

    pearson_t = pearson_matrix(latent, {"temperature": temperature})[:, 0]
    mutual_info_t = mutual_info_matrix(latent, {"temperature": temperature},
                                       settings["mutual_info_neighbors"],
                                       settings["mutual_info_seed"])[:, 0]

    # --- everything resolved by temperature ---
    grid = np.unique(temperature)
    by_temperature = {
        "temperature": grid,
        "sse": np.array([sse[temperature == t].mean() for t in grid]),
        "sse_std": np.array([sse[temperature == t].std() for t in grid]),
        "rho_original": np.array([rho_original[temperature == t].mean() for t in grid]),
        "rho_reconstructed": np.array([rho_reconstructed[temperature == t].mean()
                                       for t in grid]),
        "latent_mean": np.stack([latent[temperature == t].mean(axis=0) for t in grid]),
        "latent_std": np.stack([latent[temperature == t].std(axis=0) for t in grid]),
    }

    history = json.loads((run_directory(config, size, kind, beta_kl, seed,
                                        results_dir,
                                        latent_dim) / "history.json").read_text())
    if kind == "vae":
        kl_per_dim = np.array(history["test"]["kl_per_dim"])
        active = history["test_active_dims"]
        participation = models.participation_ratio(kl_per_dim)
    else:
        kl_per_dim = np.zeros(latent.shape[1])
        active = int((latent.std(axis=0) > 1e-8).sum())
        # For non-variational models "active" means a dimension with variance;
        # the participation ratio is computed on the latent variance spectrum
        # instead of the KL spectrum, which is the closest analogue.
        participation = models.participation_ratio(latent.var(axis=0))

    summary = {
        "kind": kind, "size": size, "beta_kl": beta_kl, "seed": seed,
        "latent_dim": int(latent_dim if latent_dim is not None
                          else config["models"]["latent_dim"]),
        "effective_beta_kl": beta_kl / (2.0 * size**2) if kind == "vae" else 0.0,
        "n_test": int(len(theta)),
        "sse_mean": float(sse.mean()),
        "sse_per_site": float(sse.mean() / (2 * size**2)),
        "active_dims": int(active),
        "participation_ratio": float(participation),
        "seconds": time.perf_counter() - started,
        **{f"vortex_{k}": v for k, v in preservation.items()},
        "pearson_max": {name: float(np.nanmax(pearson[:, i])) if np.isfinite(pearson[:, i]).any()
                        else float("nan") for i, name in enumerate(OBSERVABLES)},
        "mutual_info_max": {name: float(np.nanmax(mutual_info[:, i]))
                            if np.isfinite(mutual_info[:, i]).any() else float("nan")
                            for i, name in enumerate(OBSERVABLES)},
        "pearson_within_max": {name: float(np.nanmax(pearson_within[:, i]))
                               if np.isfinite(pearson_within[:, i]).any() else float("nan")
                               for i, name in enumerate(OBSERVABLES)},
        "mutual_info_within_max": {name: float(np.nanmax(mutual_info_within[:, i]))
                                   if np.isfinite(mutual_info_within[:, i]).any() else float("nan")
                                   for i, name in enumerate(OBSERVABLES)},
        "pearson_temperature_max": float(np.nanmax(pearson_t)) if np.isfinite(pearson_t).any() else float("nan"),
        "mutual_info_temperature_max": float(np.nanmax(mutual_info_t)) if np.isfinite(mutual_info_t).any() else float("nan"),
    }

    config_io.save_npz(
        output, config, seed,
        arrays={
            "pearson": pearson, "mutual_info": mutual_info,
            "pearson_within": pearson_within, "mutual_info_within": mutual_info_within,
            "pearson_temperature": pearson_t, "mutual_info_temperature": mutual_info_t,
            "kl_per_dim": kl_per_dim,
            "rho_original": rho_original.astype(np.float32),
            "rho_reconstructed": rho_reconstructed.astype(np.float32),
            "sse": sse.astype(np.float32),
            "latent": latent.astype(np.float32),
            "temperature": temperature.astype(np.float32),
            **{f"byT_{k}": v for k, v in by_temperature.items()},
        },
        summary=summary, observables=list(OBSERVABLES),
    )
    return {**summary, "cached": False}


def all_runs(config: dict) -> list[tuple[str, int, float, int]]:
    """Every (kind, L, beta_kl, seed) in the completed sweep."""
    jobs = []
    for size in config["lattice"]["sizes"]:
        jobs.append(("pca", size, 0.0, config["seeds"]["model"][0]))
        for seed in config["seeds"]["model"]:
            jobs.append(("ae", size, 0.0, seed))
            for beta_kl in config["models"]["vae"]["beta_kl_values"]:
                jobs.append(("vae", size, float(beta_kl), seed))
    return jobs


def load_cached(config: dict, results_dir: Path | None = None) -> list[dict]:
    """Read every cached per-run analysis, with its arrays."""
    out = []
    for kind, size, beta_kl, seed in all_runs(config):
        path = analysis_path(config, size, kind, beta_kl, seed, results_dir)
        if not path.exists():
            continue
        arrays, meta = config_io.load_npz(path)
        out.append({**meta["summary"], "arrays": arrays})
    return out


# ---------------------------------------------------------------------------
# Aggregation over seeds
# ---------------------------------------------------------------------------

def aggregate(records: list[dict], key: str, kind: str, size: int,
              beta_kl: float | None = None) -> tuple[float, float]:
    """Mean and standard deviation of ``key`` over the seeds of one setting.

    The s.d. over seeds is the error bar used in every Stage 5 figure.  It is
    a spread over random initialisations, NOT a statistical error on the mean,
    and is the honest quantity here because the question is how reproducible a
    result is across training runs.

    Time complexity: O(R).  Space complexity: O(1).
    """
    matching = [r for r in records
                if r["kind"] == kind and r["size"] == size
                and (beta_kl is None or math.isclose(r["beta_kl"], beta_kl))]
    values = np.array([r[key] for r in matching], dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std())


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def figure_latent_vs_temperature(records, config, figure_dir, size):
    """fig11: latent means against T, coloured by T, across the beta_kl sweep."""
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    seed = config["seeds"]["model"][0]
    panels = [("pca", None), ("ae", None)] + [("vae", b) for b in betas]
    n_cols = 4
    n_rows = int(np.ceil(len(panels) / n_cols))
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(3.3 * n_cols, 3.0 * n_rows),
                                constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    t_bkt = config["project"]["t_bkt_reference"]

    for axis, (kind, beta_kl) in zip(axes, panels):
        match = [r for r in records if r["kind"] == kind and r["size"] == size
                 and r["seed"] == seed
                 and (beta_kl is None or math.isclose(r["beta_kl"], beta_kl))]
        if not match:
            axis.set_visible(False)
            continue
        arrays = match[0]["arrays"]
        grid = arrays["byT_temperature"]
        means = arrays["byT_latent_mean"]
        # Plot the two latent dimensions with the largest spread across T --
        # those are the ones that carry the temperature dependence.
        order = np.argsort(means.std(axis=0))[::-1]
        scatter = axis.scatter(means[:, order[0]], means[:, order[1]], c=grid,
                               cmap="coolwarm", s=22, edgecolors="k", linewidths=0.3)
        axis.plot(means[:, order[0]], means[:, order[1]], color="0.5",
                  linewidth=0.7, zorder=0)
        near = int(np.argmin(np.abs(grid - t_bkt)))
        axis.plot([means[near, order[0]]], [means[near, order[1]]], marker="*",
                  markersize=15, color="k", linestyle="none", zorder=3)
        label = "PCA" if kind == "pca" else ("AE" if kind == "ae"
                                             else rf"$\beta_{{\rm KL}}={beta_kl:g}$")
        axis.set_title(f"{label}", fontsize=10)
        axis.set_xlabel(rf"$\mu_{{{order[0]}}}$")
        axis.set_ylabel(rf"$\mu_{{{order[1]}}}$")
    for axis in axes[len(panels):]:
        axis.set_visible(False)

    bar = figure.colorbar(scatter, ax=axes.tolist(), shrink=0.6, pad=0.02)
    bar.set_label(r"$T$  [$J/k_B$]")
    figure.suptitle(f"Latent means vs temperature, $L={size}$, seed {seed}  "
                    r"(star: nearest grid point to $T_{\rm BKT}$)")
    return plotting.save(figure, figure_dir / f"fig11_latent_vs_T_L{size:02d}", config)


def figure_association(records, config, figure_dir, size):
    """fig12: Pearson and mutual information between latents and observables."""
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    pretty = {"magnetization": r"$|m|$", "vortex_density": r"$\rho_v$",
              "energy_per_spin": r"$e$"}
    figure, axes = plt.subplots(3, 3, figsize=(12, 10), constrained_layout=True)

    for col, name in enumerate(OBSERVABLES):
        for row, (metric, ylabel) in enumerate(
                [("pearson", r"max$_d$ $|r|$"),
                 ("mutual_info", r"max$_d$ MI  [nats]"),
                 ("mutual_info_within", r"max$_d$ MI  [nats]")]):
            axis = axes[row, col]
            # pearson_max / mutual_info_max are dicts keyed by observable, so
            # they are pulled out by name here rather than through aggregate(),
            # which handles scalar fields only.
            for kind, colour, style in (("pca", "#888888", ":"), ("ae", "crimson", "--")):
                values = [r[f"{metric}_max"][name] for r in records
                          if r["kind"] == kind and r["size"] == size
                          and np.isfinite(r[f"{metric}_max"][name])]
                if values:
                    axis.axhline(float(np.mean(values)), color=colour, linestyle=style,
                                 label="PCA" if kind == "pca" else "AE")
            means, spreads = [], []
            for beta_kl in betas:
                values = [r[f"{metric}_max"][name] for r in records
                          if r["kind"] == "vae" and r["size"] == size
                          and math.isclose(r["beta_kl"], beta_kl)]
                values = [v for v in values if np.isfinite(v)]
                means.append(np.mean(values) if values else np.nan)
                spreads.append(np.std(values) if values else np.nan)
            axis.errorbar(betas, means, yerr=spreads, marker="o",
                          color=plotting.SIZE_COLORS[size], label=r"$\beta$-VAE")
            axis.set_xscale("log")
            axis.set_xlabel(r"$\beta_{\rm KL}$")
            axis.set_ylabel(ylabel)
            axis.set_title(f"{pretty[name]}" if row == 0 else "")
            if row == 0 and col == 0:
                axis.legend(fontsize=8)
    axes[0, 0].set_ylabel(r"max$_d$ $|r|$" "\n(linear, raw)")
    axes[1, 0].set_ylabel(r"max$_d$ MI [nats]" "\n(any dependence, raw)")
    axes[2, 0].set_ylabel(r"max$_d$ MI [nats]" "\n(WITHIN fixed $T$)")
    for axis in axes[2]:
        axis.set_ylim(bottom=0)
    figure.suptitle(
        f"Strongest latent-observable association, $L={size}$ "
        "(mean $\\pm$ s.d. over 3 seeds)\n"
        r"Bottom row removes the temperature-conditional mean: $\rho_v$ is a steep "
        "function of $T$, so a latent that encodes only $T$\nwould look informative "
        "about vortices in the top two rows without encoding any vortex physics.")
    return plotting.save(figure, figure_dir / f"fig12_association_L{size:02d}", config)


def figure_vortex_preservation(records, config, figure_dir):
    """fig13: THE CENTRAL RESULT -- vortex preservation against beta_kl."""
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    sizes = config["lattice"]["sizes"]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)

    for metric, axis, ylabel, reference in (
            ("vortex_slope", axes[0], r"slope of $\rho_v^{\rm rec}$ on $\rho_v^{\rm orig}$", 1.0),
            ("vortex_ratio", axes[1], r"$\langle\rho_v^{\rm rec}\rangle / \langle\rho_v^{\rm orig}\rangle$", 1.0),
            ("vortex_pearson", axes[2], r"corr$(\rho_v^{\rm rec},\ \rho_v^{\rm orig})$", 1.0)):
        for size in sizes:
            style = plotting.size_style(size)
            means = [aggregate(records, metric, "vae", size, b)[0] for b in betas]
            spreads = [aggregate(records, metric, "vae", size, b)[1] for b in betas]
            axis.errorbar(betas, means, yerr=spreads, linestyle="-", **style)
            # Baselines as horizontal markers at the left edge.
            for kind, marker in (("ae", "x"), ("pca", "+")):
                value = aggregate(records, metric, kind, size)[0]
                axis.plot([betas[0] * 0.45], [value], marker=marker, markersize=8,
                          color=style["color"], linestyle="none")
        axis.axhline(reference, color="0.4", linestyle=":", linewidth=1.1)
        axis.set_xscale("log")
        axis.set_xlabel(r"$\beta_{\rm KL}$")
        axis.set_ylabel(ylabel)
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].set_title("(a) Per-configuration slope")
    axes[1].set_title("(b) Bulk density ratio")
    axes[2].set_title("(c) Per-configuration correlation")
    figure.suptitle("Vortex preservation in reconstructions "
                    r"(dotted: perfect preservation; $\times$ AE, $+$ PCA)")
    return plotting.save(figure, figure_dir / "fig13_vortex_preservation", config)


def figure_vortex_scatter(records, config, figure_dir, size):
    """fig14: rho_v(reconstruction) against rho_v(original), per beta_kl."""
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    seed = config["seeds"]["model"][0]
    panels = [("pca", None), ("ae", None)] + [("vae", b) for b in betas]
    n_cols = 4
    n_rows = int(np.ceil(len(panels) / n_cols))
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.1 * n_rows),
                                constrained_layout=True, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    limit = 0.0
    for axis, (kind, beta_kl) in zip(axes, panels):
        match = [r for r in records if r["kind"] == kind and r["size"] == size
                 and r["seed"] == seed
                 and (beta_kl is None or math.isclose(r["beta_kl"], beta_kl))]
        if not match:
            axis.set_visible(False)
            continue
        arrays = match[0]["arrays"]
        original = arrays["rho_original"]
        reconstructed = arrays["rho_reconstructed"]
        temperature = arrays["temperature"]
        limit = max(limit, float(original.max()), float(reconstructed.max()))
        axis.scatter(original, reconstructed, c=temperature, cmap="coolwarm",
                     s=3, alpha=0.35, linewidths=0)
        label = "PCA" if kind == "pca" else ("AE" if kind == "ae"
                                             else rf"$\beta_{{\rm KL}}={beta_kl:g}$")
        axis.set_title(f"{label}   slope {match[0]['vortex_slope']:.2f}", fontsize=10)
        axis.set_xlabel(r"$\rho_v$ original")
        axis.set_ylabel(r"$\rho_v$ reconstruction")
    for axis in axes[:len(panels)]:
        if axis.get_visible():
            axis.plot([0, limit], [0, limit], color="k", linestyle=":", linewidth=1)
    for axis in axes[len(panels):]:
        axis.set_visible(False)
    figure.suptitle(f"Vortex density of reconstructions, $L={size}$, seed {seed} "
                    "(dotted: perfect preservation; colour: $T$)")
    return plotting.save(figure, figure_dir / f"fig14_vortex_scatter_L{size:02d}", config)


def figure_error_vs_temperature(records, config, figure_dir):
    """fig15: reconstruction error against T, looking for a feature at T_BKT."""
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    sizes = config["lattice"]["sizes"]
    t_bkt = config["project"]["t_bkt_reference"]
    colormap = colormaps["viridis"]
    figure, axes = plt.subplots(1, len(sizes), figsize=(3.6 * len(sizes), 3.8),
                                constrained_layout=True)
    axes = np.atleast_1d(axes)

    for axis, size in zip(axes, sizes):
        for index, beta_kl in enumerate(betas):
            match = [r for r in records if r["kind"] == "vae" and r["size"] == size
                     and math.isclose(r["beta_kl"], beta_kl)]
            if not match:
                continue
            grid = match[0]["arrays"]["byT_temperature"]
            stack = np.stack([r["arrays"]["byT_sse"] for r in match])
            per_site = stack / (2 * size**2)
            axis.plot(grid, per_site.mean(axis=0),
                      color=colormap(index / max(1, len(betas) - 1)),
                      label=rf"$\beta_{{\rm KL}}={beta_kl:g}$")
        for kind, colour, style in (("ae", "crimson", "--"), ("pca", "#888888", ":")):
            match = [r for r in records if r["kind"] == kind and r["size"] == size]
            if match:
                grid = match[0]["arrays"]["byT_temperature"]
                stack = np.stack([r["arrays"]["byT_sse"] for r in match]) / (2 * size**2)
                axis.plot(grid, stack.mean(axis=0), color=colour, linestyle=style,
                          label=kind.upper())
        plotting.mark_t_bkt(axis, t_bkt, label=(size == sizes[0]))
        axis.set_xlabel(r"$T$  [$J/k_B$]")
        axis.set_ylabel("squared error per spin component")
        axis.set_title(f"$L={size}$")
    axes[0].legend(fontsize=6.5, ncol=2)
    figure.suptitle("Reconstruction error resolved by temperature")
    return plotting.save(figure, figure_dir / "fig15_error_vs_temperature", config)


def figure_active_dimensions(records, config, figure_dir):
    """fig16: active dimensions vs beta_kl, raw and in effective units."""
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    sizes = config["lattice"]["sizes"]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    for size in sizes:
        style = plotting.size_style(size)
        pr = [aggregate(records, "participation_ratio", "vae", size, b) for b in betas]
        ad = [aggregate(records, "active_dims", "vae", size, b) for b in betas]
        axes[0].errorbar(betas, [p[0] for p in pr], yerr=[p[1] for p in pr],
                         linestyle="-", **style)
        axes[1].errorbar(betas, [a[0] for a in ad], yerr=[a[1] for a in ad],
                         linestyle="-", **style)
        effective = [b / (2 * size**2) for b in betas]
        axes[2].errorbar(effective, [p[0] for p in pr], yerr=[p[1] for p in pr],
                         linestyle="-", **style)

    for axis in axes:
        axis.set_xscale("log")
        axis.set_ylim(-0.2, config["models"]["latent_dim"] + 0.3)
    axes[0].set_xlabel(r"$\beta_{\rm KL}$")
    axes[0].set_ylabel(r"participation ratio $(\sum\kappa)^2/\sum\kappa^2$")
    axes[0].set_title("(a) Effective active dimensions")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel(r"$\beta_{\rm KL}$")
    axes[1].set_ylabel(f"dimensions with KL > {config['models']['vae']['active_kl_threshold']} nats")
    axes[1].set_title("(b) Thresholded count (as specified)")
    axes[2].set_xlabel(r"effective $\beta_{\rm KL}/(2L^2)$")
    axes[2].set_ylabel(r"participation ratio")
    axes[2].set_title("(c) Same data vs effective $\\beta$:\ndo the sizes collapse?")
    figure.suptitle("Posterior collapse against regularisation strength "
                    "(mean $\\pm$ s.d. over 3 seeds)")
    return plotting.save(figure, figure_dir / "fig16_active_dimensions", config)


def figure_finite_size(records, config, figure_dir):
    """fig17: finite-size trends -- the key metrics against L."""
    import matplotlib.pyplot as plt
    from matplotlib import colormaps
    from . import plotting
    plotting.apply_style(config)

    betas = config["models"]["vae"]["beta_kl_values"]
    sizes = config["lattice"]["sizes"]
    colormap = colormaps["viridis"]
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)

    for index, beta_kl in enumerate(betas):
        colour = colormap(index / max(1, len(betas) - 1))
        label = rf"$\beta_{{\rm KL}}={beta_kl:g}$"
        for axis, metric in ((axes[0], "vortex_slope"),
                             (axes[1], "sse_per_site"),
                             (axes[2], "participation_ratio")):
            means = [aggregate(records, metric, "vae", s, beta_kl)[0] for s in sizes]
            spreads = [aggregate(records, metric, "vae", s, beta_kl)[1] for s in sizes]
            axis.errorbar(sizes, means, yerr=spreads, marker="o", color=colour,
                          label=label if axis is axes[0] else None)
    for kind, colour, style in (("ae", "crimson", "--"), ("pca", "#888888", ":")):
        for axis, metric in ((axes[0], "vortex_slope"), (axes[1], "sse_per_site"),
                             (axes[2], "participation_ratio")):
            values = [aggregate(records, metric, kind, s)[0] for s in sizes]
            axis.plot(sizes, values, color=colour, linestyle=style, marker="s",
                      markersize=4, label=kind.upper() if axis is axes[0] else None)

    axes[0].axhline(1.0, color="0.4", linestyle=":", linewidth=1)
    axes[0].set_ylabel(r"vortex slope")
    axes[0].set_title("(a) Vortex preservation")
    axes[0].legend(fontsize=6.5, ncol=2)
    axes[1].set_ylabel("squared error per spin component")
    axes[1].set_title("(b) Reconstruction error")
    axes[2].set_ylabel("participation ratio")
    axes[2].set_title("(c) Active dimensions")
    for axis in axes:
        axis.set_xlabel(r"$L$")
        axis.set_xticks(sizes)
    figure.suptitle("Finite-size trends (mean $\\pm$ s.d. over 3 seeds)")
    return plotting.save(figure, figure_dir / "fig17_finite_size", config)


def figure_reconstruction_examples(records, config, figure_dir, size, data_dir=None):
    """fig18: original configurations beside their reconstructions.

    The evidence for the central negative result.  The summary statistics say
    reconstructions contain essentially no vortices; this shows what that
    actually means -- the decoder emits a smooth, slowly varying field with the
    defects removed, not a noisy or broken one.

    Time complexity: O(n_panels * N).  Space complexity: O(N).
    """
    import matplotlib.pyplot as plt
    import torch

    from . import plotting
    plotting.apply_style(config)

    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    test_set = data_module.XYDataset(config, size, "test", data_dir)
    temperature = test_set.label("temperature")
    theta_all = test_set.angles().astype(np.float64)

    # One configuration from just above T_BKT, where bound pairs are unbinding
    # and the defect structure is the whole story.
    target = 1.10
    candidates = np.flatnonzero(np.isclose(temperature, temperature[
        np.argmin(np.abs(temperature - target))]))
    pick = int(candidates[len(candidates) // 2])
    theta = theta_all[pick:pick + 1]

    seed = config["seeds"]["model"][0]
    panels = [("original", None)] + [("pca", None), ("ae", None)] + [
        ("vae", b) for b in (0.01, 1.0, 10.0, 100.0)]
    figure, axes = plt.subplots(1, len(panels),
                                figsize=(2.9 * len(panels), 3.4),
                                constrained_layout=True)

    for axis, (kind, beta_kl) in zip(axes, panels):
        if kind == "original":
            field = theta[0]
            label = "original"
        else:
            model = load_trained(kind, size, beta_kl or 0.0, seed, config, device)
            _, reconstructed = encode_and_reconstruct(model, kind, theta, device)
            field = reconstructed[0]
            label = ("PCA" if kind == "pca" else "AE" if kind == "ae"
                     else rf"$\beta_{{\rm KL}}={beta_kl:g}$")

        windings = ob.vortex_field(field)[0]
        rows, cols = np.mgrid[0:size, 0:size]
        axis.quiver(cols, rows, np.cos(field), np.sin(field),
                    np.mod(field, 2 * math.pi), cmap="twilight",
                    clim=(0, 2 * math.pi), pivot="mid", scale=size * 1.5,
                    width=0.005, headwidth=3)
        for charge, colour, marker in ((1, "#D62728", "o"), (-1, "#1F77B4", "s")):
            found = np.argwhere(windings == charge)
            if found.size:
                axis.scatter(found[:, 1] + 0.5, found[:, 0] + 0.5, s=70,
                             facecolors="none", edgecolors=colour,
                             linewidths=1.5, marker=marker, zorder=3)
        n_defects = int(np.abs(windings).sum())
        axis.set_title(f"{label}\n{n_defects} defects, "
                       rf"$\rho_v={n_defects / size**2:.4f}$", fontsize=10)
        axis.set_xlim(-1, size); axis.set_ylim(-1, size)
        axis.set_aspect("equal"); axis.set_xticks([]); axis.set_yticks([])
        axis.grid(False)

    figure.suptitle(f"One test configuration at $T={target}$ and its "
                    f"reconstructions, $L={size}$  "
                    "(red circles: vortex, blue squares: antivortex)")
    return plotting.save(figure, figure_dir / f"fig18_reconstructions_L{size:02d}", config)


def linear_r2(latent: np.ndarray, target: np.ndarray) -> float:
    """Fraction of a target's variance linearly decodable from the latent code.

    An ordinary least-squares fit of ``target`` on all latent dimensions plus
    an intercept.  Used to ask what the code actually spends its capacity on,
    which the per-dimension correlations cannot answer: the global
    magnetisation VECTOR is a two-dimensional quantity, so no single latent
    dimension need correlate with it even when the code determines it exactly.

    Time complexity: O(n * d^2).  Space complexity: O(n * d).
    """
    design = np.column_stack([latent, np.ones(len(latent))])
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    denominator = float(((target - target.mean()) ** 2).sum())
    if denominator <= 0:
        return float("nan")
    return float(1.0 - (residual**2).sum() / denominator)


def figure_what_the_latent_encodes(records, config, figure_dir, size, data_dir=None):
    """fig19: what the latent spends its capacity on, against beta_kl.

    The explanatory figure for the whole study.  The dominant variance in the
    dataset is the global spin ORIENTATION (m_x, m_y), which is pure O(2)
    symmetry and carries no physics -- every orientation is equally likely at
    every temperature.  |m| and T are the physically meaningful scalars.  This
    shows which of the two the code chooses as regularisation tightens.

    Time complexity: O(runs * n_test * N * C).  Space: O(n_test * N).
    """
    import matplotlib.pyplot as plt
    import torch

    from . import plotting
    plotting.apply_style(config)

    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    test_set = data_module.XYDataset(config, size, "test", data_dir)
    theta = test_set.angles().astype(np.float64)
    temperature = test_set.label("temperature")
    m_x = np.cos(theta).mean(axis=(1, 2))
    m_y = np.sin(theta).mean(axis=(1, 2))
    targets = {
        "orientation $(m_x, m_y)$": None,   # handled as the mean of the two fits
        "$|m|$": np.sqrt(m_x**2 + m_y**2),
        "$T$": temperature,
        r"$\rho_v$": test_set.label("vortex_density"),
    }

    betas = config["models"]["vae"]["beta_kl_values"]
    seeds = config["seeds"]["model"]
    figure, axis = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    colours = {"orientation $(m_x, m_y)$": "#444444", "$|m|$": "#0072B2",
               "$T$": "#D55E00", r"$\rho_v$": "#009E73"}

    curves = {name: ([], []) for name in targets}
    for beta_kl in betas:
        per_target = {name: [] for name in targets}
        for seed in seeds:
            model = load_trained("vae", size, beta_kl, seed, config, device)
            latent, _ = encode_and_reconstruct(model, "vae", theta, device)
            per_target["orientation $(m_x, m_y)$"].append(
                0.5 * (linear_r2(latent, m_x) + linear_r2(latent, m_y)))
            for name, target in targets.items():
                if target is not None:
                    per_target[name].append(linear_r2(latent, target))
        for name in targets:
            curves[name][0].append(np.mean(per_target[name]))
            curves[name][1].append(np.std(per_target[name]))

    for name in targets:
        axis.errorbar(betas, curves[name][0], yerr=curves[name][1], marker="o",
                      color=colours[name], label=name)
    axis.set_xscale("log")
    axis.set_xlabel(r"$\beta_{\rm KL}$")
    axis.set_ylabel(r"linear $R^2$ from the 4-dimensional latent code")
    axis.set_ylim(-0.05, 1.05)
    axis.legend(title="decoding target")
    axis.set_title(f"What the latent code spends its capacity on, $L={size}$\n"
                   "(orientation is pure O(2) symmetry and carries no physics)")
    return plotting.save(figure, figure_dir / f"fig19_latent_content_L{size:02d}", config)


def pca_capacity_curve(config: dict, size: int, components: list[int] | None = None,
                       n_train: int = 8000, n_test: int = 3000,
                       data_dir: Path | None = None, seed: int = 0) -> dict:
    """Vortex preservation as a function of the number of PCA components.

    Added after external review, and it answers the capacity question far more
    cheaply than training does.  PCA with k components can be evaluated for
    EVERY k from one fit, and at k = 2N it reconstructs exactly, so the curve
    is anchored at both ends: slope 0 for a useless code and exactly 1.0 for a
    complete one.  That turns "does the slope climb or saturate with latent
    dimension?" from an extrapolation off two points into a measured curve.

    It also sets a quantitative expectation for the neural sweep: if the
    autoencoders keep tracking PCA, their slope at latent_dim = k is predicted
    before a single epoch is trained.

    The test subsample is drawn at random across the whole split, NOT sliced
    off the front -- the split is ordered by temperature, so the first n
    configurations are the coldest and nearly vortex-free.

    Time complexity: O(n_train * D * k_max) for the fit.  Space: O(n * D).
    """
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(seed)
    n_sites = size * size
    n_features = 2 * n_sites

    train_set = data_module.XYDataset(config, size, "train", data_dir)
    test_set = data_module.XYDataset(config, size, "test", data_dir)
    train_pick = rng.choice(len(train_set), min(n_train, len(train_set)), replace=False)
    test_pick = rng.choice(len(test_set), min(n_test, len(test_set)), replace=False)

    train_matrix = data_module.encode(train_set.angles()[train_pick]
                                      ).reshape(len(train_pick), -1).astype(np.float64)
    test_angles = test_set.angles()[test_pick].astype(np.float64)
    test_matrix = data_module.encode(test_angles).reshape(len(test_pick), -1).astype(np.float64)
    rho_original = ob.vortex_density(test_angles)

    k_max = min(n_features, len(train_pick))
    pca = PCA(n_components=k_max, random_state=seed).fit(train_matrix)
    basis, mean = pca.components_, pca.mean_
    scores = (test_matrix - mean) @ basis.T

    if components is None:
        components = [k for k in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
                      if k <= k_max]
    rows = []
    for k in components:
        flat = scores[:, :k] @ basis[:k] + mean
        field = flat.reshape(len(test_pick), 2, size, size)
        angles = data_module.decode(models.normalise_spins_numpy(field))
        preservation = vortex_preservation(rho_original, ob.vortex_density(angles))
        rows.append({
            "k": int(k),
            "slope": preservation["slope"],
            "ratio": preservation["ratio"],
            "sse_per_site": float(((test_matrix - flat) ** 2).sum(axis=1).mean() / n_features),
            "explained_variance": float(pca.explained_variance_ratio_[:k].sum()),
            **{f"vortex_{key}": value for key, value
               in ob.match_vortices(test_angles, angles).items()},
        })
    return {"size": size, "n_features": n_features, "rows": rows}


def vortex_removal_cost(config: dict, size: int, steps: tuple[int, ...] = (1, 3, 10, 30),
                        n_test: int = 4000, data_dir: Path | None = None,
                        seed: int = 0) -> dict:
    """What deleting the vortices costs in the training objective's own units.

    Added after external review.  The claim "the MSE objective does not care
    about vortices" was originally an inference from the models failing; this
    measures it directly.  A zero-temperature quench removes most defects, and
    the squared error between a configuration and its quenched version is
    exactly what the objective would charge for deleting them.  If that price
    is below the error the trained models already incur, the objective is
    literally indifferent -- it has larger errors to fix first.

    Resolved by temperature band as well, because the cost is not uniform: a
    bound pair below T_BKT is a local distortion and nearly free, while a free
    vortex above T_BKT distorts the phase field over a long range and is not.

    Time complexity: O(steps * n * N).  Space complexity: O(n * N).
    """
    rng = np.random.default_rng(seed)
    n_sites = size * size
    test_set = data_module.XYDataset(config, size, "test", data_dir)
    pick = rng.choice(len(test_set), min(n_test, len(test_set)), replace=False)
    theta = test_set.angles()[pick].astype(np.float64)
    temperature = test_set.label("temperature")[pick]
    t_bkt = config["project"]["t_bkt_reference"]

    def cost(original: np.ndarray, relaxed: np.ndarray) -> float:
        squared = ((np.cos(original) - np.cos(relaxed)) ** 2
                   + (np.sin(original) - np.sin(relaxed)) ** 2)
        return float(squared.sum(axis=(1, 2)).mean() / (2 * n_sites))

    overall = []
    for n_steps in steps:
        relaxed = ob.relax_to_zero_temperature(theta, n_steps)
        overall.append({
            "steps": int(n_steps),
            "rho_remaining": float(ob.vortex_density(relaxed).mean()),
            "sse_per_site": cost(theta, relaxed),
        })

    bands = []
    relaxed = ob.relax_to_zero_temperature(theta, 10)
    for low, high, name in ((0.0, 0.85, "below T_BKT"),
                            (0.85, 1.00, "near T_BKT"),
                            (1.00, 10.0, "above T_BKT")):
        mask = (temperature >= low) & (temperature < high)
        if mask.sum() < 50:
            continue
        bands.append({
            "band": name,
            "n": int(mask.sum()),
            "rho_original": float(ob.vortex_density(theta[mask]).mean()),
            "sse_per_site": cost(theta[mask], relaxed[mask]),
        })

    return {"size": size, "t_bkt": t_bkt,
            "rho_original": float(ob.vortex_density(theta).mean()),
            "by_steps": overall, "by_band": bands}


def figure_capacity_curve(config: dict, figure_dir: Path, sizes=(16, 32),
                          data_dir: Path | None = None):
    """fig20: PCA vortex preservation against number of components.

    Time complexity: dominated by the PCA fits.  Space: O(n * D).
    """
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for size in sizes:
        style = plotting.size_style(size)
        curve = pca_capacity_curve(config, size, data_dir=data_dir)
        ks = [row["k"] for row in curve["rows"]]
        axes[0].plot(ks, [row["slope"] for row in curve["rows"]], linestyle="-", **style)
        fraction = [k / curve["n_features"] for k in ks]
        axes[1].plot(fraction, [row["slope"] for row in curve["rows"]],
                     linestyle="-", **style)
        axes[0].annotate(f"$2N={curve['n_features']}$", (ks[-1], 1.0),
                         textcoords="offset points", xytext=(-8, 6),
                         fontsize=7, ha="right", color=style["color"])

    # The latent dimensions actually trained, for orientation.
    for axis in (axes[0],):
        for ld in (4, 8, 16, 32, 64):
            axis.axvline(ld, color="0.85", linewidth=0.7, zorder=0)
    axes[0].axvspan(4, 64, color="0.93", zorder=-1, label="trained latent dims")

    for axis, xlabel in ((axes[0], "number of PCA components $k$"),
                         (axes[1], "$k / 2N$  (fraction of full dimensionality)")):
        axis.axhline(1.0, color="0.4", linestyle=":", linewidth=1)
        axis.set_xscale("log")
        axis.set_xlabel(xlabel)
        axis.set_ylabel(r"vortex slope $\rho_v^{\rm rec}$ on $\rho_v^{\rm orig}$")
        axis.set_ylim(-0.03, 1.05)
        axis.legend(fontsize=8)
    axes[0].set_title("(a) Against component count")
    axes[1].set_title("(b) Against fraction of full dimensionality")
    figure.suptitle("How many linear dimensions do the vortices actually need?\n"
                    "(PCA is exact at $k=2N$, so the curve is anchored at 1.0)")
    return plotting.save(figure, figure_dir / "fig20_capacity_curve", config)


def latent_dim_results(config: dict, size: int, latent_dims: list[int],
                       beta_kl: float = 1.0, data_dir: Path | None = None,
                       results_dir: Path | None = None,
                       n_test: int = 3000, seed: int = 0) -> list[dict]:
    """Vortex preservation against latent dimension, for the follow-up sweep.

    Evaluated on a temperature-stratified random subsample of the test split --
    never a leading slice, since the split is ordered by temperature and its
    head is nearly vortex-free.

    Time complexity: O(runs * n_test * N * C).  Space complexity: O(n_test * N).
    """
    import torch
    from .train import run_directory

    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    test_set = data_module.XYDataset(config, size, "test", data_dir)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(test_set), min(n_test, len(test_set)), replace=False)
    theta = test_set.angles()[pick].astype(np.float64)
    rho_original = ob.vortex_density(theta)

    rows = []
    for latent_dim in latent_dims:
        for kind in ("pca", "ae", "vae"):
            for run_seed in config["seeds"]["model"]:
                if kind == "pca" and run_seed != config["seeds"]["model"][0]:
                    continue
                effective_beta = beta_kl if kind == "vae" else 0.0
                directory = run_directory(config, size, kind, effective_beta,
                                          run_seed, results_dir, latent_dim)
                if not (directory / "history.json").exists():
                    continue
                model = load_trained(kind, size, effective_beta, run_seed, config,
                                     device, results_dir, latent_dim)
                _, reconstructed = encode_and_reconstruct(model, kind, theta, device)
                rho_reconstructed = ob.vortex_density(reconstructed)
                rows.append({
                    "latent_dim": latent_dim, "kind": kind, "seed": run_seed,
                    **vortex_preservation(rho_original, rho_reconstructed),
                    **{f"match_{k}": v for k, v
                       in ob.match_vortices(theta, reconstructed).items()},
                })
    return rows


def figure_latent_dim_sweep(config: dict, figure_dir: Path, size: int = 16,
                            latent_dims=(4, 8, 16, 32, 64),
                            data_dir: Path | None = None,
                            results_dir: Path | None = None):
    """fig21: the follow-up result -- vortex preservation vs latent dimension,
    with the PCA capacity curve as the predicted reference.

    Time complexity: dominated by latent_dim_results.  Space: O(n_test * N).
    """
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.apply_style(config)

    rows = latent_dim_results(config, size, list(latent_dims), data_dir=data_dir,
                              results_dir=results_dir)
    curve = pca_capacity_curve(config, size, data_dir=data_dir)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    styles = {"ae": ("crimson", "o", "AE"), "vae": ("#0072B2", "s", r"$\beta$-VAE ($\beta_{\rm KL}=1$)"),
              "pca": ("#888888", "^", "PCA (matched $k$)")}
    for kind, (colour, marker, label) in styles.items():
        xs, means, spreads = [], [], []
        for latent_dim in latent_dims:
            values = [r["slope"] for r in rows
                      if r["kind"] == kind and r["latent_dim"] == latent_dim]
            if not values:
                continue
            xs.append(latent_dim)
            means.append(np.mean(values))
            spreads.append(np.std(values))
        if xs:
            axes[0].errorbar(xs, means, yerr=spreads, marker=marker, color=colour,
                             label=label)

    full = [(row["k"], row["slope"]) for row in curve["rows"]]
    axes[0].plot([k for k, _ in full], [v for _, v in full], color="0.5",
                 linestyle="--", linewidth=1.2,
                 label=r"PCA, full curve to $k=2N$")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("latent dimension")
    axes[0].set_ylabel(r"vortex slope")
    axes[0].set_title(f"(a) Trained models vs the linear bound, $L={size}$")
    axes[0].legend(fontsize=8)

    # Panel (b): the same, zoomed to the trained range, to show whether the
    # autoencoders beat the linear baseline at matched width.
    for kind, (colour, marker, label) in styles.items():
        xs, means, spreads = [], [], []
        for latent_dim in latent_dims:
            values = [r["slope"] for r in rows
                      if r["kind"] == kind and r["latent_dim"] == latent_dim]
            if not values:
                continue
            xs.append(latent_dim)
            means.append(np.mean(values))
            spreads.append(np.std(values))
        if xs:
            axes[1].errorbar(xs, means, yerr=spreads, marker=marker, color=colour,
                             label=label)
    axes[1].set_xscale("log")
    # Label only the trained widths: the default log ticks (4x10^0, 3x10^1 ...)
    # overlap on this short range.
    axes[1].set_xticks(latent_dims_all := sorted({4, *config["models"]["latent_dim_sweep"]}))
    axes[1].set_xticklabels([str(d) for d in latent_dims_all])
    axes[1].minorticks_off()
    axes[1].set_xlabel("latent dimension")
    axes[1].set_ylabel(r"vortex slope")
    axes[1].set_title("(b) Trained range only")
    axes[1].legend(fontsize=8)
    figure.suptitle("Does more latent capacity bring the vortices back?")
    path = plotting.save(figure, figure_dir / f"fig21_latent_dim_sweep_L{size:02d}", config)
    return path, rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--figure-dir", default=None)
    parser.add_argument("--run", action="store_true", help="analyse every run")
    parser.add_argument("--figures", action="store_true", help="build figures from cache")
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)

    config = config_io.load_config(args.config)
    device = torch.device(hardware.detect_device(config["compute"]["device"]))
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None
    figure_dir = Path(args.figure_dir or config_io.REPO_ROOT / config["paths"]["figures"])

    jobs = all_runs(config)
    if args.sizes:
        jobs = [j for j in jobs if j[1] in args.sizes]

    if args.estimate:
        kind, size, beta_kl, seed = next(j for j in jobs if j[1] == max(config["lattice"]["sizes"]))
        started = time.perf_counter()
        analyse_run(kind, size, beta_kl, seed, config, device, data_dir,
                    results_dir, overwrite=True)
        per_run = time.perf_counter() - started
        print(f"one L={size} run took {per_run:.1f}s")
        print(f"{len(jobs)} runs -> estimated {per_run * len(jobs) / 60:.1f} min "
              "(smaller L are faster, so this is an upper bound)")
        return 0

    if args.run:
        print(f"analysing {len(jobs)} runs on {device}")
        started = time.perf_counter()
        for index, (kind, size, beta_kl, seed) in enumerate(jobs, start=1):
            result = analyse_run(kind, size, beta_kl, seed, config, device,
                                 data_dir, results_dir, args.overwrite)
            tag = ("cached" if result.get("cached") else f"{result['seconds']:.1f}s")
            name = kind if kind != "vae" else f"vae b={beta_kl:g}"
            print(f"[{index:3d}/{len(jobs)}] L={size:2d} {name:<12} seed={seed}  "
                  f"slope={result['vortex_slope']:.3f} "
                  f"ratio={result['vortex_ratio']:.3f} "
                  f"PR={result['participation_ratio']:.2f}  {tag}", flush=True)
        print(f"total {(time.perf_counter() - started) / 60:.1f} min")

    if args.figures:
        records = load_cached(config, results_dir)
        print(f"loaded {len(records)} cached analyses")
        written = [figure_capacity_curve(config, figure_dir, data_dir=data_dir),
                   figure_vortex_preservation(records, config, figure_dir),
                   figure_error_vs_temperature(records, config, figure_dir),
                   figure_active_dimensions(records, config, figure_dir),
                   figure_finite_size(records, config, figure_dir)]
        for size in (16, 32):
            written.append(figure_what_the_latent_encodes(records, config, figure_dir,
                                                          size, data_dir))
            written.append(figure_reconstruction_examples(records, config, figure_dir,
                                                          size, data_dir))
            written.append(figure_latent_vs_temperature(records, config, figure_dir, size))
            written.append(figure_association(records, config, figure_dir, size))
            written.append(figure_vortex_scatter(records, config, figure_dir, size))
        for path in written:
            print(f"  {path.relative_to(config_io.REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
