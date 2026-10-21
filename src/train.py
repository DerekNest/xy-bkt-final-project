"""CLI: train PCA, the autoencoder and the beta-VAE over the beta_kl sweep.

Every run is fully determined by ``(kind, L, beta_kl, seed)`` plus config.yaml.
Architecture, optimiser, learning rate, batch size and epoch count are read
from the config and never varied inside the sweep, so beta_kl (and the seed)
is the only thing that changes.

    python -m src.train --estimate                 # benchmark and cost the sweep
    python -m src.train --demo --sizes 16          # Stage 3: one L, all beta_kl
    python -m src.train --sizes 8 16 24 32         # Stage 4: the full sweep
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config_io, dataset as data_module, hardware, models


def run_directory(config: dict, size: int, kind: str, beta_kl: float,
                  seed: int, results_dir: Path | None = None,
                  latent_dim: int | None = None) -> Path:
    """Canonical output directory for one run.

    The latent dimension appears in the path ONLY when it differs from the
    configured default.  That keeps every Stage 3-5 path byte-identical to
    what is already on disk, while making it impossible for a follow-up run at
    a different latent_dim to collide with -- or be silently skipped in favour
    of -- an existing one.  Without this the latent_dim sweep would have
    quietly reported the latent_dim = 4 results back at us.
    """
    base = Path(results_dir or config_io.REPO_ROOT / config["paths"]["results"])
    if kind == "vae":
        name = f"vae_betakl{beta_kl:g}_seed{seed}"
    else:
        name = f"{kind}_seed{seed}"
    default_latent = config["models"]["latent_dim"]
    if latent_dim is not None and int(latent_dim) != int(default_latent):
        name = f"{name}_ld{int(latent_dim)}"
    return base / "models" / f"L{size:02d}" / name


def load_angles(config: dict, size: int, split: str, device: torch.device,
                data_dir: Path | None = None) -> torch.Tensor:
    """Load one split's angles onto the compute device as a float32 tensor.

    Angles rather than the encoded channels are moved to the device: the
    (cos, sin) pair is built per batch, which costs two cheap elementwise
    transcendentals and halves the resident memory (183 MB instead of 367 MB
    for the L=32 training split).  It also avoids a Python-level DataLoader,
    whose per-item overhead would dominate a model this small.

    Time complexity: O(n*N).  Space complexity: O(n*N) on the device.
    """
    piece = data_module.XYDataset(config, size, split, data_dir)
    return torch.from_numpy(np.ascontiguousarray(piece.angles())).to(device)


def encode_batch(theta: torch.Tensor) -> torch.Tensor:
    """(n, L, L) angles -> (n, 2, L, L) two-channel input, on device."""
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=1)


@torch.no_grad()
def evaluate(model, theta: torch.Tensor, beta_kl: float, batch_size: int) -> dict:
    """Mean loss terms over a split, in the same normalisation as training.

    Time complexity: O(n * N * C).  Space complexity: O(batch_size * N * C).
    """
    model.eval()
    device = theta.device
    n_samples = theta.shape[0]
    # Accumulated as device tensors, not Python floats: calling float() on a
    # tensor forces a device->host synchronisation, and doing that three times
    # per batch serialises the whole pipeline.  One sync at the end instead.
    totals = {key: torch.zeros((), device=device)
              for key in ("loss", "reconstruction", "kl")}
    kl_per_dim = torch.zeros(model.latent_dim, device=device)

    for start in range(0, n_samples, batch_size):
        batch = encode_batch(theta[start:start + batch_size])
        outputs = model(batch)
        terms = model.loss(batch, outputs, beta_kl)
        weight = batch.shape[0]
        for key in totals:
            totals[key] += terms[key].detach() * weight
        kl_per_dim += terms["kl_per_dim"].detach() * weight

    result = {key: float(value / n_samples) for key, value in totals.items()}
    result["kl_per_dim"] = (kl_per_dim / n_samples).cpu().numpy().tolist()
    return result


def train_neural(kind: str, size: int, beta_kl: float, seed: int, config: dict,
                 device: torch.device, data_dir: Path | None = None,
                 results_dir: Path | None = None, epochs: int | None = None,
                 overwrite: bool = False, progress: bool = False,
                 latent_dim: int | None = None) -> dict:
    """Train one AE or beta-VAE run end to end and write its history.

    Time complexity: O(epochs * n_train * N * C).
    Space complexity: O(n_train * N) on the device for the angles.
    """
    out_dir = run_directory(config, size, kind, beta_kl, seed, results_dir, latent_dim)
    history_path = out_dir / "history.json"
    if history_path.exists() and not overwrite:
        return {**json.loads(history_path.read_text()), "skipped": True}

    latent_dim = int(latent_dim if latent_dim is not None
                     else config["models"]["latent_dim"])
    settings = config["training"]
    epochs = epochs if epochs is not None else settings["epochs"]
    batch_size = settings["batch_size"]
    threshold = config["models"]["vae"]["active_kl_threshold"]

    # Seed everything from (model seed, kind, L, beta_kl) so that a run's
    # initialisation depends on its own identity and nothing else -- adding a
    # beta_kl to the sweep cannot change any other run.
    run_seed = config_io.derive_seed(seed, "model", kind, size, beta_kl,
                                     latent_dim) % (2**31)
    torch.manual_seed(run_seed)
    np.random.seed(run_seed % (2**32))

    model = models.build_model(kind, size, config, latent_dim).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])

    train_theta = load_angles(config, size, "train", device, data_dir)
    val_theta = load_angles(config, size, "val", device, data_dir)
    n_train = train_theta.shape[0]

    generator = torch.Generator(device="cpu").manual_seed(run_seed)
    history: list[dict] = []
    started = time.perf_counter()
    # Best-validation checkpointing.  Every run still trains for the SAME fixed
    # number of epochs -- this is not early stopping, and nothing about the
    # optimisation changes.  It only decides which of the epochs is kept, by a
    # rule applied identically to every run in the sweep.  It matters because
    # the Stage 3 probe showed validation loss bottoming out around epoch 20
    # and then degrading: keeping the final epoch would hand Stage 5 a model
    # measurably worse than the one training actually found.
    best_val = float("inf")
    best_epoch = -1
    best_state: dict | None = None

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(n_train, generator=generator).to(device)
        # Device-side accumulators: see the note in evaluate().  Summing into
        # Python floats here would force three synchronisations per batch and
        # dominates the step time for a model this small.
        epoch_totals = {key: torch.zeros((), device=device)
                        for key in ("loss", "reconstruction", "kl")}

        for start in range(0, n_train, batch_size):
            indices = permutation[start:start + batch_size]
            batch = encode_batch(train_theta[indices])

            outputs = model(batch)
            terms = model.loss(batch, outputs, beta_kl)

            optimiser.zero_grad(set_to_none=True)
            terms["loss"].backward()
            if settings["grad_clip_norm"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               settings["grad_clip_norm"])
            optimiser.step()

            weight = batch.shape[0]
            for key in epoch_totals:
                epoch_totals[key] += terms[key].detach() * weight

        epoch_totals = {key: float(value / n_train)
                        for key, value in epoch_totals.items()}

        validation = evaluate(model, val_theta, beta_kl, batch_size)
        record = {
            "epoch": epoch,
            "train_loss": epoch_totals["loss"],
            "train_reconstruction": epoch_totals["reconstruction"],
            "train_kl": epoch_totals["kl"],
            "val_loss": validation["loss"],
            "val_reconstruction": validation["reconstruction"],
            "val_kl": validation["kl"],
            "val_kl_per_dim": validation["kl_per_dim"],
            "active_dims": models.active_dimensions(validation["kl_per_dim"], threshold),
            "participation_ratio": models.participation_ratio(validation["kl_per_dim"]),
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(record)
        if validation["loss"] < best_val:
            best_val = validation["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if progress and (epoch % 10 == 0 or epoch == epochs - 1):
            print(f"    epoch {epoch:3d}  train {record['train_loss']:9.3f}  "
                  f"val {record['val_loss']:9.3f}  "
                  f"recon {record['val_reconstruction']:8.3f}  "
                  f"KL {record['val_kl']:7.3f}  active {record['active_dims']}",
                  flush=True)

    elapsed = time.perf_counter() - started
    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Test metrics are reported for the checkpoint that will actually be used
    # downstream (the best-validation one), and for the last epoch as well, so
    # the cost of the selection rule is visible rather than hidden.
    test_theta = load_angles(config, size, "test", device, data_dir)
    test_at_final = evaluate(model, test_theta, beta_kl, batch_size)
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_theta, beta_kl, batch_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state if best_state is not None else final_state,
                "final_state_dict": final_state,
                "kind": kind, "size": size, "best_epoch": best_epoch,
                "beta_kl": beta_kl, "seed": seed, "run_seed": run_seed,
                "latent_dim": latent_dim},
               out_dir / "model.pt")

    summary = {
        "kind": kind,
        "size": size,
        "beta_kl": beta_kl,
        "latent_dim": latent_dim,
        "effective_beta_kl": beta_kl / (2.0 * size**2),
        "seed": seed,
        "run_seed": run_seed,
        "epochs": epochs,
        "n_parameters": models.count_parameters(model),
        "n_train": int(n_train),
        "wall_clock_seconds": elapsed,
        "device": str(device),
        "final": history[-1],
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "test": test_metrics,
        "test_at_final_epoch": test_at_final,
        "test_active_dims": models.active_dimensions(test_metrics["kl_per_dim"], threshold),
        "test_participation_ratio": models.participation_ratio(test_metrics["kl_per_dim"]),
        "active_kl_threshold": threshold,
        "history": history,
        "metadata": config_io.run_metadata(config, seed, kind=kind, size=size,
                                           beta_kl=beta_kl),
        "skipped": False,
    }
    history_path.write_text(json.dumps(summary, indent=2, default=float))
    return summary


def train_pca(size: int, seed: int, config: dict, data_dir: Path | None = None,
              results_dir: Path | None = None, overwrite: bool = False,
              latent_dim: int | None = None) -> dict:
    """Fit the PCA baseline and record the same metrics as the neural models.

    Time complexity: O(n * D * k) randomised SVD.  Space: O(n * D).
    """
    out_dir = run_directory(config, size, "pca", 0.0, seed, results_dir, latent_dim)
    history_path = out_dir / "history.json"
    if history_path.exists() and not overwrite:
        return {**json.loads(history_path.read_text()), "skipped": True}

    started = time.perf_counter()
    train_set = data_module.XYDataset(config, size, "train", data_dir)
    model = models.build_model("pca", size, config, latent_dim)
    model.fit(train_set.inputs())

    metrics = {}
    for split in data_module.SPLIT_NAMES:
        piece = data_module.XYDataset(config, size, split, data_dir)
        metrics[split] = model.reconstruction_sse(piece.inputs())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "pca.npz",
                        components=model.pca.components_,
                        mean=model.pca.mean_,
                        explained_variance_ratio=model.pca.explained_variance_ratio_)

    summary = {
        "kind": "pca",
        "size": size,
        "beta_kl": None,
        "seed": seed,
        "latent_dim": model.latent_dim,
        "n_components": model.latent_dim,
        "wall_clock_seconds": time.perf_counter() - started,
        "explained_variance_ratio": model.pca.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance": float(model.pca.explained_variance_ratio_.sum()),
        "metrics": metrics,
        "test": {"reconstruction": metrics["test"]["sse_normalised"],
                 "reconstruction_raw": metrics["test"]["sse_raw"],
                 "kl": 0.0, "loss": metrics["test"]["sse_normalised"]},
        "metadata": config_io.run_metadata(config, seed, kind="pca", size=size),
        "skipped": False,
    }
    history_path.write_text(json.dumps(summary, indent=2, default=float))
    return summary


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

def benchmark_epoch(size: int, config: dict, device: torch.device,
                    data_dir: Path | None = None, n_batches: int = 30) -> float:
    """Seconds per training epoch for the beta-VAE at this lattice size.

    Measured over a fixed number of batches after a warm-up, then scaled to a
    full epoch.  The warm-up matters on MPS: the first few kernels include
    shader compilation and would inflate the estimate several-fold.

    Time complexity: O(n_batches * batch * N * C).  Space: O(n_train * N).
    """
    settings = config["training"]
    batch_size = settings["batch_size"]
    model = models.build_model("vae", size, config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    theta = load_angles(config, size, "train", device, data_dir)
    n_train = theta.shape[0]

    accumulator = torch.zeros((), device=device)

    def step(start: int) -> None:
        batch = encode_batch(theta[start:start + batch_size])
        outputs = model(batch)
        terms = model.loss(batch, outputs, 1.0)
        optimiser.zero_grad(set_to_none=True)
        terms["loss"].backward()
        optimiser.step()
        # Mirrors the training loop's device-side accumulation, so the
        # benchmark measures the loop that actually runs.
        accumulator.add_(terms["loss"].detach())

    for index in range(5):                      # warm-up / kernel compilation
        step(index * batch_size)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    started = time.perf_counter()
    for index in range(n_batches):
        step((index * batch_size) % max(1, n_train - batch_size))
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    per_batch = (time.perf_counter() - started) / n_batches

    batches_per_epoch = int(np.ceil(n_train / batch_size))
    return per_batch * batches_per_epoch


def build_jobs(config: dict, sizes: list[int], kinds: list[str],
               beta_kl_values: list[float], seeds: list[int]) -> list[tuple]:
    """Enumerate every (kind, size, beta_kl, seed) run in the sweep."""
    jobs: list[tuple] = []
    for size in sizes:
        for kind in kinds:
            if kind == "vae":
                for beta_kl in beta_kl_values:
                    for seed in seeds:
                        jobs.append((kind, size, float(beta_kl), int(seed)))
            elif kind == "ae":
                for seed in seeds:
                    jobs.append((kind, size, 0.0, int(seed)))
            elif kind == "pca":
                jobs.append((kind, size, 0.0, int(seeds[0])))
    return jobs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    parser.add_argument("--kinds", nargs="+", default=["pca", "ae", "vae"])
    parser.add_argument("--beta-kl", type=float, nargs="+", default=None,
                        help="override models.vae.beta_kl_values")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--latent-dims", type=int, nargs="+", default=None,
                        help="sweep the latent dimension (default: the configured value)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override training.epochs (for benchmarking only)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--estimate", action="store_true",
                        help="benchmark one epoch per size and cost the sweep")
    parser.add_argument("--demo", action="store_true",
                        help="Stage 3: one seed only, for the training-curve figure")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--plot", action="store_true",
                        help="make the Stage 3 figures from saved histories and exit")
    parser.add_argument("--figure-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_io.load_config(args.config)

    device = torch.device(args.device or hardware.detect_device(config["compute"]["device"]))
    sizes = args.sizes or config["lattice"]["sizes"]
    beta_kl_values = args.beta_kl or config["models"]["vae"]["beta_kl_values"]
    seeds = args.seeds or config["seeds"]["model"]
    if args.demo:
        seeds = seeds[:1]
    data_dir = Path(args.data_dir) if args.data_dir else None
    results_dir = Path(args.results_dir) if args.results_dir else None
    epochs = args.epochs if args.epochs is not None else config["training"]["epochs"]

    print(f"device: {device}   sizes: {sizes}   seeds: {seeds}")
    print(f"beta_kl: {beta_kl_values}   epochs: {epochs}   "
          f"batch: {config['training']['batch_size']}   "
          f"latent_dim: {config['models']['latent_dim']}")

    if args.plot:
        figure_dir = Path(args.figure_dir
                          or config_io.REPO_ROOT / config["paths"]["figures"])
        for size in sizes:
            print(f"  {plot_training_curves(config, size, figure_dir, results_dir)}")
            print(f"  {plot_convergence_check(config, size, figure_dir, results_dir)}")
        return 0

    if args.estimate:
        print("\nbenchmarking one epoch per lattice size...")
        per_epoch = {}
        for size in sizes:
            per_epoch[size] = benchmark_epoch(size, config, device, data_dir)
            print(f"  L={size:2d}: {per_epoch[size]:6.2f} s/epoch  "
                  f"-> {per_epoch[size] * epochs / 60:6.1f} min per run")

        jobs = build_jobs(config, sizes, args.kinds, beta_kl_values, seeds)
        neural = [job for job in jobs if job[0] in ("ae", "vae")]
        total_seconds = sum(per_epoch[size] * epochs for _, size, _, _ in neural)
        print(f"\n{len(jobs)} runs total ({len(neural)} neural, "
              f"{len(jobs) - len(neural)} PCA)")
        print(f"estimated total: {total_seconds / 3600:.2f} h "
              f"({total_seconds / 60:.0f} min), serial on {device}")
        for size in sizes:
            count = sum(1 for _, s, _, _ in neural if s == size)
            print(f"    L={size:2d}: {count:2d} runs x "
                  f"{per_epoch[size] * epochs / 60:5.1f} min = "
                  f"{count * per_epoch[size] * epochs / 60:6.1f} min")
        return 0

    latent_dims = args.latent_dims or [config["models"]["latent_dim"]]
    base_jobs = build_jobs(config, sizes, args.kinds, beta_kl_values, seeds)
    jobs = [(k, s_, b, sd, ld) for ld in latent_dims for (k, s_, b, sd) in base_jobs]
    print(f"\n{len(jobs)} runs   latent_dims={latent_dims}\n")
    started = time.perf_counter()
    summaries = []

    for index, (kind, size, beta_kl, seed, latent_dim) in enumerate(jobs, start=1):
        label = (f"[{index:3d}/{len(jobs)}] L={size:2d} ld={latent_dim:<3d} {kind:3s} "
                 + (f"beta_kl={beta_kl:<5g} " if kind == "vae" else " " * 14)
                 + f"seed={seed}")
        print(label, flush=True)

        if kind == "pca":
            summary = train_pca(size, seed, config, data_dir, results_dir,
                                args.overwrite, latent_dim)
            if summary.get("skipped"):
                print("      skipped (exists)")
            else:
                print(f"      explained variance {summary['cumulative_explained_variance']:.4f}"
                      f"   test SSE {summary['metrics']['test']['sse_normalised']:.3f}"
                      f"   {summary['wall_clock_seconds']:.1f}s")
        else:
            summary = train_neural(kind, size, beta_kl, seed, config, device,
                                   data_dir, results_dir, epochs, args.overwrite,
                                   args.progress, latent_dim)
            if summary.get("skipped"):
                print("      skipped (exists)")
            else:
                final = summary["final"]
                # Denominator is the RUN's latent dimension, not the config
                # default -- otherwise a latent_dim sweep prints "active 8/4".
                print(f"      test recon {summary['test']['reconstruction']:8.3f}"
                      f"   KL {summary['test']['kl']:7.3f}"
                      f"   active {summary['test_active_dims']}/{summary.get('latent_dim', config['models']['latent_dim'])}"
                      f"   {summary['wall_clock_seconds'] / 60:.1f} min")
        summaries.append(summary)

    print(f"\ntotal wall clock: {(time.perf_counter() - started) / 60:.1f} min")
    return 0



# ---------------------------------------------------------------------------
# Stage 3 figures: training curves and collapse diagnostics
# ---------------------------------------------------------------------------

def load_histories(config: dict, size: int, results_dir: Path | None = None) -> list[dict]:
    """Read every saved run history for one lattice size."""
    base = Path(results_dir or config_io.REPO_ROOT / config["paths"]["results"])
    directory = base / "models" / f"L{size:02d}"
    if not directory.exists():
        return []
    histories = []
    for path in sorted(directory.glob("*/history.json")):
        histories.append(json.loads(path.read_text()))
    return histories


def plot_training_curves(config: dict, size: int, figure_dir: Path,
                         results_dir: Path | None = None):
    """Training curves for one L across the beta_kl sweep.

    Four panels: validation reconstruction error, validation KL, number of
    active latent dimensions, and the per-dimension KL at the end of training.
    The last two are the posterior-collapse diagnostics -- the aggregate KL can
    look healthy while three of four dimensions are dead, which is exactly the
    failure mode the project needs to detect.

    Time complexity: O(runs * epochs).  Space complexity: O(runs * epochs).
    """
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    from . import plotting
    plotting.apply_style(config)

    histories = [h for h in load_histories(config, size, results_dir)
                 if h.get("kind") in ("ae", "vae") and "history" in h]
    if not histories:
        raise FileNotFoundError(f"no trained runs found for L={size}")

    vae_runs = sorted([h for h in histories if h["kind"] == "vae"],
                      key=lambda h: h["beta_kl"])
    ae_runs = [h for h in histories if h["kind"] == "ae"]
    beta_values = sorted({h["beta_kl"] for h in vae_runs})
    # Sequential colour by log(beta_kl): the sweep is a one-dimensional ordered
    # axis, so an ordered colormap reads better than categorical colours.
    colormap = colormaps["viridis"]
    positions = {b: i / max(1, len(beta_values) - 1) for i, b in enumerate(beta_values)}
    threshold = config["models"]["vae"]["active_kl_threshold"]

    figure, axes = plt.subplots(2, 2, figsize=(11, 8.5), constrained_layout=True)

    def curve(record_key):
        for run in vae_runs:
            yield (run, [epoch[record_key] for epoch in run["history"]],
                   colormap(positions[run["beta_kl"]]))

    # (a) validation reconstruction
    for run, values, colour in curve("val_reconstruction"):
        axes[0, 0].plot(values, color=colour,
                        label=rf"$\beta_{{\rm KL}}={run['beta_kl']:g}$")
    for run in ae_runs:
        axes[0, 0].plot([e["val_reconstruction"] for e in run["history"]],
                        color="crimson", linestyle="--", label="AE")
    axes[0, 0].set_ylabel(r"validation reconstruction  [$\sum_{\rm sites}$ SSE]")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("(a) Reconstruction error")

    # (b) validation KL
    for run, values, colour in curve("val_kl"):
        axes[0, 1].plot(values, color=colour,
                        label=rf"$\beta_{{\rm KL}}={run['beta_kl']:g}$")
    axes[0, 1].set_ylabel(r"validation KL  [nats]")
    axes[0, 1].set_yscale("symlog", linthresh=1e-3)
    axes[0, 1].set_title("(b) KL divergence")

    # (c) effective number of active dimensions.  The thresholded count is
    # plotted too, but it is flat at latent_dim over this whole beta_kl range,
    # so the participation ratio is what actually carries the information.
    for run in vae_runs:
        colour = colormap(positions[run["beta_kl"]])
        # Recomputed from the stored per-dimension KL rather than read from a
        # logged field, so histories written before the metric existed still
        # plot.  It is a pure function of val_kl_per_dim either way.
        ratios = [models.participation_ratio(epoch["val_kl_per_dim"])
                  for epoch in run["history"]]
        axes[1, 0].plot(ratios, color=colour,
                        label=rf"$\beta_{{\rm KL}}={run['beta_kl']:g}$")
    for run, values, colour in curve("active_dims"):
        axes[1, 0].plot(values, color=colour, linestyle=":", alpha=0.45, linewidth=1.0)
    axes[1, 0].set_ylabel("effective active dimensions")
    axes[1, 0].set_ylim(-0.2, config["models"]["latent_dim"] + 0.2)
    axes[1, 0].set_yticks(range(config["models"]["latent_dim"] + 1))
    axes[1, 0].set_title(r"(c) Participation ratio $(\sum\kappa)^2/\sum\kappa^2$"
                         "\n(dotted: thresholded count, flat at 4)")

    # (d) per-dimension KL at the end of training
    width = 0.8 / max(1, len(vae_runs))
    for index, run in enumerate(vae_runs):
        per_dim = np.sort(run["final"]["val_kl_per_dim"])[::-1]
        offset = (index - len(vae_runs) / 2) * width
        axes[1, 1].bar(np.arange(len(per_dim)) + offset, np.maximum(per_dim, 1e-6),
                       width=width, color=colormap(positions[run["beta_kl"]]),
                       label=rf"$\beta_{{\rm KL}}={run['beta_kl']:g}$")
    axes[1, 1].axhline(threshold, color="crimson", linestyle=":",
                       label=f"active threshold ({threshold} nats)")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("latent dimension (sorted by KL)")
    axes[1, 1].set_ylabel("per-dimension KL  [nats]")
    axes[1, 1].set_xticks(range(config["models"]["latent_dim"]))
    axes[1, 1].set_title("(d) Per-dimension KL at the final epoch")

    for axis in axes.flat[:3]:
        axis.set_xlabel("epoch")
    for axis in axes.flat:
        axis.legend(fontsize=7, ncol=2, loc="best")
    # Headroom so the log-scale bars in (d) do not run into the legend.
    axes[1, 1].set_ylim(top=axes[1, 1].get_ylim()[1] * 25)

    figure.suptitle(f"Training curves, $L={size}$, latent dim "
                    f"{config['models']['latent_dim']}, seed "
                    f"{vae_runs[0]['seed']}")
    return plotting.save(figure, figure_dir / f"fig9_training_curves_L{size:02d}", config)


def plot_convergence_check(config: dict, size: int, figure_dir: Path,
                           results_dir: Path | None = None):
    """Train-vs-validation loss, to show where the fixed epoch budget is spent.

    This is the figure that justifies the epoch count: if validation stops
    improving long before the budget runs out, the extra epochs buy nothing and
    cost the entire sweep proportionally.

    Time complexity: O(runs * epochs).  Space complexity: O(runs * epochs).
    """
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    from . import plotting
    plotting.apply_style(config)

    histories = [h for h in load_histories(config, size, results_dir)
                 if h.get("kind") == "vae" and "history" in h]
    histories.sort(key=lambda h: h["beta_kl"])
    if not histories:
        raise FileNotFoundError(f"no trained VAE runs found for L={size}")

    colormap = colormaps["viridis"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)

    for index, run in enumerate(histories):
        colour = colormap(index / max(1, len(histories) - 1))
        epochs = [e["epoch"] for e in run["history"]]
        train = np.array([e["train_loss"] for e in run["history"]])
        validation = np.array([e["val_loss"] for e in run["history"]])
        label = rf"$\beta_{{\rm KL}}={run['beta_kl']:g}$"

        axes[0].plot(epochs, train, color=colour, linestyle="--", alpha=0.7)
        axes[0].plot(epochs, validation, color=colour, label=label)

        # Normalised to the best validation loss achieved, so runs at very
        # different beta_kl can be compared on one axis.
        best = validation.min()
        axes[1].plot(epochs, validation / best, color=colour, label=label)
        best_epoch = int(validation.argmin())
        axes[1].plot([best_epoch], [1.0], marker="o", color=colour, markersize=5)

    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_yscale("log")
    axes[0].set_title("(a) Train (dashed) vs validation (solid)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation loss / best achieved")
    axes[1].set_ylim(0.995, 1.08)
    axes[1].axhline(1.01, color="crimson", linestyle=":", label="1% above best")
    axes[1].set_title("(b) Convergence (dots mark the best epoch)")
    for axis in axes:
        axis.legend(fontsize=7, ncol=2)

    figure.suptitle(f"Convergence check, $L={size}$")
    return plotting.save(figure, figure_dir / f"fig10_convergence_L{size:02d}", config)


if __name__ == "__main__":
    sys.exit(main())
