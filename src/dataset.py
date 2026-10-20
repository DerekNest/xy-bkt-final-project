"""Stage 2 data pipeline: consolidate the Monte Carlo chains into per-L arrays,
assign a fixed train/val/test split, and serve (2, L, L) tensors to the models.

Encoding
--------
A configuration is handed to the networks as two channels,
``(cos theta, sin theta)``, of shape ``(2, L, L)``.  Angles themselves are a bad
network input: theta and theta + 2pi are the same physical state but are far
apart numerically, and any loss computed on raw angles would see a huge error
across the branch cut where none exists.  The (cos, sin) pair is continuous,
single-valued, and already bounded in [-1, 1], so no further normalisation is
applied or needed.

On disk only ``theta`` is stored, as a memory-mappable ``.npy``.  The two
channels are derived on access: they are exactly recoverable from theta, so
storing both would double 500 MB for no information.

Usage
-----
    python -m src.dataset --build     # consolidate chains, assign splits
    python -m src.dataset             # report sizes and make sample figures
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

from . import config_io, observables as ob
from .simulate import chain_path

SPLIT_NAMES = ("train", "val", "test")
SPLIT_CODES = {name: code for code, name in enumerate(SPLIT_NAMES)}
LABEL_COLUMNS = ("temperature", "energy_per_spin", "magnetization", "vortex_density")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def processed_dir(config: dict, data_dir: Path | None = None) -> Path:
    base = Path(data_dir or config_io.REPO_ROOT / config["paths"]["data"])
    return base / config["dataset"]["processed_subdir"]


def theta_path(config: dict, size: int, data_dir: Path | None = None) -> Path:
    return processed_dir(config, data_dir) / f"L{size:02d}_theta.npy"


def meta_path(config: dict, size: int, data_dir: Path | None = None) -> Path:
    return processed_dir(config, data_dir) / f"L{size:02d}_meta.npz"


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def assign_splits(n_configs: int, fractions: dict[str, float], mode: str,
                  gap: int, rng: np.random.Generator) -> np.ndarray:
    """Assign each configuration in ONE chain to train (0), val (1) or test (2).

    ``mode="blocked"`` cuts the chain into three contiguous stretches in Markov
    time; ``mode="random"`` permutes first.  Entries set to -1 are discarded
    (the ``gap`` configurations on each side of a block boundary).

    Why blocked is the default: stored configurations are 2*tau_int apart, so
    adjacent ones still share roughly exp(-2) ~ 14% of their correlation.  A
    random split puts train and test configurations directly next to each other
    in Markov time, which leaks a little information across the split.  Blocking
    confines that to the two boundaries, and ``gap`` can remove even those.

    Time complexity: O(n_configs).  Space complexity: O(n_configs).
    """
    n_train = int(round(fractions["train"] * n_configs))
    n_val = int(round(fractions["val"] * n_configs))
    # Give any rounding remainder to the test block so the three always sum to n.
    assignment = np.empty(n_configs, dtype=np.int8)
    assignment[:n_train] = SPLIT_CODES["train"]
    assignment[n_train:n_train + n_val] = SPLIT_CODES["val"]
    assignment[n_train + n_val:] = SPLIT_CODES["test"]

    if mode == "blocked":
        if gap > 0:
            for boundary in (n_train, n_train + n_val):
                assignment[max(0, boundary - gap):boundary + gap] = -1
    elif mode == "random":
        rng.shuffle(assignment)
    else:
        raise ValueError(f"unknown dataset.split_mode: {mode!r}")
    return assignment


def cross_split_correlation(values: np.ndarray, assignment: np.ndarray) -> float:
    """Correlation between configurations that sit on opposite sides of a split.

    Measures what the blocked split is supposed to suppress: the Pearson
    correlation of an observable between every adjacent pair (i, i+1) whose two
    members land in different splits.  Reported in the Stage 2 summary rather
    than assumed to be zero.

    Time complexity: O(n).  Space complexity: O(n).
    """
    left, right = values[:-1], values[1:]
    straddles = assignment[:-1] != assignment[1:]
    straddles &= (assignment[:-1] >= 0) & (assignment[1:] >= 0)
    if straddles.sum() < 3:
        return float("nan")
    pair = np.corrcoef(left[straddles], right[straddles])
    return float(pair[0, 1])


def adjacent_correlation(values: np.ndarray) -> float:
    """Lag-1 correlation of an observable within a chain, for comparison.

    Time complexity: O(n).  Space complexity: O(n).
    """
    if values.size < 3:
        return float("nan")
    return float(np.corrcoef(values[:-1], values[1:])[0, 1])


# ---------------------------------------------------------------------------
# Building the consolidated arrays
# ---------------------------------------------------------------------------

def build_size(size: int, config: dict, data_dir: Path | None = None,
               overwrite: bool = False) -> dict:
    """Consolidate every (L=size, T) chain into one memmappable array + labels.

    The chains are concatenated in ascending temperature order, and each
    configuration keeps the observables already computed in Stage 1 -- they are
    not recomputed here, so the physics labels and the network inputs are
    guaranteed to describe the same array.

    Time complexity: O(n_total * N) dominated by the disk copy.
    Space complexity: O(n_per_chain * N) in memory, O(n_total * N) on disk.
    """
    temperatures = config_io.build_temperatures(config)
    raw_dir = Path(data_dir or config_io.REPO_ROOT / config["paths"]["data"])
    out_theta = theta_path(config, size, data_dir)
    out_meta = meta_path(config, size, data_dir)

    if out_theta.exists() and out_meta.exists() and not overwrite:
        arrays, _ = config_io.load_npz(out_meta)
        return {"size": size, "skipped": True, "n_total": int(arrays["split"].size)}

    present = [t for t in temperatures if chain_path(raw_dir, size, t).exists()]
    if not present:
        raise FileNotFoundError(f"no chains found for L={size}; run src.simulate first")

    settings = config["dataset"]
    fractions = settings["split_fractions"]

    # One pass to learn the total length, so the output can be written straight
    # into a preallocated memmap instead of concatenating in RAM.
    per_chain_counts = []
    for temperature in present:
        arrays, _ = config_io.load_npz(chain_path(raw_dir, size, temperature))
        per_chain_counts.append(int(arrays["theta"].shape[0]))
    n_total = sum(per_chain_counts)

    out_theta.parent.mkdir(parents=True, exist_ok=True)
    theta_out = np.lib.format.open_memmap(
        out_theta, mode="w+", dtype=np.float32, shape=(n_total, size, size))

    labels = np.empty((n_total, len(LABEL_COLUMNS)), dtype=np.float32)
    split = np.empty(n_total, dtype=np.int8)
    chain_index = np.empty(n_total, dtype=np.int16)
    position_in_chain = np.empty(n_total, dtype=np.int32)
    diagnostics = []

    offset = 0
    for index, temperature in enumerate(present):
        arrays, _ = config_io.load_npz(chain_path(raw_dir, size, temperature))
        theta = arrays["theta"]
        count = theta.shape[0]
        slot = slice(offset, offset + count)

        theta_out[slot] = theta
        labels[slot, 0] = temperature
        labels[slot, 1] = arrays["energy_per_spin"]
        labels[slot, 2] = arrays["magnetization"]
        labels[slot, 3] = arrays["vortex_density"]

        # The split RNG is keyed on (split seed, L, T) so that it depends on
        # nothing but this chain's identity -- the same guarantee as the MC
        # seeds, and what makes the split identical for every model.
        rng = config_io.rng_for(config["seeds"]["split"], "split", size,
                                round(float(temperature), 6))
        assignment = assign_splits(count, fractions, settings["split_mode"],
                                   settings["split_gap"], rng)
        split[slot] = assignment
        chain_index[slot] = index
        position_in_chain[slot] = np.arange(count)

        straddling = int(((assignment[:-1] != assignment[1:])
                          & (assignment[:-1] >= 0) & (assignment[1:] >= 0)).sum())
        diagnostics.append({
            "temperature": float(temperature),
            "n_configs": count,
            "lag1_energy": adjacent_correlation(arrays["energy_per_spin"]),
            "cross_split_energy": cross_split_correlation(
                arrays["energy_per_spin"], assignment),
            "n_straddling_pairs": straddling,
            "n_adjacent_pairs": count - 1,
        })
        offset += count

    theta_out.flush()
    del theta_out

    config_io.save_npz(
        out_meta, config, config["seeds"]["split"],
        arrays={
            "labels": labels,
            "label_columns": np.array(list(LABEL_COLUMNS)),
            "split": split,
            "chain_index": chain_index,
            "position_in_chain": position_in_chain,
            "temperatures": np.asarray(present, dtype=np.float64),
            "size": np.int32(size),
        },
        dataset={
            "size": size,
            "n_total": n_total,
            "n_chains": len(present),
            "split_mode": settings["split_mode"],
            "split_gap": settings["split_gap"],
            "counts": {name: int((split == code).sum())
                       for name, code in SPLIT_CODES.items()},
            "n_discarded": int((split < 0).sum()),
            "diagnostics": diagnostics,
        },
    )

    return {
        "size": size,
        "skipped": False,
        "n_total": n_total,
        "n_chains": len(present),
        "counts": {name: int((split == code).sum()) for name, code in SPLIT_CODES.items()},
        "theta_bytes": out_theta.stat().st_size,
    }


def build_all(config: dict, data_dir: Path | None = None,
              sizes: list[int] | None = None, overwrite: bool = False) -> list[dict]:
    """Build the consolidated arrays for every lattice size."""
    return [build_size(size, config, data_dir, overwrite)
            for size in (sizes or config["lattice"]["sizes"])]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def encode(theta: np.ndarray) -> np.ndarray:
    """Encode angles as the two-channel ``(cos theta, sin theta)`` input.

    Accepts ``(L, L)`` or ``(n, L, L)`` and returns ``(2, L, L)`` or
    ``(n, 2, L, L)`` respectively, as float32.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    theta = np.asarray(theta, dtype=np.float32)
    if theta.ndim == 2:
        return np.stack([np.cos(theta), np.sin(theta)]).astype(np.float32)
    if theta.ndim == 3:
        return np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
    raise ValueError(f"expected (L, L) or (n, L, L), got {theta.shape}")


def decode(channels: np.ndarray) -> np.ndarray:
    """Inverse of :func:`encode`: recover angles from the two channels.

    Uses ``atan2``, so the result is correct even when the decoder's output
    vector is not exactly unit length -- only its direction matters.

    Time complexity: O(n*N).  Space complexity: O(n*N).
    """
    channels = np.asarray(channels)
    axis = 0 if channels.ndim == 3 else 1
    cos_part = np.take(channels, 0, axis=axis)
    sin_part = np.take(channels, 1, axis=axis)
    return np.arctan2(sin_part, cos_part)


class XYDataset:
    """Per-(L, split) view over the consolidated arrays.

    The angle array is memory-mapped rather than loaded: at L=32 the full set is
    262 MB, and mapping lets several training runs share one copy through the OS
    page cache instead of each holding its own.

    ``__getitem__`` returns ``(x, labels)`` with ``x`` of shape (2, L, L) and
    ``labels`` the four columns in :data:`LABEL_COLUMNS`.

    Space complexity: O(n) for the index, O(1) resident for the angles.
    """

    def __init__(self, config: dict, size: int, split: str | None = None,
                 data_dir: Path | None = None):
        if split is not None and split not in SPLIT_CODES:
            raise ValueError(f"split must be one of {SPLIT_NAMES}, got {split!r}")
        self.config = config
        self.size = int(size)
        self.split = split

        self.theta = np.load(theta_path(config, size, data_dir), mmap_mode="r")
        meta_arrays, self.metadata = config_io.load_npz(meta_path(config, size, data_dir))
        self.labels = meta_arrays["labels"]
        self.split_codes = meta_arrays["split"]
        self.chain_index = meta_arrays["chain_index"]
        self.temperatures = meta_arrays["temperatures"]

        if split is None:
            self.indices = np.flatnonzero(self.split_codes >= 0)
        else:
            self.indices = np.flatnonzero(self.split_codes == SPLIT_CODES[split])

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return encode(np.asarray(self.theta[index])), self.labels[index]

    def angles(self) -> np.ndarray:
        """All angles in this split as a contiguous ``(n, L, L)`` float32 array."""
        return np.asarray(self.theta[self.indices])

    def inputs(self) -> np.ndarray:
        """All configurations in this split as ``(n, 2, L, L)``.

        Materialises the two-channel encoding, so it costs 2x the angle bytes.
        Used by PCA, which needs the whole design matrix at once.

        Time complexity: O(n*N).  Space complexity: O(n*N).
        """
        return encode(self.angles())

    def label(self, name: str) -> np.ndarray:
        """One label column for this split, by name."""
        return self.labels[self.indices, LABEL_COLUMNS.index(name)]

    def torch_dataset(self):
        """Wrap as a ``torch.utils.data.Dataset`` for the Stage 3 training loop."""
        import torch
        from torch.utils.data import Dataset

        outer = self

        class _TorchXY(Dataset):
            def __len__(self) -> int:
                return len(outer)

            def __getitem__(self, item: int):
                inputs, labels = outer[item]
                return torch.from_numpy(inputs), torch.from_numpy(np.asarray(labels))

        return _TorchXY()


def iter_sizes(config: dict, data_dir: Path | None = None) -> Iterator[int]:
    for size in config["lattice"]["sizes"]:
        if theta_path(config, size, data_dir).exists():
            yield size


# ---------------------------------------------------------------------------
# Sample figure
# ---------------------------------------------------------------------------

def plot_sample_configurations(config: dict, size: int, temperatures: list[float],
                               figure_dir: Path, data_dir: Path | None = None,
                               seed: int = 0):
    """Draw one configuration per temperature as a spin field with vortices marked.

    Spins are drawn as unit arrows coloured by angle with a cyclic colormap --
    cyclic because the colour for theta and theta + 2pi must be the same, which
    an ordinary colormap would violate and make a smooth field look seamed.
    Plaquettes with w = +1 are circled in red, w = -1 in blue, at the plaquette
    centre (offset by half a lattice spacing from the sites).

    Time complexity: O(n_panels * N).  Space complexity: O(N).
    """
    import matplotlib.pyplot as plt

    from . import plotting
    plotting.apply_style(config)

    dataset = XYDataset(config, size, split=None, data_dir=data_dir)
    rng = np.random.default_rng(seed)

    figure, axes = plt.subplots(1, len(temperatures),
                                figsize=(4.0 * len(temperatures), 4.4))
    axes = np.atleast_1d(axes)

    for axis, target in zip(axes, temperatures):
        chain = int(np.argmin(np.abs(dataset.temperatures - target)))
        actual = float(dataset.temperatures[chain])
        candidates = dataset.indices[dataset.chain_index[dataset.indices] == chain]
        pick = int(rng.choice(candidates))

        theta = np.asarray(dataset.theta[pick], dtype=np.float64)
        windings = ob.vortex_field(theta)[0]
        rows, cols = np.mgrid[0:size, 0:size]

        axis.quiver(cols, rows, np.cos(theta), np.sin(theta),
                    np.mod(theta, 2 * math.pi), cmap="twilight",
                    clim=(0, 2 * math.pi), pivot="mid",
                    scale=size * 1.4, width=0.006, headwidth=3.5)

        # Plaquette (r, c) spans sites r..r+1 and c..c+1, so its centre sits at
        # (r + 0.5, c + 0.5) in site coordinates.
        for charge, colour, marker in ((1, "#D62728", "o"), (-1, "#1F77B4", "s")):
            found = np.argwhere(windings == charge)
            if found.size:
                axis.scatter(found[:, 1] + 0.5, found[:, 0] + 0.5, s=90,
                             facecolors="none", edgecolors=colour, linewidths=1.6,
                             marker=marker, zorder=3,
                             label=f"$w={charge:+d}$" if charge == 1 else f"$w={charge:d}$")

        n_plus = int((windings == 1).sum())
        n_minus = int((windings == -1).sum())
        axis.set_title(f"$T={actual:.2f}$    "
                       rf"$\rho_v={np.abs(windings).sum() / size**2:.4f}$"
                       f"\n{n_plus} vortices, {n_minus} antivortices")
        axis.set_xlim(-1, size)
        axis.set_ylim(-1, size)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        if n_plus or n_minus:
            axis.legend(loc="upper right", fontsize=8)

    figure.suptitle(f"Sample configurations, $L={size}$   "
                    "(red circles: vortex $w=+1$,  blue squares: antivortex $w=-1$)")
    return plotting.save(figure, figure_dir / f"fig8_samples_L{size:02d}", config)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--figure-dir", default=None)
    parser.add_argument("--build", action="store_true",
                        help="consolidate the raw chains into per-L arrays")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)

    config = config_io.load_config(args.config)
    data_dir = Path(args.data_dir) if args.data_dir else None
    figure_dir = Path(args.figure_dir or config_io.REPO_ROOT / config["paths"]["figures"])

    if args.build:
        print("building consolidated datasets...")
        for result in build_all(config, data_dir, args.sizes, args.overwrite):
            if result.get("skipped"):
                print(f"  L={result['size']:2d}: exists, skipped "
                      f"({result['n_total']} configs)")
            else:
                print(f"  L={result['size']:2d}: {result['n_total']:6d} configs "
                      f"from {result['n_chains']} chains, "
                      f"{result['theta_bytes'] / 1024**2:7.1f} MB  "
                      + "  ".join(f"{k}={v}" for k, v in result["counts"].items()))
        print()

    sizes = args.sizes or list(iter_sizes(config, data_dir))
    if not sizes:
        print("no processed datasets found; run with --build first")
        return 1

    print("=" * 78)
    print("STAGE 2 DATASET")
    print("=" * 78)
    print(f"encoding: {config['dataset']['channels']} channels (cos, sin), "
          f"shape (2, L, L); angles stored as float32 and encoded on access")
    print(f"split: {config['dataset']['split_mode']}, "
          f"gap {config['dataset']['split_gap']}, "
          f"fractions {config['dataset']['split_fractions']}, "
          f"seed {config['seeds']['split']}")
    print()
    header = f"{'L':>3}  {'chains':>6}  {'total':>7}  {'train':>7}  {'val':>6}  {'test':>6}  {'input shape':>13}  {'MB':>7}"
    print(header)
    print("-" * len(header))

    totals = {name: 0 for name in SPLIT_NAMES}
    summary_rows = []
    for size in sizes:
        full = XYDataset(config, size, None, data_dir)
        counts = {name: len(XYDataset(config, size, name, data_dir))
                  for name in SPLIT_NAMES}
        for name in SPLIT_NAMES:
            totals[name] += counts[name]
        megabytes = theta_path(config, size, data_dir).stat().st_size / 1024**2
        print(f"{size:>3}  {len(full.temperatures):>6}  {len(full):>7}  "
              f"{counts['train']:>7}  {counts['val']:>6}  {counts['test']:>6}  "
              f"{f'(2, {size}, {size})':>13}  {megabytes:>7.1f}")
        summary_rows.append({"size": size, "counts": counts, "n_total": len(full),
                             "megabytes": megabytes})
    print("-" * len(header))
    print(f"{'all':>3}  {'':>6}  {sum(totals.values()):>7}  "
          f"{totals['train']:>7}  {totals['val']:>6}  {totals['test']:>6}")

    # Leakage diagnostic.  Two numbers matter: how correlated adjacent stored
    # configurations still are (lag-1, a property of the 2*tau spacing), and
    # how many adjacent pairs actually land on opposite sides of a split (a
    # property of the split mode).  Their product bounds the leakage.
    print("\nsplit-boundary diagnostics (energy per spin):")
    header = (f"{'L':>3}  {'mean lag-1 corr':>16}  {'straddling pairs':>17}  "
              f"{'of adjacent pairs':>18}  {'random-split would be':>22}")
    print(header)
    print("-" * len(header))
    fractions = config["dataset"]["split_fractions"]
    # Under a random split the chance that two adjacent configs land in
    # different splits is 1 - sum(f_i^2).
    random_straddle_fraction = 1.0 - sum(f * f for f in fractions.values())
    for size in sizes:
        _, meta = config_io.load_npz(meta_path(config, size, data_dir))
        diagnostics = meta["dataset"]["diagnostics"]
        lag1 = float(np.nanmean([d["lag1_energy"] for d in diagnostics]))
        straddling = int(sum(d["n_straddling_pairs"] for d in diagnostics))
        adjacent = int(sum(d["n_adjacent_pairs"] for d in diagnostics))
        print(f"{size:>3}  {lag1:>16.4f}  {straddling:>17d}  {adjacent:>18d}  "
              f"{int(round(random_straddle_fraction * adjacent)):>22d}")

    print("  (lag-1 is the residual correlation between configurations stored "
          "2*tau apart;")
    print("   a blocked split leaves only 2 straddling pairs per chain, too few "
          "to even")
    print("   estimate a cross-split correlation from -- which is the point of "
          "blocking.)")

    # Per-split label distributions must agree: a split that shifted the physics
    # would invalidate every comparison between models.
    print("\nlabel means by split (must agree across splits):")
    for size in sizes:
        print(f"  L={size}")
        for name in SPLIT_NAMES:
            dataset = XYDataset(config, size, name, data_dir)
            values = " ".join(
                f"{column}={dataset.label(column).mean():>8.4f}"
                for column in LABEL_COLUMNS)
            print(f"    {name:<6} n={len(dataset):>6}  {values}")

    figures = []
    for size in sizes:
        figures.append(plot_sample_configurations(
            config, size, [0.60, 0.89, 1.10, 1.40], figure_dir, data_dir))
    print("\nfigures written:")
    for path in figures:
        print(f"  {path.relative_to(config_io.REPO_ROOT)}")

    results_dir = config_io.REPO_ROOT / config["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "stage2_summary.json").write_text(
        json.dumps({"sizes": summary_rows, "totals": totals}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
