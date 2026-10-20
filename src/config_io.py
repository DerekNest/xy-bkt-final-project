"""Configuration loading, seed derivation and run-provenance stamping.

Every CLI in this project starts by calling :func:`load_config` and ends by
writing output through :func:`save_npz`, so that each file on disk carries the
exact config dict, seed and software/hardware environment that produced it.
That is what makes a figure in the final report traceable to a command.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load config.yaml and validate the fields the pipeline depends on.

    Validation is deliberately strict and fails loudly: a silently-defaulted
    parameter would make two runs differ for no recorded reason.

    Time complexity: O(F) in the file size.  Space complexity: O(F).
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path) as handle:
        config = yaml.safe_load(handle)

    required_sections = [
        "project",
        "seeds",
        "lattice",
        "temperatures",
        "monte_carlo",
        "observables",
        "dataset",
        "models",
        "training",
        "analysis",
        "paths",
        "figures",
        "compute",
    ]
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"config.yaml is missing required section(s): {missing}")

    fractions = config["dataset"]["split_fractions"]
    total = fractions["train"] + fractions["val"] + fractions["test"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"dataset.split_fractions must sum to 1, got {total}")

    if any(L % 2 for L in config["lattice"]["sizes"]):
        # Odd L is not wrong physics, but the conv encoder halves the spatial
        # extent and an odd L would make the shape bookkeeping asymmetric.
        raise ValueError("lattice.sizes must all be even")

    config["_config_path"] = str(path)
    return config


def build_temperatures(config: dict[str, Any]) -> np.ndarray:
    """Build the temperature grid from the inclusive segments in config.yaml.

    Segments are concatenated in order and de-duplicated after rounding, so a
    segment boundary that repeats a temperature cannot silently double a run.

    Time complexity: O(T log T) for T temperatures (the sort in ``np.unique``).
    Space complexity: O(T).
    """
    spec = config["temperatures"]
    pieces: list[np.ndarray] = []
    for segment in spec["segments"]:
        pieces.append(
            np.linspace(float(segment["start"]), float(segment["stop"]), int(segment["num"]))
        )
    grid = np.round(np.concatenate(pieces), int(spec["round_to"]))
    grid = np.unique(grid)
    if grid.min() <= 0:
        raise ValueError("temperatures must be strictly positive (T appears in 1/T)")
    return grid


def derive_seed(master: int, *key: Any) -> int:
    """Derive an independent 63-bit seed from a master seed and a label.

    Uses a BLAKE2b digest of the label rather than ``SeedSequence(spawn_key=...)``
    so that the seed for, say, (L=16, T=0.9) does not depend on how many other
    chains were generated before it.  Adding one temperature to the grid must
    not change the data for any other temperature.

    Time complexity: O(K) in the label length.  Space complexity: O(1).
    """
    label = json.dumps([master, *key], sort_keys=True, default=str).encode()
    digest = hashlib.blake2b(label, digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1  # >> 1 keeps it inside int64


def rng_for(master: int, *key: Any) -> np.random.Generator:
    """Return a fresh PCG64 generator for one labelled stream.

    Time complexity: O(1).  Space complexity: O(1).
    """
    return np.random.default_rng(derive_seed(master, *key))


def config_hash(config: dict[str, Any]) -> str:
    """Short, stable digest of the config, ignoring injected private keys.

    Two output files sharing this hash were produced under identical settings,
    which is the check to run before merging results from different sessions.

    Time complexity: O(F) in the serialised config size.  Space: O(F).
    """
    public = {k: v for k, v in config.items() if not k.startswith("_")}
    blob = json.dumps(public, sort_keys=True, default=str).encode()
    return hashlib.blake2b(blob, digest_size=8).hexdigest()


def _git_commit() -> str:
    """Current commit hash, or a marker when the tree is not a clean checkout."""
    try:
        head = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return "unavailable"


def run_metadata(config: dict[str, Any], seed: int, **extra: Any) -> dict[str, Any]:
    """Assemble the provenance block stored inside every output file.

    Time complexity: O(F) in the config size (it is serialised).  Space: O(F).
    """
    from . import hardware

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": int(seed),
        "config_hash": config_hash(config),
        "config": {k: v for k, v in config.items() if not k.startswith("_")},
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": hardware.detect_device(config["compute"]["device"]),
        "argv": list(sys.argv),
        **extra,
    }


def save_npz(path: str | Path, config: dict[str, Any], seed: int, arrays: dict[str, Any],
             **extra: Any) -> Path:
    """Write ``arrays`` to a compressed .npz with a JSON provenance entry.

    The metadata rides along as a 0-d string array under the key ``metadata``,
    so a plain ``np.load`` reader can recover it with
    ``json.loads(str(data["metadata"]))`` and no custom code.

    Time complexity: O(B) in the total array bytes (compression dominates).
    Space complexity: O(B) on disk, O(largest array) in memory.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps(run_metadata(config, seed, **extra), sort_keys=True, default=str)
    np.savez_compressed(path, metadata=np.array(meta), **arrays)
    return path


def load_npz(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Inverse of :func:`save_npz`: return ``(arrays, metadata_dict)``.

    Time complexity: O(B) in the stored bytes.  Space complexity: O(B).
    """
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        arrays = {k: data[k] for k in data.files if k != "metadata"}
    return arrays, meta


def iter_runs(config: dict[str, Any]) -> Iterable[tuple[int, float]]:
    """Yield every (L, T) pair in the Stage 1 production run, in order.

    Time complexity: O(L_count * T_count).  Space complexity: O(1) per yield.
    """
    temperatures = build_temperatures(config)
    for size in config["lattice"]["sizes"]:
        for temperature in temperatures:
            yield int(size), float(temperature)
