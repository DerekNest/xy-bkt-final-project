"""CLI: generate decorrelated Monte Carlo datasets for every (L, T) in config.yaml.

For each (lattice size, temperature) chain the procedure is:

  1. start from a random (infinite-temperature) configuration;
  2. thermalise for ``monte_carlo.therm_updates`` Wolff updates, recording a
     downsampled energy trace so that the choice can be audited afterwards;
  3. run a pilot chain, measuring e and |m| after EVERY update, and estimate
     the integrated autocorrelation time tau_int of both by Sokal windowing;
  4. set the sample spacing to ``ceil(sample_spacing_tau * tau_int)`` updates,
     using the larger of the two tau estimates;
  5. produce ``n_configs_target`` configurations at that spacing, storing the
     angles plus the per-configuration observables.

Each chain is written to its own ``.npz`` carrying the full config, the derived
seed and the host/device provenance, so individual chains can be regenerated or
re-run without touching the rest of the dataset.

Usage
-----
    python -m src.simulate --estimate          # benchmark and print a time estimate
    python -m src.simulate                     # full production run
    python -m src.simulate --sizes 8 16 --max-temperatures 4   # a quick subset
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import config_io, observables as ob, xy_model as xy

# A single thread per worker process: the chains are already parallel across
# processes, and letting each one spawn its own thread pool would oversubscribe
# the cores and make the wall-clock estimate meaningless.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")


def chain_path(data_dir: Path, size: int, temperature: float) -> Path:
    """Canonical on-disk location of one (L, T) chain."""
    return Path(data_dir) / "raw" / f"L{size:02d}_T{temperature:.4f}.npz"


def thermalisation_trace(sampler: xy.WolffSampler, n_updates: int,
                         n_points: int = 100) -> np.ndarray:
    """Thermalise, returning ``n_points`` energy-per-spin samples along the way.

    The trace is the evidence for the thermalisation length being adequate: if
    e is still drifting at the end of it, ``therm_updates`` is too small and
    the production data is biased.  Stage 1 validation plots this.

    Time complexity: O(n_updates * <|C|> + n_points * N).  Space: O(n_points).
    """
    stride = max(1, n_updates // n_points)
    trace = []
    done = 0
    while done < n_updates:
        step = min(stride, n_updates - done)
        sampler.run(step)
        done += step
        trace.append(ob.energy_per_spin(sampler.theta)[0])
    return np.asarray(trace, dtype=np.float64)


def estimate_autocorrelation(sampler: xy.WolffSampler, n_updates: int,
                             window_c: float, tau_min: float,
                             tau_max: float) -> dict[str, float]:
    """Pilot run: measure e and |m| every update and return both tau estimates.

    Measuring after every single update is what makes tau come out in units of
    cluster updates, which is the unit the sample spacing is then expressed in.

    Time complexity: O(n_updates * (<|C|> + N)) -- the per-update O(N)
    measurement is comparable to the update itself, which is acceptable for a
    pilot but is why production measures only at the sample spacing.
    Space complexity: O(n_updates).
    """
    energies = np.empty(n_updates)
    magnetisations = np.empty(n_updates)
    for index in range(n_updates):
        sampler.update()
        energies[index] = ob.energy_per_spin(sampler.theta)[0]
        magnetisations[index] = ob.magnetization(sampler.theta)[0]

    tau_energy = ob.integrated_autocorr_time(energies, window_c, tau_min, tau_max)
    tau_mag = ob.integrated_autocorr_time(magnetisations, window_c, tau_min, tau_max)
    return {
        "tau_energy": tau_energy["tau_int"],
        "tau_energy_error": tau_energy["tau_error"],
        "tau_energy_converged": tau_energy["converged"],
        "tau_magnetization": tau_mag["tau_int"],
        "tau_magnetization_error": tau_mag["tau_error"],
        "tau_magnetization_converged": tau_mag["converged"],
        "tau_max_of_two": max(tau_energy["tau_int"], tau_mag["tau_int"]),
    }


def run_chain(size: int, temperature: float, config: dict, data_dir: Path,
              overwrite: bool = False) -> dict:
    """Thermalise, measure tau, and produce one (L, T) dataset.  Returns a summary.

    Time complexity: O((therm + pilot + n_configs * spacing) * <|C|>), with the
    spacing itself proportional to tau_int(L, T).
    Space complexity: O(n_configs * N) for the stored configurations.
    """
    output = chain_path(data_dir, size, temperature)
    if output.exists() and not overwrite:
        return {"size": size, "temperature": temperature, "skipped": True}

    settings = config["monte_carlo"]
    seed = config_io.derive_seed(config["seeds"]["mc_master"], "mc", size, round(temperature, 6))
    started = time.perf_counter()

    sampler = xy.WolffSampler(size, temperature, seed=seed,
                              coupling_j=config["lattice"]["coupling_j"])

    trace = thermalisation_trace(sampler, settings["therm_updates"])

    autocorr_settings = settings["autocorr"]
    tau_info = estimate_autocorrelation(
        sampler,
        autocorr_settings["pilot_updates"],
        autocorr_settings["window_c"],
        autocorr_settings["tau_min"],
        autocorr_settings["tau_max"],
    )

    spacing = max(1, math.ceil(settings["sample_spacing_tau"] * tau_info["tau_max_of_two"]))
    n_configs = settings["n_configs_target"]

    thetas = np.empty((n_configs, size, size), dtype=np.float32)
    cluster_total = 0.0
    for index in range(n_configs):
        cluster_total += sampler.run(spacing) * spacing
        thetas[index] = sampler.theta

    # Observables are computed once, in bulk, on the stored configurations --
    # they are exactly the configurations the networks will later see, so the
    # physics labels and the ML inputs cannot drift apart.
    stack = thetas.astype(np.float64)
    energy = ob.energy_per_spin(stack, config["lattice"]["coupling_j"])
    magnetisation = ob.magnetization(stack)
    vortex = ob.vortex_density(stack)
    elapsed = time.perf_counter() - started

    config_io.save_npz(
        output, config, seed,
        arrays={
            "theta": thetas,
            "energy_per_spin": energy.astype(np.float64),
            "magnetization": magnetisation.astype(np.float64),
            "vortex_density": vortex.astype(np.float64),
            "thermalisation_trace": trace,
            "temperature": np.float64(temperature),
            "size": np.int32(size),
            "sample_spacing": np.int32(spacing),
        },
        chain={
            "size": size,
            "temperature": temperature,
            "sample_spacing_updates": spacing,
            "mean_cluster_size": cluster_total / (n_configs * spacing),
            "wall_clock_seconds": elapsed,
            **tau_info,
        },
    )

    return {
        "size": size,
        "temperature": temperature,
        "skipped": False,
        "spacing": spacing,
        "wall_clock_seconds": elapsed,
        "mean_energy": float(energy.mean()),
        "mean_magnetization": float(magnetisation.mean()),
        "mean_vortex_density": float(vortex.mean()),
        "mean_cluster_fraction": cluster_total / (n_configs * spacing) / (size * size),
        **tau_info,
    }


def _run_chain_task(args: tuple) -> dict:
    """Picklable entry point for the process pool."""
    size, temperature, config, data_dir, overwrite = args
    try:
        return run_chain(size, temperature, config, Path(data_dir), overwrite)
    except Exception as exc:  # a crashed chain must not take the whole run down
        return {"size": size, "temperature": temperature, "error": repr(exc)}


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------

def benchmark_update_cost(size: int, temperature: float, config: dict,
                          n_updates: int = 400) -> float:
    """Seconds per Wolff update at this (L, T), after JIT warm-up.

    Time complexity: O(n_updates * <|C|>).  Space complexity: O(N).
    """
    sampler = xy.WolffSampler(size, temperature, seed=1,
                              coupling_j=config["lattice"]["coupling_j"])
    sampler.run(50)  # warm up the JIT and move off the random start
    started = time.perf_counter()
    sampler.run(n_updates)
    return (time.perf_counter() - started) / n_updates


def benchmark_pilot_cost(size: int, temperature: float, config: dict,
                         n_updates: int = 500) -> float:
    """Seconds per pilot step: one Wolff update PLUS the two observable calls.

    Measured separately from :func:`benchmark_update_cost` because the pilot
    step is dominated by the fixed Python/numpy call overhead of measuring e
    and |m| on every single update, not by the update itself -- at L=32 the
    update is ~12 us while the full pilot step is ~43 us.  Scaling the pilot by
    the update cost (the obvious shortcut) underestimates the total run by
    roughly a factor of three.

    Time complexity: O(n_updates * (<|C|> + N)).  Space complexity: O(N).
    """
    sampler = xy.WolffSampler(size, temperature, seed=1,
                              coupling_j=config["lattice"]["coupling_j"])
    sampler.run(50)
    started = time.perf_counter()
    for _ in range(n_updates):
        sampler.update()
        ob.energy_per_spin(sampler.theta)
        ob.magnetization(sampler.theta)
    return (time.perf_counter() - started) / n_updates


def estimate_runtime(config: dict, pairs: list[tuple[int, float]],
                     n_processes: int) -> dict:
    """Benchmark a few chains and extrapolate the total wall-clock time.

    The estimate is deliberately pessimistic about the sample spacing: tau is
    unknown before the pilot runs, so an assumed spacing is used and reported,
    and the true spacing is printed per chain during the real run.

    Time complexity: O(n_benchmarks * n_updates * <|C|>).  Space: O(N).
    """
    settings = config["monte_carlo"]
    assumed_spacing = 4  # typical 2*tau for Wolff on the XY model; reported below

    # Benchmark once per size (near T_BKT, where clusters are largest) rather
    # than per chain, then reuse it across that size's temperatures.
    update_cost: dict[int, float] = {}
    pilot_cost: dict[int, float] = {}
    for size in sorted({size for size, _ in pairs}):
        update_cost[size] = benchmark_update_cost(size, 0.90, config)
        pilot_cost[size] = benchmark_pilot_cost(size, 0.90, config)

    total_serial = 0.0
    per_size: dict[int, float] = {}
    for size, _temperature in pairs:
        chain_seconds = (
            settings["therm_updates"] * update_cost[size]
            + settings["autocorr"]["pilot_updates"] * pilot_cost[size]
            + settings["n_configs_target"] * assumed_spacing * update_cost[size]
        )
        total_serial += chain_seconds
        per_size[size] = per_size.get(size, 0.0) + chain_seconds

    return {
        "assumed_spacing": assumed_spacing,
        "serial_seconds": total_serial,
        "parallel_seconds": total_serial / max(1, n_processes),
        "per_size_serial_seconds": per_size,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--seed", type=int, default=None,
                        help="override seeds.mc_master from the config")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="subset of lattice sizes to run")
    parser.add_argument("--max-temperatures", type=int, default=None,
                        help="run only the first N temperatures (for quick tests)")
    parser.add_argument("--processes", type=int, default=None,
                        help="override compute.mc_processes")
    parser.add_argument("--estimate", action="store_true",
                        help="benchmark and print a time estimate, then exit")
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate chains whose output file already exists")
    parser.add_argument("--output-dir", default=None, help="override paths.data")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = config_io.load_config(args.config)
    if args.seed is not None:
        config["seeds"]["mc_master"] = args.seed

    sizes = args.sizes if args.sizes else config["lattice"]["sizes"]
    temperatures = config_io.build_temperatures(config)
    if args.max_temperatures:
        temperatures = temperatures[: args.max_temperatures]
    pairs = [(int(s), float(t)) for s in sizes for t in temperatures]

    data_dir = Path(args.output_dir or config["paths"]["data"])
    if not data_dir.is_absolute():
        data_dir = config_io.REPO_ROOT / data_dir
    n_processes = args.processes or config["compute"]["mc_processes"]

    print(f"chains: {len(pairs)}  sizes: {sizes}  temperatures: {len(temperatures)}")
    print(f"master seed: {config['seeds']['mc_master']}  "
          f"config hash: {config_io.config_hash(config)}")
    print(f"output: {data_dir}  processes: {n_processes}")

    if args.estimate:
        # Benchmark one representative temperature per size, near T_BKT where
        # clusters are largest and the cost per update is highest.
        print("\nbenchmarking (this takes a few seconds)...")
        for size in sizes:
            update = benchmark_update_cost(size, 0.90, config)
            pilot = benchmark_pilot_cost(size, 0.90, config)
            print(f"  L={size:2d} T=0.90: {update * 1e6:7.2f} us/update, "
                  f"{pilot * 1e6:7.2f} us/pilot step")
        estimate = estimate_runtime(config, pairs, n_processes)
        print(f"\nassumed sample spacing: {estimate['assumed_spacing']} updates "
              f"(true spacing is set per chain from the measured tau)")
        print(f"estimated serial time:   {estimate['serial_seconds'] / 60:7.1f} min")
        print(f"estimated with {n_processes} procs: "
              f"{estimate['parallel_seconds'] / 60:7.1f} min")
        for size, seconds in sorted(estimate["per_size_serial_seconds"].items()):
            print(f"    L={size:2d}: {seconds / 60:6.1f} min serial")
        return 0

    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tasks = [(size, temperature, config, str(data_dir), args.overwrite)
             for size, temperature in pairs]

    summaries: list[dict] = []
    failures: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_processes) as pool:
        futures = {pool.submit(_run_chain_task, task): task[:2] for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            if "error" in result:
                failures.append(result)
                print(f"[{completed:3d}/{len(tasks)}] FAILED L={result['size']} "
                      f"T={result['temperature']:.4f}: {result['error']}", flush=True)
                continue
            summaries.append(result)
            if result.get("skipped"):
                print(f"[{completed:3d}/{len(tasks)}] skip L={result['size']:2d} "
                      f"T={result['temperature']:.4f} (exists)", flush=True)
            else:
                print(f"[{completed:3d}/{len(tasks)}] L={result['size']:2d} "
                      f"T={result['temperature']:.4f}  tau={result['tau_max_of_two']:6.2f}  "
                      f"spacing={result['spacing']:3d}  "
                      f"clust={result['mean_cluster_fraction']:.3f}  "
                      f"{result['wall_clock_seconds']:6.1f}s", flush=True)

    elapsed = time.perf_counter() - started
    print(f"\ntotal wall clock: {elapsed / 60:.2f} min "
          f"({len(summaries)} chains, {len(failures)} failures)")

    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f"  L={failure['size']} T={failure['temperature']}: {failure['error']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
