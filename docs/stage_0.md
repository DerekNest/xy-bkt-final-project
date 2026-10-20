# Stage 0 — Setup

**What this stage does:** nothing scientific. It builds the scaffolding so that
every later number is traceable to a command, a config and a seed. If someone
at the presentation asks "could you reproduce that figure?", this stage is the
answer.

---

## 1. Hardware found

| | |
|---|---|
| Machine | Apple **M5**, 10 logical cores, 16 GB unified memory |
| OS | macOS 26.6.2 (arm64) |
| Python | 3.12.13 (project venv at `.venv/`) |
| CUDA | not available (no NVIDIA GPU) |
| Apple MPS | **built and available** |
| Selected device | **`mps`** |

Two consequences worth being able to say out loud:

1. **Training runs on Apple's Metal backend (MPS), not CUDA.** The models here
   are small convolutional nets on 32×32 inputs, so this is comfortable. MPS
   does, however, have gaps in float64 support and in a few reductions; the
   models are written in float32 throughout, which is standard for this kind of
   network anyway.
2. **The Monte Carlo does *not* run on the GPU.** The Wolff cluster algorithm is
   inherently sequential — you grow one cluster by following bonds — so it is a
   CPU job. It will be `numba`-compiled to machine code and run as 8 parallel
   processes over independent (L, T) chains, which is the right kind of
   parallelism: different chains never need to talk to each other.

### Why Python 3.12 and not the system 3.14

The default interpreter on this machine is Python 3.14.6, but `numba` publishes
no wheels for 3.14, and `numba` is what makes the Stage 1 sampler fast enough to
be practical (the alternative is a pure-Python cluster loop, which would be
roughly two orders of magnitude slower). Python 3.12 was already installed, so
the project lives in a 3.12 virtual environment. This is a tooling constraint,
not a physics choice, but it is the first thing that would break if someone
cloned the repo and ran it with their default `python3`.

## 2. What was installed

`numpy 2.5.4`, `numba 0.68.0`, `torch 2.14.1`, `scikit-learn 1.9.1`,
`matplotlib 3.11.2`, `pyyaml 6.0.3`, `pytest 9.1.1`, `tqdm 4.70.1`
(plus `scipy`, pulled in by scikit-learn).

`requirements.txt` lists minimum versions for a fresh install;
`requirements.lock.txt` is the exact `pip freeze`, so the environment that
produced the results can be rebuilt byte-for-byte.

## 3. The one config file

`config.yaml` holds every parameter for all six stages. No physics or training
number is hard-coded anywhere in `src/`. The reason is narrow and practical: in
a β_KL sweep, the *only* thing allowed to vary between runs is β_KL, and the
cheapest way to guarantee that is to have a single file that every run reads and
every output file records.

### The naming trap

Inverse temperature and the VAE's KL weight are both conventionally written β.
Conflating them in a project that sweeps one of them across a phase transition
of the other would be a disaster. So:

* `temperature` — always the physical T (units of J/k_B, since J = k_B = 1)
* `beta_kl` — always the VAE's KL weight

A bare `beta` is treated as a bug, and `tests/test_config.py` walks the whole
config tree to assert that no key is named `beta`.

### The temperature grid

32 temperatures from 0.50 to 1.50, built from three segments:

| Range | Points | Spacing | Why |
|---|---|---|---|
| 0.50 – 0.78 | 8 | 0.04 | low-T spin-wave regime; e ≈ −2 + T/2 check |
| 0.80 – 1.10 | 16 | **0.02** | the transition region |
| 1.15 – 1.50 | 8 | 0.05 | disordered phase; free vortices |

The dense block exists because of the key Stage 1 check: Υ(T) is compared to the
line 2T/π, and the crossing point T\*(L) has to be located precisely enough that
its drift with L is measurable. With T_BKT ≈ 0.893 sitting in the middle of a
0.02-spaced block, the crossing is bracketed by real data points rather than
found by long-range interpolation. The grid is also where the ML story lives:
the latent-space-versus-T plots need resolution exactly where the physics
changes.

### Parameter choices that are mine, not the literature's

These are the numbers I picked, and they are the ones to challenge me on:

* `therm_updates: 4000` — discarded cluster updates before measuring. Cluster
  algorithms thermalise far faster than local Metropolis, so this is generous;
  Stage 1 will confirm it by checking that observables are flat over the
  measurement window.
* `autocorr.pilot_updates: 20000` with Sokal automatic windowing at `c = 5` —
  the standard choice for an autocorrelation function with a slow exponential
  tail. Samples are then stored `2τ_int` apart (`sample_spacing_tau: 2.0`),
  using the larger of the energy and |m| estimates.
* `n_configs_target: 2000` decorrelated configurations per (L, T).
* Conv channels `[32, 64, 128]`, 200 epochs, batch 256, Adam at 1e-3.
* `active_kl_threshold: 0.01` nats — the threshold above which a latent
  dimension counts as "active" rather than collapsed. For context, a dimension
  carrying one bit of information has KL = ln 2 ≈ 0.69 nats, so 0.01 is about
  1.4% of a bit: deliberately permissive, so that "collapsed" means genuinely
  collapsed and not merely quiet.

### Dataset size this implies

2000 configurations × 32 temperatures × 4 lattice sizes = **256,000
configurations**. Stored as `float32` angles: ≈ 16 MB (L=8), 66 MB (L=16),
147 MB (L=24), 262 MB (L=32) — about **0.5 GB** uncompressed, less on disk.
Comfortable on this machine.

Only `theta` goes to disk. The two-channel (cos θ, sin θ) encoding that the
networks consume is derived at load time in Stage 2. It is exactly recoverable
from θ, so storing both would double the dataset for no information.

## 4. Reproducibility machinery (`src/config_io.py`)

Three pieces, each doing one job:

**Config loading with loud validation.** `load_config()` refuses a config that
is missing a section, whose split fractions do not sum to 1, or whose lattice
sizes are odd. A silently-defaulted parameter is a run that differs from another
run for no recorded reason.

**Hash-derived seeds.** `derive_seed(master, *label)` hashes the master seed
together with a label — e.g. `("mc", 16, 0.9)` — to produce an independent
stream for each chain. The obvious alternative (numpy's sequential
`SeedSequence.spawn`) would make the seed for a chain depend on *how many chains
came before it*, so adding one temperature to the grid would silently change the
data for every temperature after it. Hashing the label removes that coupling: a
chain's data depends only on the master seed and the chain's own identity.

**Provenance stamping.** `save_npz()` writes arrays plus a JSON block containing
the timestamp, the seed, the full config dict, a short config hash, the git
commit (marked `-dirty` if the tree had uncommitted changes), the Python version,
the platform, the compute device, and the exact command line. So any `.npz` in
`data/` or `results/` can be interrogated for how it was made. The config hash
is the quick check: two files with the same hash were made under identical
settings.

Recording the *device* matters more than it looks. Floating-point reductions are
not bit-identical across CPU, MPS and CUDA, so "same seed, same config" only
reproduces bit-for-bit on the same backend. Saying so is more honest than
claiming exact reproducibility that does not hold.

## 5. Tests

```
$ .venv/bin/python -m pytest tests/ -q
11 passed in 0.58s
```

What they actually check:

* the config loads and has every required section;
* **no key anywhere in the config is named `beta`**;
* the temperature grid has 32 points, spans [0.50, 1.50], is strictly
  increasing, is denser in the transition region than outside it, and brackets
  T_BKT strictly inside the dense block;
* split fractions sum to 1;
* the sweep axes are what the brief says: `latent_dim` fixed, 6 β_KL values,
  3 seeds, PCA components matched to the latent dimension;
* seeds are deterministic, label-dependent, and independent across labels;
* the config hash ignores injected private keys but changes when a real
  parameter changes;
* `.npz` round-trips preserve both arrays and provenance;
* `detect_device` honours an explicit device override.

## 6. What is deliberately *not* here yet

`src/xy_model.py`, `observables.py`, `simulate.py`, `validate_mc.py`,
`models.py`, `train.py` and `analyze.py` exist as stubs with docstrings naming
the stage they belong to. Nothing in them is implemented, so there is no
half-written sampler to mistake for a working one.
