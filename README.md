# β-VAE compression and the BKT transition in the 2D XY model

Physics 4080 final project (Derek Nester, WashU).

**Research question.** As a β-VAE compresses Monte Carlo configurations of the
2D XY model more aggressively (larger weight on the KL term), does the latent
code keep or discard the vortex physics behind the Berezinskii–Kosterlitz–
Thouless transition?

**Baselines.** PCA and a plain convolutional autoencoder.
**Ground truth.** Vortex density ρ_v, magnetisation |m|, helicity modulus Υ,
and the known T_BKT ≈ 0.893 (J = k_B = 1).

## Setup

Python **3.12** is required: `numba` has no wheels for 3.13/3.14, and the Stage 1
Wolff sampler depends on it. The repo ships a 3.12 virtual environment recipe:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` holds minimum versions; `requirements.lock.txt` is the exact
`pip freeze` of the environment the results were produced in.

Check the toolchain and the selected compute device:

```bash
.venv/bin/python -m src.hardware
```

Run the tests:

```bash
.venv/bin/python -m pytest tests/ -q
```

Regenerate the Stage 1 dataset and validation (about 30 s on 8 cores, 432 MB):

```bash
.venv/bin/python -m src.simulate --estimate   # print a time estimate first
.venv/bin/python -m src.simulate              # generate 128 chains
.venv/bin/python -m src.validate_mc           # checks + figures
.venv/bin/python -m src.dataset --build       # consolidate + assign splits
```

## Reproducing the results

Everything below runs from the repository root. The Monte Carlo data are not
stored (see above for regenerating them); the trained models and every
analysis output are stored under `results/`, so each step can be checked
without rerunning the ones before it.

**Quickest check (under a minute, no data needed):**

```bash
.venv/bin/python -m pytest tests/ -q          # 262 tests
```

**Check the paper's numbers and figures from the stored results** (needs the
Stage 1 data from the commands above, but no training):

```bash
.venv/bin/python -m src.analyze --figures     # figures from results/analysis/
.venv/bin/python paper/make_figures.py        # the 14 figures used in the paper
cd paper && tectonic main.tex                 # rebuild main.pdf
```

The tables the paper quotes are plain text: `results/stage6/*.md`,
`results/latent_dim_sweep.json` and `docs/results_summary.md`.

**Rerun the analysis on the stored models** (each prints a time estimate
first where `--estimate` is listed):

```bash
.venv/bin/python -m src.analyze --estimate
.venv/bin/python -m src.analyze --run             # Stage 5: all 124 runs, test split
.venv/bin/python -m src.probes --run              # Stage 6B: nonlinear probes
.venv/bin/python -m src.probes --summarise
.venv/bin/python -m src.energy_control --run      # 6B2: z beyond energy
.venv/bin/python -m src.energy_control --summarise
.venv/bin/python -m src.global_control --run      # 6B3: z beyond energy, |m|, low modes
.venv/bin/python -m src.global_control --summarise
.venv/bin/python -m src.mutual_info --calibrate   # 6C: KSG bias check
.venv/bin/python -m src.mutual_info --run
.venv/bin/python -m src.mutual_info --summarise
.venv/bin/python -m src.vortex_match --run        # 6D: location-matched vortices
.venv/bin/python -m src.tbkt_systematics --run    # 6E: T_BKT fit variants
```

**Retrain from scratch** (the main sweep took 8.83 hours on the original
machine; add `--overwrite` to replace the stored checkpoints):

```bash
.venv/bin/python -m src.train --estimate                  # cost the sweep first
.venv/bin/python -m src.train --sizes 8 16 24 32          # 124 runs at latent_dim 4
.venv/bin/python -m src.train --sizes 16 --beta-kl 1 --latent-dims 8 16 32 64   # width sweep
```

Every command takes `--help`, and every output file records the config, its
hash, the seed and the git commit it came from.

## Layout

```
config.yaml             every parameter, for every stage, in one file
requirements.txt        minimum versions;  requirements.lock.txt = exact freeze
src/
  hardware.py           device + toolchain detection  (Stage 0)
  config_io.py          config loading, seeds, provenance stamping  (Stage 0)
  xy_model.py           lattice, energy, Wolff update, Metropolis reference
  observables.py        e, |m|, C, rho_v, Upsilon, autocorrelation, jackknife
  simulate.py           CLI: generate datasets  (Stage 1)
  validate_mc.py        CLI: Stage 1 physics checks + plots
  plotting.py           shared figure style
  dataset.py            2-channel encoding, splits, XYDataset  (Stage 2)
  models.py             PCA wrapper, AE, beta-VAE (circular padding)  (Stage 3)
  train.py              CLI: train over the beta_kl sweep and seeds  (Stage 3/4)
  analyze.py            CLI: latent vs physics, vortex preservation, figures  (Stage 5)
  probes.py             CLI: nonlinear probes on the latent  (Stage 6B)
  mutual_info.py        CLI: within-temperature KSG mutual information  (Stage 6C)
  vortex_match.py       CLI: location-matched vortex precision/recall  (Stage 6D)
  tbkt_systematics.py   CLI: fit-variant systematic error on T_BKT  (Stage 6E)
tests/                  pytest suite, written stage by stage
docs/                   stage_N.md -- plain-language explanation of each stage
paper/                  APS-style manuscript draft (REVTeX): main.tex, refs.bib, figures/
data/                   Monte Carlo datasets (gitignored, regenerable)
results/                run output and trained models (committed; stage6/ for Stage 6)
figures/                final publication-quality figures (committed)
AI_USE.md               disclosure log of AI-generated work
```

## Conventions

* **`temperature` vs `beta_kl`.** Inverse temperature and the VAE's KL weight
  are both conventionally called β. In this code `temperature` (T) is always
  the physical temperature and `beta_kl` is always the VAE weight. A bare
  `beta` anywhere is a bug, and a test enforces this for `config.yaml`.
* **Units.** J = k_B = 1. T is in units of J/k_B, energies in units of J.
* **Reproducibility.** Every parameter lives in `config.yaml`; every CLI takes
  a `--seed`; every output file embeds the config dict, its hash, the seed, the
  git commit, and the device it ran on (`src/config_io.save_npz`).
* **Seeds.** Per-chain seeds are a hash of `(master_seed, label)`, not a
  sequential spawn, so adding one temperature to the grid cannot change the
  data for any other temperature.

## Stage status

| Stage | Content | Status |
|-------|---------|--------|
| 0 | Repo, config, hardware detection | **done** |
| 1 | Wolff Monte Carlo + physics validation | **done** — 6/6 checks pass, T_BKT = 0.9001 ± 0.0023 (stat) ± 0.0055 (sys, Stage 6E) |
| 2 | Data pipeline (2-channel encoding, splits) | **done** — 256,000 configs, 70/15/15 blocked split |
| 3 | PCA / AE / β-VAE models | **done** — curves at L=16, epochs 200→50 |
| 4 | Full (L, model, beta_kl, seed) sweep | **done** — 124 runs, 8.83 h, 0 failures |
| 5 | Analysis and final figures | **done** — see [docs/results_summary.md](docs/results_summary.md) |
| 6 | Review follow-ups: probes, KSG, vortex matching, T_BKT systematics | **done** — see [docs/stage_6.md](docs/stage_6.md) |
