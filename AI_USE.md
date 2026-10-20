# AI use disclosure log

Course policy requires disclosure of substantive AI use. This file records, per
stage, what was AI-generated, what was human-specified, and what was verified.

Tool: Claude Code (Anthropic), model Claude Opus 5, run locally in the Claude
desktop app. Working protocol: the project is built one stage at a time; each
stage stops for human review of its validation output before the next begins.

---

## Stage 0 — Repository setup (2026-10-20)

**Human-specified (Derek):** the research question; the full repo layout; the
list of required packages; the physics content of every later stage (Wolff
algorithm and its cluster-growth probability, the observable formulas including
the helicity-modulus expression, the validation checks, the model architectures
and the β_KL sweep values); all ground rules, including the
`temperature`/`beta_kl` naming convention and the stage-by-stage stop protocol.

**AI-generated in this stage:**
* Directory tree, `.gitignore`, `requirements.txt`, `README.md`.
* `config.yaml` — all parameter *values* not fixed by the project brief were
  chosen by the AI and are flagged for review: thermalisation length
  (4000 cluster updates), autocorrelation pilot length (20000), Sokal windowing
  constant (c = 5), the three-segment temperature grid, conv channel widths
  [32, 64, 128], training length (200 epochs), batch size (256), learning rate
  (1e-3), the 0.01-nat active-latent threshold, and the 70/15/15 split.
* `src/hardware.py` — device and toolchain detection.
* `src/config_io.py` — config loading and validation, hash-derived per-chain
  seeds, config/seed/git/device provenance stamped into every output file.
* `tests/test_config.py` — 11 tests covering config validity, grid density
  around T_BKT, seed determinism and independence, and npz round-tripping.
* Stub module docstrings for the Stage 1/3/5 files.
* This file and `docs/stage_0.md`.

**AI judgement calls made and reported, not hidden:**
* Chose Python 3.12 over the system's default 3.14, because `numba` has no
  3.14 wheels and Stage 1 depends on `numba`.
* Derived per-chain seeds from a hash of the chain label rather than a
  sequential stream, so the dataset is not sensitive to grid ordering.
* Store only `theta` on disk and derive the (cos, sin) encoding at load time:
  exactly equivalent, half the bytes.

**Verification by human:** the config was reviewed before Stage 1 began. Test
suite run output is recorded in `docs/stage_0.md`.

---

## Stage 1 — Monte Carlo simulation (2026-10-20)

**Human-specified (Derek):** the Hamiltonian; the choice of the Wolff cluster
algorithm and its three defining steps (random reflection vector, the bond
probability `p = 1 - exp(min(0, -(2/T)(r·s_i)(r·s_j)))`, reflect the cluster);
every observable formula including the helicity-modulus expression and the
plaquette-winding prescription; the four required unit tests; all five
validation checks and their qualitative expectations; the parameter ranges.

**AI-generated in this stage:**
* `src/xy_model.py` — numba-jitted Wolff update with caller-owned scratch
  buffers, neighbour table, angle wrapping, energy, and a local Metropolis
  reference sampler written specifically to cross-check Wolff.
* `src/observables.py` — all observables, FFT autocorrelation, Sokal automatic
  windowing, blocked jackknife.
* `src/simulate.py` — the per-chain pipeline (thermalise → pilot → measure τ →
  produce), the multiprocessing driver, and the runtime estimator.
* `src/validate_mc.py` — per-chain reduction, crossing finder, resampled
  crossing errors, weighted 1/ln²L extrapolation, six pass/fail checks, report.
* `src/plotting.py` — shared figure style.
* `tests/test_xy_model.py` (20), `tests/test_observables.py` (35),
  `tests/test_validation.py` (13).
* `docs/stage_1.md` and the seven figures in `figures/`.

**AI judgement calls made and reported, not hidden:**
* **Reformulated one of the required tests.** The brief asks that a hand-built
  single vortex give "exactly one plaquette with w = +1". On a torus the
  winding numbers must sum to zero, so that configuration cannot exist. Split
  into an interior-only single-vortex test plus a vortex–antivortex dipole test
  (which *is* legal on a torus and has exactly one +1 and one −1), plus a
  global "total winding is zero" invariant. Documented in `docs/stage_1.md` §3.
* Chose to grow the cluster with unreflected angles and reflect at the end,
  rather than reflect-as-you-go, because the brief specifies reflection as a
  final step and the two conventions need opposite exponent signs.
* Used the `(-pi, pi]` wrap form `pi - ((pi - d) mod 2pi)` to match the brief's
  stated interval exactly.
* Added the Metropolis reference sampler, which the brief did not ask for,
  because two independent samplers agreeing is the only strong check that the
  cluster bond probability is correct.
* Set the numerical pass/fail thresholds for the six validation checks.

**A bug found and fixed during development, recorded for honesty:** the first
plaquette traversal was clockwise rather than counterclockwise, which gave
every vortex the wrong sign. Caught by testing against the textbook field
`atan2(y − y0, x − x0)`, whose winding is known to be +1.

**Result requiring interpretation rather than acceptance:** the extrapolated
T_BKT = 0.9001 ± 0.0023 sits 0.8% above the literature 0.8929 — roughly 3σ in
terms of the *statistical* error alone. `docs/stage_1.md` §5 explains why the
statistical error is not the dominant uncertainty and what the defensible claim
actually is. This was not smoothed over or re-tuned.
