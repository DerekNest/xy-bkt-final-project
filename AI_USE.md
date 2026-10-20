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
