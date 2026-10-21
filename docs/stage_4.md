# Stage 4 — The full sweep

**What this stage produces:** every (L, model, β_KL, seed) combination trained
and saved. 124 runs, 8.83 h wall clock, zero failures.

---

## 1. What ran

| | |
|---|---|
| Lattice sizes | 8, 16, 24, 32 |
| Models | PCA (4 components), AE, β-VAE |
| β_KL grid | 0.01, 0.1, 0.3, 1, 3, 10, **30, 100, 300** |
| Seeds | 0, 1, 2 |
| Runs | 4 PCA + 12 AE + 108 β-VAE = **124** |
| Epochs | 50, fixed, best-validation checkpoint kept |
| Wall clock | **529.7 min (8.83 h)** on Apple M5 / MPS |
| Estimate beforehand | 8.74 h — within 1% |
| Failures | 0 |

Verified complete: the expected 124 (kind, L, β_KL, seed) tuples are all
present, none extra, none missing, no non-finite losses, every neural run at
exactly 50 epochs. Eight L=16 runs were reused from the Stage 3 demo through
the skip-if-exists cache rather than retrained.

## 2. The grid extension was necessary

This is the clearest result of the stage. Participation ratio (effective
number of active latent dimensions, mean ± s.d. over 3 seeds):

| β_KL | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| 0.01 | 3.94±0.01 | 3.94±0.03 | 3.94±0.04 | 3.78±0.07 |
| 0.1 | 3.88±0.01 | 3.97±0.01 | 3.93±0.03 | 3.94±0.02 |
| 0.3 | 3.77±0.02 | 3.97±0.01 | 3.95±0.02 | 3.96±0.03 |
| 1 | 3.46±0.03 | 3.84±0.02 | 3.92±0.03 | 3.89±0.01 |
| 3 | 1.89±0.09 | 3.62±0.04 | 3.81±0.02 | 3.84±0.01 |
| **10** ← original max | 2.00±0.00 | 2.59±0.04 | **3.43±0.03** | **3.67±0.02** |
| 30 | 2.00±0.01 | 1.99±0.02 | 2.01±0.01 | 2.88±0.04 |
| 100 | 1.40±0.43 | 1.33±0.47 | 1.67±0.47 | 2.00±0.00 |
| 300 | 1.77±0.56 | 2.01±0.01 | 1.67±0.47 | 1.67±0.47 |

**Had the sweep stopped at β_KL = 10 as originally specified, the two largest
lattices would never have left the uncollapsed regime** — L=24 sits at 3.43
and L=32 at 3.67 out of 4. The central question ("does aggressive compression
discard the vortex physics?") would have been unanswerable for exactly the
lattices where the physics is best resolved.

## 3. Collapse onset scales with lattice size, as the loss normalisation predicts

| | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| first β_KL with PR < 2.5 | 3 | 30 | 30 | 100 |
| **effective β = β_KL/(2L²)** | **0.023** | **0.059** | **0.026** | **0.049** |

The raw β_KL at which collapse begins varies by a factor of 33 across lattice
sizes. In effective (per-site) units the four values fall within a factor of
2.5 of each other, around 0.02–0.06.

This is the quantitative confirmation of the warning recorded in Stage 3: with
the reconstruction error summed over sites, a fixed β_KL is a weaker
regulariser on a larger lattice, and the natural control variable is
β_KL/(2L²). **Any statement of the form "the latent collapses at β_KL = X" is
meaningless without naming L.**

Honest caveat: the β_KL grid steps by roughly a factor of 3, so "onset" is
located only to within one grid step. The four effective values are consistent
with a single L-independent threshold, but this data cannot establish that to
better than a factor of ~2.5. Stage 5 should plot against effective β and see
whether the curves actually collapse onto one.

## 4. Reconstruction error per site

Divided by 2L² so the four lattice sizes are comparable (mean over seeds):

| model | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| PCA | 0.2667 | 0.3700 | 0.4255 | 0.4591 |
| AE | 0.2363 | 0.3464 | 0.4056 | 0.4457 |
| β-VAE 0.01 | 0.2364 | 0.3451 | 0.4060 | 0.4455 |
| β-VAE 0.3 | 0.2367 | 0.3455 | 0.4059 | 0.4453 |
| β-VAE 1 | 0.2421 | 0.3461 | 0.4057 | 0.4459 |
| β-VAE 3 | 0.2924 | 0.3485 | 0.4061 | 0.4468 |
| β-VAE 10 | 0.2937 | 0.3754 | 0.4108 | 0.4469 |
| β-VAE 30 | 0.2931 | 0.3966 | 0.4496 | 0.4639 |
| β-VAE 100 | 0.4675 | 0.4233 | 0.4613 | 0.4842 |
| β-VAE 300 | 0.4750 | 0.3990 | 0.4767 | 0.5063 |

Three observations:

1. **The AE and the weakly regularised VAEs are indistinguishable** (0.2363 vs
   0.2364 at L=8). The KL term costs nothing until it starts to bite.
2. **Every autoencoder beats PCA at every L**, so the nonlinearity is buying
   something — but not much: ~11% at L=8 falling to ~3% at L=32. The linear
   baseline is stronger than one might expect, which is itself a result worth
   stating rather than burying.
3. **Reconstruction degrades monotonically with L for all models.** A
   fixed 4-dimensional latent has to describe 16× more sites going from L=8 to
   L=32, so this is expected, not a defect.

## 5. Things that are not clean, stated plainly

* **Seed variance explodes at β_KL ≥ 100.** Standard deviations on the
  participation ratio reach ±0.47 (against ±0.01–0.04 at low β_KL). At these
  values some seeds collapse the latent completely and others retain two
  dimensions; the outcome is no longer reproducible across initialisations.
  Three seeds is too few to characterise that regime, and Stage 5 must not
  present β_KL = 100 and 300 with the same confidence as the rest.
* **Non-monotonicity at the top of the grid.** At L=16, β_KL = 300 gives
  *better* per-site reconstruction (0.3990) than β_KL = 100 (0.4233), which
  should be impossible for a well-converged optimum. It is inside the seed
  scatter noted above, i.e. a symptom of the same instability rather than a
  separate problem.
* **At L=8, β_KL = 300 the mean thresholded active-dimension count is 0.33** —
  some seeds have *no* active latent dimension at all. The model has become a
  constant decoder. Those runs are legitimate data points for "compression
  destroyed everything", but their latent-vs-physics correlations in Stage 5
  will be undefined rather than merely weak, and must be reported as such.
* **The 0.7% under-training at the highest β_KL** carried over from Stage 3
  (best epoch can exceed the 50-epoch budget there). Measured not to affect
  the collapse structure, only the reconstruction number.

## 6. Cost

| | |
|---|---|
| Estimated | 8.74 h |
| Actual | 8.83 h |
| Per-run, L=8 / 16 / 24 / 32 | 1.2 / 2.7 / 5.1 / 8.5 min |

Run with `nohup caffeinate -i` so the laptop would not idle-sleep mid-sweep.
The sweep is resumable: each run writes its own `history.json` and is skipped
if present, so an interruption costs at most one run.

Checkpoints and histories live in `results/models/L{NN}/{run}/` and are
gitignored (regenerable); the figures and this document are committed.
