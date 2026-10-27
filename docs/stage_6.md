# Stage 6 — Review follow-ups

Two external reviews of `docs/results_summary.md` found that one of our central
claims was stronger than the evidence. We had written that vortex information is
*absent* from the latent code. What Stage 5 actually showed is narrower: the
information is not *linearly* decodable, and for these codes a linear probe
could not have found it even if it were there. Stage 6 tests the claim properly.

Everything in this stage is written to `results/stage6/` and `figures/stage6/`.
Nothing from Stages 1–5 is overwritten.

---

## Part A — Audit (no new compute)

Answers taken from the code as it stood at commit `daefb55`.

1. **MI aggregation.** `mutual_info_regression` gives one univariate score per
   latent dimension (`analyze.py:175–178`), and the stored per-model number is
   the **maximum** over dimensions (`analyze.py:361`, `np.nanmax`). That is a
   lower bound on I(z; y). It cannot see information spread over several
   dimensions, such as ‖z‖, and it depends on how well each code's axes line
   up with the target. Part C replaces it.
2. **μ or sample.** Reconstructions are decoded from the posterior mean μ
   (`models.py:339–342`; the model is in eval mode, `analyze.py:69`). No vortex
   slope has to be redone.
3. **fig19 R².** Pooled across temperature, on the full test split, with no
   residualisation (`analyze.py:873–901`). Under the O(2) symmetry an
   orientation-dominated z has zero covariance with any radially symmetric
   target, so R² ≈ 0 there says nothing about whether the information is
   present.
4. **Active units** (KL > 0.01 nats per dimension, test split). At β_KL = 1 all
   4/4 dimensions are live at every L and seed. At L = 32 they carry 2.3–3.3
   nats each, in two matched pairs. Collapse starts at β_KL ≥ 3 (L = 8),
   ≥ 30 (L = 16, 24) and ≥ 100 (L = 32). At L = 8, β_KL = 300, two seeds of
   three have no live dimension at all. In the latent_dim sweep at β_KL = 1
   every dimension is active (8/8 up to 64/64).
5. **T_BKT error.** The ±0.0023 is statistical only (Gaussian resampling of Υ
   by its jackknife width, then the weighted-fit intercept error). It has no
   fit-form or L_min systematic and no error from interpolating on the 0.02
   temperature grid. Part E adds these.

Also found: the Stage 5 within-T residualisation subtracted test-split means.
Part B uses train-split means instead.

---

## Part B — Nonlinear probes on the full latent

### The question in plain language

A latent code can *contain* a quantity without a straight line through z
predicting it. Our codes mostly store the direction of the magnetisation,
(m_x, m_y) = |m|(cos φ, sin φ). |m| is then the *radius* of the code, and a
straight-line fit cannot read a radius off a circle. So we try probes with more
freedom, and for each one we check that it can find quantities we know are in
the code (|m|, energy). Only then does a failure on vortex density mean
something.

### Targets

All targets are residualised **within temperature**: for each (L, T) we
subtract the mean computed on the **train split**, and the same train mean is
subtracted from val and test. This removes the trivial route "the code knows T,
and ρ_v depends on T".

| Target | Role |
|---|---|
| ρ_v residual | primary: is vortex information in z? |
| \|m\| residual | reference: known to be in z (it sets the code's radius) |
| energy residual | reference: within-T energy fluctuations |
| T, pooled (not residualised) | sanity reference |

### Probes

All are fit on train-split latents, with hyperparameters chosen on val and the
score computed on test. z is standardised with train statistics.

1. **Linear**: ordinary least squares on z. This is the Stage 5 baseline.
2. **Quadratic/radial**: ridge regression on [z, ‖z‖, z_i², z_i z_j (i < j)],
   which has 2d + 1 + d(d−1)/2 features (15 at d = 4, 2145 at d = 64). The
   ridge strength α is chosen on val from a log grid. This probe runs before
   the MLP because a success here is interpretable: the information sits in
   the radius or in pairwise products.
3. **kNN**: k-nearest-neighbour regression on standardised z, with k chosen on
   val from {5, 10, 20, 50, 100, 200}.
4. **MLP**: two hidden layers of 64 ReLU units, Adam (lr 1e-3, batch 256).
   Early stopping on val loss with patience 20 epochs, and the best-val weights
   are restored. The architecture is fixed in advance, not tuned.

### Models

* PCA, AE and β-VAE at latent_dim 4, at L = 16 and L = 32, with
  β_KL ∈ {0.01, 1, 10, 100}, 3 seeds each. PCA is deterministic, so it has a
  single run.
* The L = 16 latent_dim sweep (4, 8, 16, 32, 64): PCA, AE and β-VAE at
  β_KL = 1.

### Statistics

* Test R² = 1 − SSE/SST on the held-out test split.
* Mean ± s.d. over the three seeds.
* 95% CIs from a **block bootstrap** of the test split. Each temperature's
  test stretch is cut into contiguous blocks of 30 configurations, and blocks
  are resampled within each temperature, because neighbouring stored
  configurations are still mildly correlated in Markov time. The same
  resampled indices are used for every seed, so the CI is on the seed mean.
  1000 resamples.

### Pre-registered interpretation

Written before any probe was run. These are the operational definitions:

* A probe **recovers** a target if the seed-mean test R² is ≥ 0.05 **and** the
  lower end of its 95% bootstrap CI is > 0.
* A **weak trace** is a CI excluding zero with R² < 0.05. It is reported as
  such and does not count as recovery.

The outcomes are judged separately for each model row:

1. **Quadratic, kNN or MLP recovers the ρ_v residual.** Vortex information is
   in the latent in nonlinear form, and it is lost at the decoder. The headline
   for that model becomes "encoded but not reconstructed."
2. **Every probe fails on ρ_v while the |m| and energy references are
   recovered.** The information really is absent from the latent. The Stage 5
   headline stands, now backed by evidence.
3. **The references fail too.** The probes or targets are too noisy to
   conclude anything. This is reported as inconclusive.

One caveat is fixed before seeing results. ρ_v residual and energy residual are
correlated within T, because vortices cost energy. A probe that recovers energy
could recover part of ρ_v through that correlation alone. So if ρ_v is recovered,
we also report how much of it is explained by the energy residual alone. This is
a diagnostic and does not change the outcome categories above.
