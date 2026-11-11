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

### Results (run after the pre-registration was committed in 1a55802)

Full tables: `results/stage6/probes_tables.md`. Machine-readable version with
per-seed values and chosen hyperparameters: `results/stage6/probes_summary.json`.
Figures: `figures/stage6/fig22_probes_L16.png`, `fig22_probes_L32.png` and
`fig22_probes_L16_sweep.png`. The whole run took 10.2 min.

**Best probe per target, latent_dim 4** (seed-mean test R², 95% CI):

| L | model | ρ_v resid | \|m\| resid | energy resid | T pooled |
|---|---|---|---|---|---|
| 16 | PCA | 0.050 [0.039, 0.061] mlp | 0.264 mlp | 0.042 quad/mlp | 0.886 mlp |
| 16 | AE | 0.018 [0.010, 0.024] mlp | 0.219 mlp | 0.020 mlp | 0.504 mlp |
| 16 | β-VAE β_KL=1 | 0.017 [0.010, 0.023] mlp | 0.215 mlp | 0.019 mlp | 0.442 mlp |
| 16 | β-VAE β_KL=100 | 0.035 [0.027, 0.044] mlp | 0.167 mlp | 0.031 mlp | 0.669 mlp |
| 32 | PCA | 0.012 [0.006, 0.018] mlp | 0.232 mlp | 0.016 quad | 0.924 mlp |
| 32 | AE | 0.006 [0.003, 0.009] mlp | 0.178 mlp | 0.008 mlp | 0.544 mlp |
| 32 | β-VAE β_KL=1 | 0.005 [0.002, 0.007] quad/mlp | 0.196 mlp | 0.008 mlp | 0.522 mlp |

The linear probe scores |R²| < 0.01 on every residual target for every model.

**Against the pre-registered categories:**

* **ρ_v residual.** No AE or β-VAE model reaches the 0.05 recovery threshold,
  at any β_KL, L or latent_dim. The best is 0.035 (AE at latent_dim 32, and
  β-VAE at β_KL = 100, L = 16). Almost every nonlinear probe CI excludes zero,
  so by the pre-registered definition these are **weak traces**. One row
  formally meets the recovery criterion: PCA at latent_dim 4, L = 16, MLP,
  R² = 0.0503 with CI [0.039, 0.061]. It clears the threshold by 0.0003, its
  kNN score is below it (0.044), and it does not hold at L = 32 (0.012).
* **|m| reference: recovered** by kNN and the MLP for every model
  (0.17–0.48). The probes are therefore capable of finding a residual quantity
  the code holds.
* **Energy reference: not recovered** for any model. The maximum is 0.049
  (PCA, latent_dim 16, quadratic), and every AE/β-VAE row is ≤ 0.037.
* **T pooled: recovered** by the nonlinear probes (0.43–0.92) while linear R²
  is ≈ 0. This confirms directly the symmetry argument from Part A: T is in
  the code radially, and a linear probe cannot see it.

Strictly, this matches **none** of the three pre-registered outcomes. Outcome 2
needs both references recovered, and energy is not. Outcome 3 needs both to
fail, and |m| does not. The pre-registration did not anticipate a split
reference result. This is stated here rather than forcing the result into a
category.

**What the data supports.** The probes work, as |m| and T show. The latent
codes carry the within-temperature fluctuation of the *global* quantity |m|.
They carry almost none of the within-temperature fluctuation of the *local*
quantities, vortex count and energy: a few percent of variance, and the same
few percent for both. For every AE and β-VAE row, the quadratic and MLP R² for ρ_v
and for energy agree to within 0.015. PCA at latent_dim 16–32 is the exception,
where energy is higher by up to 0.028. The energy-only diagnostic shows these two targets are strongly linked
(energy residual alone predicts ρ_v residual at R² = 0.46 at L = 16 and 0.44
at L = 32). So the code is not missing vortices specifically. It is missing
within-T local disorder in general, and vortices are one part of that.

The honest wording is therefore **"present only as a weak trace, at the same
level as energy fluctuations"**. It is not "absent", and it is not "encoded but
not reconstructed".

**Other observations.**

* ρ_v recoverability falls with L: about 0.017 at L = 16 to about 0.005 at
  L = 32 for the AE and β-VAE. A fixed 4-dimensional code covers a smaller
  share of a larger lattice's local disorder.
* β_KL = 100 scores *higher* on ρ_v than β_KL = 1 at L = 16 (0.035 vs 0.017).
  A likely reason, not tested here: with only 1–2 live dimensions, more of
  the code goes to T and less to orientation. The T column agrees
  (0.67 vs 0.44).
* In the latent_dim sweep, the AE at 16–32 dimensions reaches 0.031–0.035 on
  ρ_v, while the β-VAE at β_KL = 1 drops to 0.006–0.020. This is consistent
  with the Stage 5 sweep, where the β_KL penalty only bites at large
  latent_dim.
* **kNN breaks down at latent_dim ≥ 32**, failing even the sanity target T
  (R² from −0.13 to −1.19). In a 32–64 dimensional standardised space,
  nearest neighbours are dominated by low-information dimensions and
  concentrate at one temperature. This was found before the main run and the
  probe was deliberately left unchanged. The kNN column is uninformative
  there, and the quadratic and MLP columns carry the result.
* The quadratic probe finds |m| at 0.06–0.12 for the AE where the MLP finds
  0.22. The AE stores |m| as a nonlinear function of radius, not as ‖z‖.

---

## Part C — Multivariate mutual information (KSG)

### The question in plain language

Mutual information asks: if I know the latent code z, how much less uncertain
am I about the vortex density? Stage 5 measured it in a way that both missed
and invented information. It looked at one latent dimension at a time, so it
missed anything stored in combinations such as the radius ‖z‖. It also pooled
all temperatures after subtracting each temperature's average, and that leaves
a hidden link through temperature (explained below). Part C measures it on the
whole code at once, separately inside each temperature, where there is no
temperature link left to exploit.

### Method

* **Estimator.** Kraskov–Stögbauer–Grassberger, algorithm 1, between the full
  standardised z and a scalar target, using `scipy.spatial.cKDTree` with the
  max-norm (`src/mutual_info.py`), for k = 3, 5 and 10.
* **Within temperature.** Each of the 32 temperature bins of the **test
  split** is estimated separately, with **n = 300 configurations per bin and
  no subsampling**. The bins are then averaged with bin-size weights (all
  equal here). Inside a bin, residualising is only a shift, which MI ignores,
  so it isn't needed.
* **Targets.** ρ_v, |m| and energy per spin, so the references come from the
  same estimator.
* **Ties.** ρ_v is a count divided by N, so many configurations share a value.
  Ties are broken with jitter of 10⁻⁶ of the within-bin s.d. A test checks that
  this reproduces the exact MI of a discrete-target mixture.
* **Null.** y is shuffled within each bin (k = 5, 5 shuffles per seed), which
  gives the estimator's noise floor at this n and d.
* **Tests** (`tests/test_mutual_info.py`):
  * analytic Gaussian MI, −½ ln(1 − ρ²), for 1-D z and for 4-D z with the
    information spread over all four dimensions;
  * MI ≈ 0 on independent variables;
  * a discrete target;
  * a test that the full-z estimate sees ‖z‖ while the per-dimension maximum
    does not;
  * a direct demonstration of the pooled-residual artefact.

### Calibration: KSG is badly biased at n = 300 above d ≈ 8

The latent was replaced by a Gaussian with known MI, embedded in d dimensions
(`results/stage6/ksg_calibration.json`). Fraction of the true MI recovered at
k = 5, true MI = 0.2 nats:

| d | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| recovered | 100% | 78% | 51% | 30% | 15% | 6% |

At true MI = 0.05 the estimate is unbiased up to d = 4 and indistinguishable
from zero by d = 32. The real data agree. The |m| reference falls from about
0.09 nats at latent_dim 8 to 0.002 at latent_dim 64, while Part B's MLP
recovers |m| *better* at latent_dim 64 (R² 0.30) than at latent_dim 4 (0.22).
**KSG results at latent_dim ≥ 16 are therefore not interpretable, even as a
ranking.** The brief asked for the flag at 32 and 64; the calibration extends
it to 16. Latent_dim 8 is biased low by roughly half. Only the latent_dim 4
comparisons, where PCA, AE and β-VAE share the same d and so the same bias,
are reliable.

### Results (latent_dim 4, k = 5, seed mean ± s.d.)

| L | model | I(z; ρ_v \| T) | I(z; \|m\| \| T) | I(z; e \| T) |
|---|---|---|---|---|
| 16 | PCA | 0.026 | 0.194 | 0.046 |
| 16 | AE | 0.006 ± 0.003 | 0.075 ± 0.004 | 0.010 ± 0.003 |
| 16 | β-VAE β_KL=1 | 0.009 ± 0.004 | 0.095 ± 0.003 | 0.017 ± 0.003 |
| 16 | β-VAE β_KL=100 | 0.027 ± 0.021 | 0.158 ± 0.086 | 0.033 ± 0.022 |
| 32 | PCA | 0.016 | 0.222 | 0.013 |
| 32 | AE | 0.000 ± 0.003 | 0.108 ± 0.007 | 0.003 ± 0.002 |
| 32 | β-VAE β_KL=1 | 0.006 ± 0.001 | 0.136 ± 0.002 | 0.002 ± 0.006 |
| 32 | β-VAE β_KL=100 | 0.011 ± 0.003 | 0.160 ± 0.012 | 0.010 ± 0.008 |

The within-bin shuffle null is −0.003 to +0.003 ± 0.002–0.006 for every row.
The spread across k is ≤ 0.019 nats for ρ_v and energy. For |m| it reaches
0.11, with k = 10 lowest, which is the large-k bias the calibration shows at
higher MI. Full tables: `results/stage6/ksg_tables.md`. Per-temperature curves:
`figures/stage6/fig23_ksg_per_temperature_L{16,32}.png`.

**This agrees with Part B.** |m| is clearly in every code. ρ_v and energy are
at most a few hundredths of a nat, and they track each other. For the AE at
L = 32, I(z; ρ_v | T) is at the null. The per-temperature curves show no
feature in I(z; ρ_v | T) near T_BKT. I(z; |m| | T) rises sharply above
T ≈ 1.05, in the disordered phase, where |m| fluctuates most relative to its
mean.

### Does the PCA-vs-AE gap survive?

**The direction survives. The size does not, and the old numbers were almost
entirely an artefact.** The 2×2 decomposition below uses the same KSG
estimator (k = 3) on the same L = 32 latents (seed 0):

| model | pooled residuals, per-dim max (Stage 5 method) | pooled, full z | within-T bins, per-dim max | within-T bins, full z (Stage 6) |
|---|---|---|---|---|
| PCA | 0.187 | 0.264 | 0.020 | 0.016 |
| AE | 0.025 | 0.121 | 0.009 | −0.002 |

* The first column reproduces the Stage 5 values (0.172 and 0.029) to within
  the subsampling and estimator differences.
* **The per-dimension maximum was not the main problem.** Pooling residuals
  across temperature was. Moving from pooled residuals to within-T bins cuts
  PCA from 0.187 to 0.020 nats, a factor of about 9.
* Pooled residuals carry information about T through their *spread*. At high
  T both the latent and ρ_v fluctuate more, so a large |residual| in one goes
  with a large |residual| in the other, even when they are independent at
  fixed T. `test_pooled_residuals_manufacture_mi_that_binning_does_not`
  constructs exactly this case and gets pooled MI > 0.05 with binned MI ≈ 0.
* The full-z estimate on pooled residuals is *larger* still (0.264, 0.121),
  because the spread lives in the radius.

So PCA does retain a little more within-T vortex information than the
autoencoders: 0.016 vs ≈ 0 nats at L = 32, and 0.026 vs 0.006 at L = 16,
both above the null. That is consistent with Part B, where PCA has R² of 0.012
vs 0.006 at L = 32 and 0.050 vs 0.018 at L = 16. But "a factor of 3–6 on
0.17 nats" in `results_summary.md` §3–4 is wrong in magnitude. The within-T
MI of every latent_dim 4 code with ρ_v is at most about 0.03 nats. **The
§3 claim that the neural codes "retain 0.03–0.06 nats" within T was also
inflated by the same artefact.** The real values are 0.000–0.009 at
β_KL ≤ 10, and Part F must correct both.

---

## Part D — Location-matched vortex metric

### The question in plain language

At latent_dim 32–64, reconstructions have vortices again: the density slope
climbs to 0.15–0.34. The density slope only counts them. It can't tell a
decoder that puts vortices where the original had them from one that scatters
the right number at random. Part D pairs them up. A reconstructed vortex counts
as a match if the original has a vortex of the same sign within one plaquette.

### Method

* Part A found every reconstruction is decoded from μ, so no slope needed
  redoing.
* `observables.match_vortices`: a same-sign defect within Chebyshev distance 1,
  with periodic wrapping. Run on the **full L = 16 test split
  (n = 9600, 83 820 original defects)** for AE and β-VAE (β_KL = 1) at
  latent_dim 32 and 64, three seeds each, with PCA added as a reference.
  `src/vortex_match.py`, `results/stage6/vortex_match{.json,_tables.md}`.
* **Chance level.** Above T_BKT, defects are dense enough that a 3×3
  neighbourhood often holds a same-sign defect by accident. Each reconstruction
  is therefore also scored against the original of a *different* configuration
  at the same temperature. That keeps both densities and destroys only the
  spatial correspondence.
* **One-to-one bound.** The matching is reachability: one reconstructed defect
  can "recover" two adjacent originals. A strict one-to-one pairing can use
  each defect only once, so its recall is at most min(matched originals,
  matched reconstructions) / originals. That bound is reported next to the
  reachability recall.

### Results (all temperatures, seed mean ± s.d.)

| latent_dim | model | density slope | precision | recall | recall, 1-to-1 bound | F1 | chance precision | chance recall |
|---|---|---|---|---|---|---|---|---|
| 32 | PCA | 0.160 | 0.844 | 0.152 | 0.123 | 0.258 | 0.371 | 0.063 |
| 32 | AE | 0.184 ± 0.006 | 0.857 ± 0.002 | 0.181 ± 0.007 | 0.149 | 0.299 ± 0.010 | 0.360 | 0.073 |
| 32 | β-VAE | 0.152 ± 0.001 | 0.867 ± 0.003 | 0.146 ± 0.001 | 0.119 | 0.250 ± 0.001 | 0.379 | 0.061 |
| 64 | PCA | 0.265 | 0.948 | 0.289 | 0.233 | 0.443 | 0.364 | 0.104 |
| 64 | AE | 0.337 ± 0.007 | 0.915 ± 0.003 | 0.369 ± 0.007 | 0.309 | 0.526 ± 0.006 | 0.342 | 0.132 |
| 64 | β-VAE | 0.200 ± 0.006 | 0.939 ± 0.004 | 0.208 ± 0.007 | 0.168 | 0.341 ± 0.009 | 0.377 | 0.079 |

**The vortices that come back are in the right places.**
* Precision is 0.84–0.95, against a chance level of 0.34–0.38. When a
  decoder draws a vortex, roughly nine times in ten there is a real
  same-sign vortex within one plaquette of it.
* What the decoders lose is *recall*: they reproduce 12–31% of the original
  defects (one-to-one bound), and the rest are simply not drawn.
* Spurious defects are rare. This is a decoder that omits, not one that
  invents.
* Recall tracks the density slope closely. The slope's shortfall is almost
  entirely missing vortices, not misplaced ones.

**β_KL costs recall, not precision.** At latent_dim 64 the β-VAE's precision
(0.939) is as high as the AE's (0.915). Its recall is little more than half
(0.208 vs 0.369, or 0.168 vs 0.309 one-to-one). The KL penalty makes the
decoder drop more vortices, but the ones it keeps are just as correctly
placed.

**Below T_BKT** there are only 2228 original defects in the whole test split.
Only the AE at latent_dim 64 recovers a
meaningful share (recall 0.18, precision 0.83, chance 0.03). Every other model
recovers ≤ 4.5%. The β-VAE at latent_dim 64 draws 23 defects in total below
T_BKT. The density-slope column is the all-temperature slope, repeated in the
per-regime tables of `vortex_match_tables.md` for reference.

**Figure.** `figures/stage6/fig24_matched_vortices_L16_ld64.png` shows one
test configuration at T = 1.10. It was picked by a fixed rule: the median
defect count in that temperature bin, chosen before any reconstruction was
looked at. The original has 10 defects. The AE draws 6, all matched, and
recovers 8 of the 10 by reachability, which illustrates the two-for-one
effect the one-to-one bound corrects. The β-VAE draws 2, both matched.
Neither draws a spurious defect.

---

## Part E — Systematic error on T_BKT

### The question in plain language

Stage 1 estimated T_BKT by finding, for each lattice size, the temperature
T*(L) where the helicity modulus crosses 2T/π. It then extrapolated those four
points to infinite size. The quoted ±0.0023 covered only Monte Carlo noise. It
did not cover the choices made along the way: which curve to extrapolate with,
whether the smallest lattice belongs in the fit, and how T*(L) is read off a
temperature grid with 0.02 spacing. Part E makes each of those choices both
ways and measures how far the answer moves.

### Method

* `src/tbkt_systematics.py`. **2 × 2 × 2 = 8 variants**:
  * fit form A, T_BKT + a/(ln L)², or form B, T_BKT + a/(ln L + c)² with c
    free;
  * all four sizes, or L = 8 dropped;
  * linear interpolation between grid points (as in Stage 1), or a local
    quadratic through the four grid points around the crossing.
* **Statistical errors by block bootstrap of the per-chain data.** Each of the
  128 chains is cut into the 20 blocks the Stage 1 jackknife used. Blocks are
  resampled independently per chain, and Υ(T), T*(L) and every fit are
  recomputed in each of 2000 draws. Υ is linear in four block means, so this
  is exact and fast (24 s).
* **Rule for the combined result, written into `combine()` before the run:**
  * the central value and stat error come from the Stage 1 choice (A, all
    sizes, linear interpolation);
  * sys is half the full range of central values over every variant with
    ≥ 1 degree of freedom;
  * form B with L = 8 dropped has three points and three parameters, so it
    has 0 dof. It is an exact interpolation with no quality measure, so it is
    reported but does not set sys.

### Results

| variant | T_BKT | stat | χ²/dof | note |
|---|---|---|---|---|
| A, all L, linear (Stage 1) | 0.9001 | 0.0023 | 0.13 / 2 | |
| A, all L, quadratic | 0.9002 | 0.0024 | 1.28 / 2 | |
| A, no L=8, linear | 0.8985 | 0.0055 | 0.02 / 1 | |
| A, no L=8, quadratic | 0.8959 | 0.0062 | 0.70 / 1 | |
| B, all L, linear | 0.8956 | 0.0762 | 0.04 / 1 | c = 0.31 |
| B, all L, quadratic | 0.8892 | 0.0867 | 0.90 / 1 | c = 0.73 |
| B, no L=8, linear | 0.9051 | 0.2307 | 0 dof | c on its bound in 62% of draws |
| B, no L=8, quadratic | 0.9130 | 0.1763 | 0 dof | c on its bound (central fit and 71% of draws) |

**T_BKT = 0.9001 ± 0.0023 (stat) ± 0.0055 (sys).** This is +0.0072 from
Hasenbusch's 0.8929. That is **1.2σ** with stat and sys combined in
quadrature, against 3.2σ on stat alone. **Under the pre-set rule the result is
consistent with the literature value.**

Details that matter for interpreting that number:

* **The bootstrap reproduces the Stage 1 statistical error** (0.0023 against
  0.0023). Stage 1's Gaussian resampling of Υ was sound. What it lacked was a
  systematic term.
* **The systematic is dominated by form B, and form B is poorly constrained.**
  Four sizes from 8 to 32 barely constrain c, so its own bootstrap s.d. is
  0.08. On that error, its central values (0.8956, 0.8892) are within 0.15σ of the
  other variants that set sys, so most of the spread they add is noise in a
  three-parameter fit to four points. If sys is taken from the four form-A variants only,
  it is 0.0021 and the gap is **2.3σ**. Both numbers are reported; the
  pre-set rule gives 1.2σ.
* **Interpolation is a small effect for the all-sizes fit.** T*(L) moves by
  −0.0006 to +0.0013 between linear and quadratic, which shifts T_BKT by only
  0.0001 with all four sizes. With L = 8 dropped it shifts by 0.0026, because
  the lever arm is shorter.
* **The direction of the finite-size bias is as expected.** T*(L) decreases
  monotonically with L (0.961, 0.935, 0.926, 0.922), approaching from above.
  Dropping L = 8 moves the form-A estimate *down*, towards 0.8929 (0.9001 to
  0.8985, or 0.8959 with quadratic interpolation). The crossings curve
  downward in 1/(ln L)² as L grows, so a straight-line extrapolation from
  small lattices lands high. Larger lattices would be needed to pin this down;
  L ≤ 32 gives a range in 1/(ln L)² of only 0.08–0.23.
* **χ²/dof of 0.065 for the Stage 1 fit** means the four points scatter less
  about the line than their error bars allow. With 2 dof that happens often
  enough by chance (p ≈ 0.94) to say nothing on its own.

Figure: `figures/stage6/fig25_tbkt_systematics.png`, showing T*(L) against
1/(ln L)² for both interpolations, all eight fits, and the reference.
Full output: `results/stage6/tbkt_systematics{.json,.md}`.

---

## Part F — Rewrite of `docs/results_summary.md`

Done after Derek approved Parts B–E. The pre-Stage-6 version is in git history
(commit `2c41f4e` and earlier). How each of the ten requested changes was
handled:

1. **Latent-content claims.** §2 is rewritten around the Part B probes and the
   Part C KSG estimates. "Absent" is replaced by "not linearly decodable, and
   only a weak trace nonlinearly, at the level of energy fluctuations". The
   old claim is kept in a marked correction box.
2. **Why pooled linear R² ≈ 0.** New §2.2 gives the covariance argument and
   points to the §5 PCA example (Pearson 0.009 vs MI 0.79 nats for |m|).
3. **Helicity modulus.** §0 states that Υ is a per-(L, T) ensemble quantity,
   used only to validate the Monte Carlo data and locate T_BKT. All
   per-configuration comparisons use ρ_v, |m| and energy.
4. **Order parameter.** §0 gives |m| ∼ L^(−η/2) below T_BKT, so |m| vanishes as
   L → ∞ but remains large at accessible L. A check from our own data was
   added: at T = 0.90 the L = 8 → 32 ratio is 0.846, against 0.841 predicted.
5. **Posterior collapse.** §1 lists it as the third way to lose vortices,
   with the Part A active-unit thresholds.
6. **μ or sample.** Stated in the preamble: reconstructions are decoded from μ.
7. **Vortex metric.** The Part D table sits in §8b next to the density slope,
   with the chance baseline and the one-to-one bound.
8. **T_BKT.** §0 reports 0.9001 ± 0.0023 ± 0.0055 and 1.2σ (2.3σ with the
   systematic from form A only), with the direction of the finite-size bias.
9. **Prior work.** New §9. Volumes, article numbers and dates for Hu, Singh &
   Scalettar (PRE 95, 062122, 2017) and Beach, Golubeva & Melko (PRB 97,
   045207, 2018) were checked on the APS abstract pages. Hasenbusch (J. Phys.
   A 38, 5869, 2005) was checked through arXiv and a library record. Those
   two disagree on the last page, so only the first page is cited. The
   summaries of the two ML papers are drawn from their abstracts, and the
   document says so.
10. **Terminology.** "Unsupervised methods" and "conventional
    symmetry-breaking transitions" are used.

The rewrite also corrects claims the brief did not list but Stage 6 overturned:
* §3–4's within-T MI values (0.172 nats for PCA and "a factor of 3–6") were
  inflated by pooling residuals across temperature.
* The §10 "if continued" list dropped two items that are now done (the
  latent_dim sweep and the location-matched metric) and gained two more.

### Revision after review of the rewrite

Two reviews of the Part F rewrite led to these changes:

* **Pre-registration.** §2.3 now quotes the committed rule, with commit hashes
  and times (`1a55802` at 12:31, before the results in `41f6d1d` at 12:45),
  and reports the count: 0 of 18 AE/β-VAE rows recover ρ_v, and 18 of 18 show
  a weak trace. It also states that the 0.05 cutoff was my operationalisation
  of the brief's "clearly above zero". Under a CI-only reading, all 18 rows
  would be outcome 1, "encoded but not reconstructed".
* **"Same level as energy"** is pinned to one meaning: about as much
  information about the vortex count as about the energy, with the numbers.
  The stronger claim, that the vortex signal is no more than energy alone
  predicts, is marked as untested.
* **The two latent_dim 64 figures are labelled as different metrics:** the
  density regression slope is 40% lower (0.206 vs 0.341), and one-to-one
  recall is 46% lower (0.168 vs 0.309). The comparison is β-VAE β_KL = 1
  against the AE. The recall figure is reconciled with the drawn-defect count
  (47% fewer) and precision.
* **T_BKT.** §0 now has the table of all eight variants, and notes that the
  systematic is probably one-sided because every variant that sets it lies at
  or below the Stage 1 value. It also notes that the combination rule was
  committed together with the results, so git does not prove it came first.
* **η.** §0 notes that the |m| check uses the critical η = 1/4, and works only
  because T = 0.90 is near T_BKT.
* **Headline.** It now names the AE-overtakes-PCA flip at latent_dim ≥ 16.
* **Prior work.** §9 was rewritten from the arXiv full texts of the two ML
  papers. This corrected an error: the earlier text said Hu et al. used an
  autoencoder on the XY model, but their autoencoder was applied to the Ising
  model only. Kingma & Welling (ICLR 2014) and Higgins et al. (ICLR 2017) were
  added to a reference list.

---

## Part B2 — Energy-controlled probe (added after review)

### The question in plain language

Within a single temperature, configurations with more vortices also have higher
energy, because each vortex costs energy. Part B found that the latent predicts
a little of the vortex count and about the same small amount of the energy. So
the small vortex signal could simply *be* the energy signal. This part asks
whether the latent knows anything about the vortex count **beyond** what the
energy already tells you.

### Method (fixed before running)

For every Part B model, on the same train/val/test splits and the same
within-T residual targets:

* **Primary.** Predict the ρ_v residual from the energy residual alone, and
  separately from [z, energy residual]. The quantity of interest is
  ΔR² = R²([z, e]) − R²([e]) on test. The same probe family is used on both
  sides of the difference: linear, quadratic/radial ridge, kNN and the MLP,
  with the Part B hyperparameter grids chosen on val.
* **Control direction.** Predict the energy residual from the ρ_v residual
  alone and from [z, ρ_v residual]. This shows whether z carries energy
  information beyond the vortex count, for example spin-wave energy.
* **Statistics.** Seed mean ± s.d. The 95% CI comes from the Part B block
  bootstrap, with the *same* resampled rows for both terms of the difference
  and for every seed.

### Pre-registered reading

* **z carries vortex-specific information** if, for the quadratic or MLP
  probe, the seed-mean ΔR² has a 95% CI entirely above zero. kNN counts only
  at latent_dim ≤ 16, because Part B showed it breaks down above that. The
  size of ΔR² is always reported, and there is no magnitude threshold.
* **No vortex-specific information is detected** if every eligible CI
  includes zero or lies below it. A CI below zero means adding z hurts the
  prediction, which is overfitting, and is read as no added information.
* This is judged separately for each model row, as in Part B.

**Found while testing, before the run.** On synthetic data where z is pure
noise, linear, quadratic and MLP give ΔR² ≈ 0 (|ΔR²| < 0.003). kNN gives
ΔR² ≈ −0.04, because the extra dimensions dilute its neighbour distances. So
kNN's ΔR² is biased *downward*. It cannot produce a false "yes" under the rule
above, but it can mask a real effect. The rule is unchanged, and the
quadratic and MLP columns are the ones to read.

### Results (run after the rule was committed in 38a86d3)

`results/stage6/energy_control_{summary.json,tables.md}`. The run took 8.7 min.

* **Pre-registered verdict: yes, for all 24 model rows.** For every row the
  MLP's ΔR² has a 95% CI above zero: +0.009 to +0.059 overall, and +0.011 to
  +0.042 for the AE and β-VAE. The MLP is the best probe in every row.
* **The quadratic probe adds almost nothing:** −0.003 to +0.016 at
  latent_dim ≤ 16, and negative at ≥ 32. The gain is a nonlinear interaction
  between z and energy.
* **Suppressor signature.** At L = 32 the gain (about 0.025) is about five
  times what z predicts on its own in Part B (about 0.005).
* **Reverse control.** z adds −0.001 to +0.014 to the energy prediction given
  ρ_v for the AE and β-VAE, and up to +0.041 for PCA at latent_dim 4.
* **Exploratory, after the run, not pre-registered.** Adding the true |m|
  residual to energy gives ΔR² = +0.023 (L = 16) and +0.011 (L = 32) with the
  MLP. That accounts for the AE/β-VAE gain at L = 16, β_KL ≤ 10, but not at
  L = 32, at β_KL = 100, or for PCA.

**Reading.** The rule's wording, "z carries vortex-specific information", says
more than the test measures. ΔR² > 0 shows that z helps predict the vortex
count *given* the energy. It does not distinguish z holding vortex
information from z holding global modes (|m|, long-wavelength spin waves)
that help split the energy into vortex and non-vortex parts. By the letter of
the rule the verdict is yes. Whether it is vortex-specific is unresolved. The
decisive follow-up would condition on energy, |m| and the lowest Fourier
modes together. It has not been run.

---

## Part B3 — Does z add anything beyond energy and the global modes?

### The question in plain language

Part B2 showed that z helps predict the vortex count once the energy is known.
It left open *why*. z might know about vortices. Or z might know about the
large-scale, smooth part of the spin field, which carries part of the energy.
Knowing the smooth part would let a flexible probe subtract it and attribute
what remains to vortices. This part hands the probe the large-scale
information directly, then asks whether z still adds anything.

### Method (fixed before running)

* **Covariates C**, all residualised within temperature on train-split means:
  * the energy residual;
  * the |m| residual;
  * the spin power spectrum P(k) = Σ_a |s_a(k)|² at the three lowest
    wavevector shells: kL/2π ∈ {(1,0), (0,1)}, {(1,1), (1,−1)},
    {(2,0), (0,2)}. That is six features, each invariant under global spin
    rotation, reflection and lattice translation, like every target.
  * The shell count of three is fixed here and will not be changed after
    seeing results.
* **Test.** ΔR² = R²(ρ_v residual | [z, C]) − R²(ρ_v residual | C). It uses
  the same probes, grids, splits and paired block bootstrap as Part B2, for
  all 60 models, on the test split.
* `src/global_control.py`. Feature tests are in
  `tests/test_global_control.py`.

### Pre-registered reading

* **z adds information beyond energy and the lowest global modes** if, for the
  quadratic or MLP probe, the seed-mean ΔR² has a 95% CI entirely above zero.
  kNN counts only at latent_dim ≤ 16. Judged per model row.
* **Otherwise**, z adds nothing detectable beyond C. The Part B2 gain is then
  attributed to z's global content, and the write-up says "no vortex-specific
  information detected in the latent".
* A "yes" here still does not prove the information is vortex-specific. z
  could hold global modes beyond the third shell, or other non-vortex local
  structure. In that case the write-up will say "information beyond energy and
  the three lowest modes", not "vortex information".

### Results (run after the rule was committed in 06a775b)

`results/stage6/global_control_{summary.json,tables.md}`. The run took 8.0 min.

The global covariates predict the ρ_v residual better than energy alone:
R²(C) ≈ 0.51 against 0.46 at L = 16, and 0.47 against 0.45 at L = 32 (MLP).
The large-scale spin structure itself carries vortex-relevant information.

**Pre-registered verdict: yes for 14 of 24 rows, no for 10.** MLP ΔR²
(Part B2, energy only → Part B3, full global set C), latent_dim 4:

| model | L = 16 | L = 32 |
|---|---|---|
| PCA | +0.059 → **+0.019** (yes) | +0.057 → **+0.028** (yes) |
| AE | +0.020 → +0.000 (no) | +0.026 → **+0.012** (yes) |
| β-VAE 0.01 | +0.022 → −0.001 (no) | +0.025 → **+0.007** (yes) |
| β-VAE 1 | +0.016 → −0.003 (no) | +0.024 → **+0.010** (yes) |
| β-VAE 10 | +0.013 → +0.001 (no) | +0.023 → **+0.009** (yes) |
| β-VAE 100 | +0.042 → **+0.008** (yes) | +0.033 → **+0.016** (yes; quadratic +0.017) |

The L = 16 latent_dim sweep:
* latent_dim 8: yes for the β-VAE (+0.005), no for the AE.
* latent_dim 16: yes for all three models (+0.006 to +0.012).
* latent_dim 32: yes for the AE (+0.008), no for the β-VAE and PCA.
* latent_dim 64: no for all three. Every MLP ΔR² is zero or negative: with
  72 inputs the joint probe overfits, which the rule reads as no added
  information.

**Reading, in the words fixed before the run.**
* **L = 16, latent_dim 4, β_KL ≤ 10.** The Part B2 gain is fully accounted for
  by energy, |m| and the three lowest Fourier shells. **No vortex-specific
  information is detected in the latent.**
* **L = 32 (all latent_dim 4 rows), PCA, β_KL = 100 and latent_dim 8–32.** z
  carries information beyond energy and the three lowest modes, ΔR² ≤ 0.03.
  As pre-registered, this is "information beyond energy and the three lowest
  modes", not "vortex information". The global set removes half to
  two-thirds of the B2 gain in each of these rows.
* **What C leaves out** (not tested). There are two candidates:
  * Modes beyond the third shell. The three shells reach |k| ≤ 2·(2π/L), so
    they cover a smaller physical wavelength range at L = 32 than at L = 16,
    which fits the gain surviving at L = 32.
  * The split of low-k fluctuations into components parallel and
    perpendicular to m. This is invariant, but the power spectrum does not
    capture it. PCA's components encode it directly, which fits PCA having
    the largest residual.

### Corrections found while preparing the talk (2026-11-11)

Checked against `results/` before changing anything:
* **The β_KL = 100 row of the §2.1 table was wrong.** The pooled linear R²
  at L = 32 is |m| 0.24 ± 0.13 (seeds 0.38, 0.27, 0.07), T 0.25 ± 0.13 and
  ρ_v 0.30 ± 0.18. The table had seed 0's |m| and T values next to ρ_v's
  spread. fig19 was always correct.
* **The |m| range was wrong.** The within-temperature |m| best-probe range
  for the AE and β-VAE is 0.17–0.38; 0.48 is PCA.
* **The residual bound needs a qualifier.** The L = 32 residual ΔR² ≤ 0.017
  (Part B3) is for the AE and β-VAE; PCA's is +0.028.
* **Not an error.** At k = 4 the PCA capacity curve (0.020) sits below the
  trained PCA (0.029) because the curve's PCA is fitted on an 8000-configuration
  training subsample (`analyze.pca_capacity_curve`), and the trained model on
  the full training split. From k = 8 up the two agree to within 0.003.
* **Rounding.** The downward T_BKT error is √(0.00225² + 0.00549²) =
  **0.0059** from the unrounded values. The earlier "0.0060" combined the
  already-rounded 0.0023 and 0.0055. The significance (1.2σ) is unchanged.
  fig25 now draws this asymmetric bar, and fig21(b) labels only the trained
  widths, because the default log ticks overlapped.
