# Results: does β-VAE compression keep or discard the vortex physics of the BKT transition?

**Short answer.** At the specified latent size of 4, every model discards the
vortices from its reconstructions: the β-VAE at every β_KL, the plain
autoencoder, and PCA alike. The latent code itself keeps only a weak trace of
vortex information, at the same level as energy fluctuations. β_KL is not the
binding constraint there; the width of the latent is. Once the latent is wide
enough to hold vortices (latent_dim 64), β_KL does matter. The KL penalty then
costs about 40% of the vortex density the same architecture reproduces without
it, and about half of the correctly placed vortices. The vortices it does keep
are just as well placed.

All numbers are measured on the held-out test split (9,600 configurations per
lattice size, 38,400 in total). Error bars are the spread over 3 training
seeds unless stated otherwise. Every reconstruction is decoded from the
posterior mean μ, never from a sample of z (`models.py:339–342`; Stage 6,
Part A). Stage 6 (`docs/stage_6.md`) re-tested the latent-content claims of an
earlier version of this document and corrected several of them. The
corrections are marked where they occur.

---

## 0. The Monte Carlo data and T_BKT

The configurations come from a Wolff cluster sampler. Stage 1 validated them
against the low-temperature spin-wave limit and against the location of the
transition. For each lattice size, the helicity modulus Υ crosses the line
2T/π at

| L | 8 | 16 | 24 | 32 |
|---|---|---|---|---|
| T*(L) | 0.9614 ± 0.0023 | 0.9353 ± 0.0017 | 0.9263 ± 0.0011 | 0.9222 ± 0.0022 |

Extrapolating with T*(L) = T_BKT + a/(ln L)² gives

> **T_BKT = 0.9001 ± 0.0023 (stat) ± 0.0055 (sys)**

against the literature value 0.8929 (Hasenbusch 2005). The statistical error is
a block bootstrap of the per-chain data. The systematic error is half the
spread over eight fit variants: two fit forms (with or without a shift c in
ln L + c), with or without L = 8, and linear or quadratic interpolation of
each crossing on the temperature grid (Stage 6, Part E). The offset is +0.0072,
which is **1.2σ** with both errors combined, compared with 3.2σ on the
statistical error alone. The systematic is dominated by the three-parameter
form, which four sizes constrain poorly. Taking the systematic from the
two-parameter form only gives 0.0021 and 2.3σ.

The offset has the sign finite-size scaling predicts. T*(L) falls
monotonically with L, approaching T_BKT from above. Dropping L = 8 moves the
estimate *down* (to 0.8985, or 0.8959 with quadratic interpolation), towards
the literature value. With L ≤ 32, 1/(ln L)² spans only 0.08–0.23, and a
straight-line extrapolation over that short range lands high.

**Υ is used for this and nothing else.** It is an ensemble quantity, a
property of the equilibrium distribution at each (L, T), built from a mean and
a second moment over thousands of configurations. A single configuration has
no helicity modulus. Υ therefore validates the Monte Carlo data and locates
T_BKT, and it never enters any per-configuration comparison. Every comparison
between a configuration, its latent code and its reconstruction uses
quantities defined configuration by configuration: the vortex density ρ_v,
the magnetisation |m| and the energy per spin.

**Why |m| is in the analysis at all.** The BKT transition has no conventional
order parameter. In the thermodynamic limit |m| → 0 at every T > 0
(Mermin–Wagner), so unlike conventional symmetry-breaking transitions there is
no ordered phase for |m| to detect. On a finite lattice, however, |m| stays
finite. Below T_BKT the correlations decay only as a power law, so
|m| ∼ L^(−η(T)/2) with η ≤ 1/4: it vanishes as L → ∞, but only as a small
power of L. Our own data are consistent with this: at T = 0.90, just above
T_BKT, |m| falls from 0.778 at L = 8 to 0.658 at L = 32. That is a ratio of
0.846, against (32/8)^(−1/8) = 0.841 for the critical η = 1/4. Above T_BKT, |m|
falls faster with L, so on the lattices studied it drops smoothly through the
transition region rather than vanishing. It is therefore the largest,
easiest-to-learn signal in a finite-L dataset, and it is exactly the quantity
an unsupervised model can latch onto without learning anything about vortices.
It is tracked deliberately, as a check on what the models actually encode.

---

## 1. The central result: reconstructions contain no vortices at latent_dim 4

Slope of ρ_v(reconstruction) regressed on ρ_v(original), where 1 is perfect
preservation and 0 is total loss:

| model | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| PCA | 0.052 | 0.029 | 0.013 | 0.010 |
| AE | 0.039±0.001 | 0.022±0.004 | 0.011±0.001 | 0.009±0.000 |
| β-VAE 0.01 | 0.035±0.002 | 0.020±0.002 | 0.015±0.001 | 0.009±0.001 |
| β-VAE 1 | 0.017±0.001 | 0.018±0.001 | 0.013±0.001 | 0.010±0.000 |
| β-VAE 10 | 0.000 | 0.003±0.002 | 0.009±0.001 | 0.007±0.001 |
| β-VAE 100 | 0.001±0.001 | 0.000 | 0.000 | 0.000 |

**No model exceeds a slope of 0.052.** At L = 32 the best is 0.010, so the
reconstructions carry one percent of the original vortex density. There the
originals average ρ_v = 0.0352 (about 36 defects per configuration), while AE
reconstructions average 0.00027. Only 1,237 of 9,600 reconstructions contain
even a single defect, against 7,594 of the originals.

`fig18` shows what this means. A T = 1.10 configuration with 18 defects and
rich local structure sits beside seven reconstructions (PCA, AE and every
β_KL), each a nearly uniform field with **zero** defects. The circular standard
deviation of the angle field falls from 0.595 in the original to 0.194 (AE)
and 0.013 (β_KL = 100).

There are three distinct ways a β-VAE can lose vortices, and this study meets
all three:

1. **Compression.** The latent is too narrow to hold them (§2, §2b).
2. **The decoder and its objective.** Whatever the code holds, the
   squared-error decoder has no incentive to draw defects (§2c).
3. **Posterior collapse.** Latent units switch off entirely, so the code holds
   nothing to decode. With an active unit defined as KL > 0.01 nats per
   dimension, all 4/4 units are live at β_KL ≤ 1 for every L and seed.
   Collapse begins at β_KL = 3 at L = 8 (2 of 4 live), at β_KL = 30 at
   L = 16 and 24, and at β_KL = 100 at L = 32. At L = 8, β_KL = 300, two of
   three seeds have **no** live unit. §7 shows these thresholds are governed
   by β_KL/(2L²).

## 2. What the latent code contains

> **Correction (Stage 6).** An earlier version of this section read the
> pooled linear R² below as showing that |m|, T and ρ_v are *absent* from the
> latent. That does not follow. A linear probe is blind to these quantities
> by symmetry, as explained next. Nonlinear probes and a multivariate
> mutual-information estimator were then run, and their results replace that
> claim.

### 2.1 What a linear probe sees

Fraction of each quantity linearly decodable from the 4-dimensional code,
pooled over all temperatures (`fig19`, L = 32):

| decoding target | β_KL = 0.01 | β_KL = 1 | β_KL = 100 |
|---|---|---|---|
| global orientation (m_x, m_y) | 0.70 | 0.84 | 0.90 |
| \|m\| | 0.02 | 0.001 | 0.38±0.18 |
| T | 0.01 | 0.001 | 0.39±0.18 |
| ρ_v | 0.02 | 0.000 | 0.30±0.18 |

The code is dominated by the global spin direction (m_x, m_y). PCA encodes it
exactly (R² = 1.000 for both components), because its leading components are
the uniform cos and sin modes. Orientation is the largest source of variance in
the dataset: var(m_x) + var(m_y) = 0.337 against var(|m|) = 0.069. It carries
no physics. Under the O(2) symmetry every orientation is equally likely at
every temperature, and a reconstruction objective cannot know to ignore it.

### 2.2 Why pooled linear R² ≈ 0 for |m|, T and ρ_v says nothing

Because the code is orientation-dominated, z is approximately a linear
function of (m_x, m_y) = |m|(cos φ, sin φ). The O(2) symmetry makes the angle
φ uniformly distributed and independent of |m|, of T and of ρ_v. For any
radially symmetric target f (any quantity that does not depend on the
direction of the magnetisation),

  Cov(z, f) ∝ E[|m| f] · E[(cos φ, sin φ)] = 0.

So a linear probe scores R² ≈ 0 **whether or not z contains the
information**. That is why T itself, which the code certainly reflects,
scores 0.001 at β_KL = 1. §5 already contains the clearest example: PCA's
components are exactly m_x and m_y, which determine |m| completely, yet their
Pearson correlation with |m| is 0.009. The information sits in the *radius*
of the code, and a straight line cannot read a radius.

### 2.3 What nonlinear probes see (Stage 6, Part B)

Four probes were fit on train-split latents, tuned on validation and scored on
test: linear; ridge on [z, ‖z‖, z_i², z_i z_j]; k-nearest neighbours; and a
two-layer MLP. Targets were residualised within temperature using train-split
means, so a code that merely knows T cannot score. The interpretation was
pre-registered and committed before any probe was run. Best probe, test R²,
latent_dim 4:

| L | model | ρ_v residual | \|m\| residual | energy residual | T, pooled |
|---|---|---|---|---|---|
| 16 | PCA | 0.050 | 0.264 | 0.042 | 0.886 |
| 16 | AE | 0.018 ± 0.004 | 0.219 | 0.020 | 0.504 |
| 16 | β-VAE 1 | 0.017 ± 0.001 | 0.215 | 0.019 | 0.442 |
| 32 | PCA | 0.012 | 0.232 | 0.016 | 0.924 |
| 32 | AE | 0.006 ± 0.001 | 0.178 | 0.008 | 0.544 |
| 32 | β-VAE 1 | 0.005 ± 0.002 | 0.196 | 0.008 | 0.522 |

* **T and |m| are in the code, nonlinearly.** Pooled T goes from linear
  R² ≈ 0 to 0.43–0.92 with the MLP. The within-T fluctuation of |m| is
  recovered at 0.17–0.48 by every model.
* **Vortex density is present only as a weak trace.** No autoencoder or β-VAE
  reaches the pre-registered threshold of R² ≥ 0.05 on the ρ_v residual, at
  any β_KL from 0.01 to 100, either L, or any latent_dim from 4 to 64. The best is 0.035, and most
  confidence intervals exclude zero. The single row that formally meets the
  threshold is PCA at L = 16, by 0.0003, and it does not hold at L = 32.
* **The trace is not specific to vortices.** For every AE and β-VAE row, the
  ρ_v and energy-residual scores agree to within 0.015. The energy residual
  alone predicts the ρ_v residual at R² = 0.46 (L = 16) and 0.44 (L = 32).
  The codes carry the within-temperature fluctuation of the *global* quantity
  |m|, and almost none of the *local* disorder that both vortex count and
  energy measure.
* The result fits none of the three pre-registered outcomes exactly. The |m|
  reference succeeded and the energy reference did not, a split the
  pre-registration had not anticipated. It is reported as such.

### 2.4 What mutual information sees (Stage 6, Part C)

The full-latent Kraskov–Stögbauer–Grassberger estimator was run inside each
temperature bin of the test split (n = 300 per bin, k = 3/5/10) and averaged
over bins. L = 32, latent_dim 4, k = 5, in nats:

| | PCA | AE | β-VAE 0.01 | β-VAE 1 | β-VAE 100 | within-bin shuffle null |
|---|---|---|---|---|---|---|
| I(z; ρ_v \| T) | 0.016 | 0.000 ± 0.003 | 0.004 ± 0.003 | 0.006 ± 0.001 | 0.011 ± 0.003 | ±0.006 |
| I(z; \|m\| \| T) | 0.222 | 0.108 ± 0.007 | 0.113 ± 0.005 | 0.136 ± 0.002 | 0.160 ± 0.012 | ±0.006 |

The two estimators agree: |m| is clearly encoded, and vortex density is at
most about 0.03 nats at either size. A calibration on Gaussians with known MI
shows this estimator is unreliable above about 8 latent dimensions at
n = 300 (it recovers 30% of a true 0.2 nats at d = 16 and 6% at d = 64), so
KSG is not used for the wider latents.

### 2.5 The bit budget, for the β-VAE only

Specifying which 36 of 1024 plaquettes carry a defect takes
log₂C(1024, 36) ≈ 221 bits, plus log₂C(36, 18) ≈ 33 bits for the signs given
net zero charge: about **254 bits**. The β_KL = 0.01 latent at L = 32 carries
KL = 28 nats = 40 bits. Even spending *all* of itself on vortices, it would be
short by a factor of **6.3**. Pair correlations lower the true requirement, so
6.3× is an upper bound on the shortfall.

> **Correction, after external review.** An earlier version quoted 360 bits
> and a 9× shortfall, from 36 × log₂(1024), which treats the vortices as
> labelled. The unordered count above is the right one. That version also
> applied the argument to all three models. **It does not apply to the AE or
> to PCA**: KL/ln 2 bounds the information a *stochastic* code carries, and a
> deterministic code with four continuous outputs has no such channel limit.

## 2b. How much width do vortices need? The PCA capacity curve

PCA with k components can be evaluated for every k from a single fit. At
k = 2N it reconstructs exactly, so the curve is anchored at slope 1.0
(`fig20`):

| k | 4 | 8 | 64 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|
| slope, L=16 | 0.020 | 0.057 | 0.269 | 0.716 | **1.000** | — | — |
| slope, L=32 | 0.015 | 0.024 | 0.119 | 0.312 | 0.471 | 0.726 | **1.000** |

Reaching slope 0.5 takes k ≈ 150 of 512 at L = 16 and k ≈ 550 of 2048 at
L = 32, **about 25–30% of the full dimensionality in both cases**. A
4-dimensional latent is 0.8% of that at L = 16 and 0.2% at L = 32. The vortex
content is spread across a large fraction of the spectrum, not concentrated
in a few leading directions.

## 2c. The objective is indifferent to vortices, by direct measurement

Quench the test configurations towards zero temperature to annihilate their
defects, and measure what the deletion costs in the training loss's own units:

| | ρ_v remaining | SSE per site |
|---|---|---|
| original | 0.0355 | 0 |
| 1 relaxation step | 0.0130 | 0.198 |
| 10 steps | 0.0048 | **0.252** |
| 30 steps | 0.0031 | 0.319 |

Removing 86% of the vortices costs **0.252** per site. The trained AE already
incurs **0.446**, and PCA **0.459**. **A vortex-free version of the true
configuration scores better than what the models actually produce.** The
objective has larger errors to fix first and no incentive to represent
vortices.

Resolved by temperature (L = 32), the cost follows BKT physics:

| | below T_BKT | near T_BKT | above T_BKT |
|---|---|---|---|
| ρ_v | 0.0015 | 0.0117 | 0.0694 |
| SSE per site to remove | 0.139 | 0.214 | 0.360 |

A *bound* pair below T_BKT is a local distortion and cheap to delete. A *free*
vortex above T_BKT twists the phase field logarithmically over the whole
system, and removing it costs 2.6× more. Even so, the most expensive band
still sits below the models' own reconstruction error.

## 3. What β_KL does to the code at latent_dim 4

The correlation between the vortex density of a reconstruction and that of
its original (L = 32):

| β_KL | 0.01 | 0.3 | 1 | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|---|---|
| corr | 0.521 | 0.536 | 0.528 | 0.505 | 0.453 | 0.292 | 0.037 | 0.049 |

There is a plateau near 0.52 up to β_KL ≈ 3, a knee at 10–30, and almost
total loss by 100. The reconstructions carry a coarse scalar that tracks how
disordered the original is, even though they draw almost no vortices.

### But that scalar is temperature, not vortices

ρ_v is a steep function of T, so any code that reflects temperature will
appear to track vortex density. Within a fixed temperature, every row of §2.4
is at most 0.016 nats.

> **Correction (Stage 6).** An earlier version reported within-T mutual
> information of 0.172 nats for PCA and 0.03–0.06 for the neural codes at
> L = 32. Those numbers came from subtracting per-temperature means and then
> pooling all temperatures. That removes the mean dependence on T but not the
> dependence of the *spread*. At high T both the latent and ρ_v fluctuate more,
> so pooled residuals remain dependent through temperature even where they are
> independent at fixed T, and a mutual-information estimator detects that.
> Re-estimating inside each temperature bin, with the same estimator on the
> same latents, cuts PCA from 0.187 to 0.016 nats and the AE from 0.025 to
> −0.002 (Stage 6, Part C). The per-dimension maximum that the review had
> suspected was a smaller effect.

The Pearson version of the same control is unaffected, because independent
residuals have zero covariance whatever their spread. It stands: the raw
correlation between latent and ρ_v reaches 0.41 at β_KL = 100, and within
fixed T it is 0.054. Without the control, heavy compression would have
appeared to *improve* the code's grasp of vortex physics.

## 4. PCA against the autoencoders

At latent_dim 4, PCA retains slightly more within-temperature vortex
information than any neural code:

| within-T, ρ_v | L = 16 | L = 32 |
|---|---|---|
| PCA, best-probe R² | 0.050 | 0.012 |
| AE, best-probe R² | 0.018 | 0.006 |
| PCA, KSG (nats) | 0.026 | 0.016 |
| AE, KSG (nats) | 0.006 | 0.000 |

The direction is consistent across both methods, but every value is small.
(An earlier version reported "a factor of 3–6 on about 0.17 nats". The
magnitude was an artefact; see §3.) The ordering reverses once the latent is
wider. At latent_dim 16–32 (L = 16), the AE's best probe reaches R² 0.032–0.035
on the ρ_v residual, against 0.012–0.026 for PCA, matching the reconstruction result in
§8b. The autoencoders reconstruct 3–11% better per site at latent_dim 4, but
at that width the nonlinearity buys no vortex information.

## 5. Where Pearson and mutual information disagree

PCA's strongest per-dimension Pearson correlation with |m| is **0.009**. To a
linear measure, PCA knows nothing about the magnetisation. Its mutual
information with |m|, pooled over temperature, is **0.79 nats**, the highest
of any model.

Both are correct. PCA's top two components are m_x and m_y. Each is symmetric
about zero, so each is individually uncorrelated with |m| = √(m_x² + m_y²),
while together they determine it exactly. This is the O(2) argument of §2.2
in its plainest form. Reporting correlation alone would have produced the
false statement that PCA discards the magnetisation.

## 6. Reconstruction error versus temperature

There *is* a feature, but **not at T_BKT**. For every model at L = 32, the
error rises most steeply at T ≈ 1.08 and peaks at the top of the temperature
range, whereas T_BKT ≈ 0.89–0.90.

T ≈ 1.08 is where the specific heat peaks (Stage 1, `fig6`) and where vortex
proliferation is fastest: the entropy-driven crossover *above* the transition,
not the transition itself. The reconstruction error tracks configurational
disorder and shows **no signature of the BKT transition**. The
within-temperature mutual information I(z; ρ_v | T) likewise shows no feature
near T_BKT (Stage 6, `fig23`).

## 7. A clean positive result: collapse is governed by the effective β

The number of active latent dimensions falls with β_KL, at a threshold that
depends strongly on L (§1, item 3): collapse begins at β_KL = 3 for L = 8 but
not until β_KL = 100 for L = 32, a factor of 33.

Plotted against the **effective β_KL/(2L²)** instead, all four lattice sizes
fall onto a single curve (`fig16c`). This confirms the prediction made in
Stage 3 from the loss normalisation alone. With the reconstruction error summed
over sites, the regulariser's strength per site is β_KL/(2L²), and that is the
real control parameter. **"The latent collapses at β_KL = X" is not a
meaningful statement unless L is named.**

## 8. Finite-size trends

Vortex preservation gets monotonically *worse* with L for every model (PCA
slope 0.052 → 0.010 from L = 8 to 32). The number of defects grows as L²
while the latent stays at 4 dimensions. Per-site reconstruction error rises
with L as well (0.236 → 0.446 for the AE). The within-T probe scores on ρ_v
fall the same way, from about 0.017 at L = 16 to about 0.005 at L = 32.

## 8b. The latent-dimension sweep: where β_KL starts to matter

A follow-up sweep at L = 16 (latent_dim 8, 16, 32, 64; PCA, AE and β-VAE at
β_KL = 1; 3 seeds) separates "the KL penalty discards vortices" from
"4 dimensions cannot hold them". Vortex density slope, mean ± s.d. over seeds,
on a 3000-configuration temperature-stratified test subsample:

| latent_dim | AE | β-VAE (β_KL=1) | PCA | PCA curve (predicted) |
|---|---|---|---|---|
| 4 | 0.023±0.004 | 0.019±0.001 | 0.029 | 0.020 |
| 8 | 0.051±0.002 | 0.050±0.000 | 0.056 | 0.057 |
| 16 | 0.113±0.001 | 0.105±0.001 | 0.094 | 0.097 |
| 32 | 0.189±0.004 | 0.157±0.001 | 0.165 | 0.168 |
| 64 | **0.341±0.006** | **0.206±0.005** | 0.271 | 0.269 |

1. **Capacity was the binding constraint.** The slope climbs 15× from
   latent_dim 4 to 64 for the AE, with no sign of saturation.
2. **Nonlinearity helps only once there is room.** The autoencoders trail PCA
   at latent_dim 4–8, overtake it at 16, and at 64 the AE leads by 26%.
3. **The β_KL effect appears only at width.** At latent_dim 4–16, the AE and
   β-VAE are indistinguishable. At 64, the β-VAE retains 0.206 against the
   AE's 0.341: **the KL term gives up 40% of the vortex density the same
   architecture reproduces without it.**

The PCA capacity curve predicted this before any of it was trained. It
forecast 0.269 at k = 64, and the trained PCA delivered 0.271.

### Are the recovered vortices in the right places? (Stage 6, Part D)

A density slope counts vortices without checking where they are. On the full
L = 16 test split, each reconstructed defect was matched to a same-sign
original defect within one plaquette, and each model was compared with a
chance level: the same reconstruction scored against a different original at
the same temperature.

| latent_dim | model | density slope | precision | recall (one-to-one bound) | F1 | chance precision |
|---|---|---|---|---|---|---|
| 32 | AE | 0.184 ± 0.006 | 0.857 | 0.181 (0.149) | 0.299 | 0.360 |
| 32 | β-VAE 1 | 0.152 ± 0.001 | 0.867 | 0.146 (0.119) | 0.250 | 0.379 |
| 64 | AE | 0.337 ± 0.007 | 0.915 | 0.369 (0.309) | 0.526 | 0.342 |
| 64 | β-VAE 1 | 0.200 ± 0.006 | 0.939 | 0.208 (0.168) | 0.341 | 0.377 |

(The slopes here use all 9,600 test configurations, not the subsample, so
they differ slightly from the table above.)

* **The vortices that come back are correctly placed.** About nine in ten
  drawn defects have a real same-sign defect within one plaquette, against a
  chance level of about 0.36.
* **What is lost is recall.** The decoders draw 12–31% of the original
  defects, counting each match once, and spurious defects are rare. They
  *omit* vortices; they do not invent them.
* **β_KL costs recall, not precision.** At latent_dim 64, the β-VAE places
  vortices as accurately as the AE, but recovers just over half as many.

### The answer to the question

> **As a β-VAE compresses more aggressively, it discards vortex physics, but
> the question only has content once the latent is wide enough to hold
> vortices.** At latent_dim 4, reconstructions lose them for every model
> including PCA and a plain autoencoder, and the code keeps only a weak trace
> at the level of energy fluctuations, so β_KL has no measurable effect. At
> latent_dim 64, the KL penalty costs 40% of the vortex density and about
> half of the correctly placed vortices that the unregularised autoencoder
> reproduces. The vortices it keeps are just as well placed.

## 9. Prior work

Two earlier studies applied unsupervised methods and neural networks to the 2D
XY model and reached conclusions this study echoes. They are summarised here
from their abstracts; their full texts were not re-analysed for this project.

* **Hu, Singh & Scalettar**, "Discovering phases, phase transitions, and
  crossovers through unsupervised machine learning: A critical examination,"
  *Phys. Rev. E* **95**, 062122 (2017). They applied principal component
  analysis, and an autoencoder as a nonlinear check, to several classical spin
  models including the 2D XY model. They report that PCA captures
  symmetry-breaking structure, but fails to capture the vorticity ("charge"
  correlations) of the XY model from raw spin configurations. Our PCA
  baseline shows the same thing, quantitatively: its leading components are
  exactly the magnetisation modes, and vortices need about 25–30% of the full
  spectrum (§2b).
* **Beach, Golubeva & Melko**, "Machine learning vortices at the
  Kosterlitz-Thouless transition," *Phys. Rev. B* **97**, 045207 (2018). In
  supervised phase classification of the XY model, they find that a
  convolutional network succeeds mainly by learning the global magnetisation
  rather than vortices. Recognising vortices needs substantial feature
  engineering or a deep network, and is hard for large lattices. Our
  unsupervised models make the same choice for the same reason: the finite-L
  magnetisation is the largest signal available (§0, §2).

Citation details were checked against the publisher's abstract pages:
PRE 95, 062122, published 19 June 2017; PRB 97, 045207, published 25 January
2018. The T_BKT reference is **M. Hasenbusch**, "The two-dimensional XY model
at the transition temperature: a high-precision Monte Carlo study," *J. Phys.
A* **38**, 5869 (2005), giving β_KT = 1.1199, i.e. T_BKT = 0.8929. Its volume
and first page were confirmed through its arXiv record
([cond-mat/0502556](https://arxiv.org/abs/cond-mat/0502556)) and a library
catalogue; the two sources disagree on the last page (5883 vs 5884), so only
the first page is cited.

## 10. What this does and does not establish

**Established:**
- At latent_dim 4, reconstructions contain essentially no vortices, at every
  β_KL and for PCA and the AE alike (slope ≤ 0.052).
- The codes are dominated by the O(2) orientation (m_x, m_y), a pure symmetry
  direction. Because of that symmetry, pooled linear probes are blind to |m|,
  T and ρ_v.
- Nonlinear probes and within-T KSG show |m| and T are in the code. ρ_v is
  present only as a weak trace (R² ≤ 0.035 for every AE and β-VAE; ≤ 0.03
  nats), no stronger than the energy fluctuations it correlates with.
- At latent_dim 64, β_KL = 1 costs 40% of the vortex density slope and about
  half of the correctly placed vortices, without lowering placement precision.
- Posterior collapse is controlled by β_KL/(2L²), with a clean data collapse
  across four lattice sizes.
- T_BKT = 0.9001 ± 0.0023 ± 0.0055 from the Monte Carlo data, consistent with
  0.8929 at 1.2σ, with the finite-size bias in the expected direction.

**Not established, and not claimed:**
- *That vortex information is absent from the latent.* A weak trace is
  measurably present (§2.3). The defensible statement is "not linearly
  decodable, and only weakly decodable nonlinearly."
- *Whether the vortex slope keeps climbing past latent_dim 64.* It had not
  saturated. The sweep was run at L = 16 only, and L = 32 is covered by the
  PCA curve rather than trained models.
- *Any claim about β_KL = 100 and 300.* Seed variance there is large
  (participation ratio ±0.47, R² ±0.18), and at L = 8 some seeds have no live
  units. Three seeds are too few.
- *A change in what the latent encodes near β_KL = 100.* The pooled R² for
  |m|, T and ρ_v rises from about 0 to about 0.3 there, and the within-T probe
  scores rise slightly too. The error bars are wide and the effect reverses at
  β_KL = 300. It is suggestive and no more.
- *Anything about T_BKT from the machine-learning side.* No model, and no
  latent measure, showed a feature at the transition.
- *Precise within-T mutual information for latent_dim ≥ 16.* The KSG
  estimator is too biased at that dimension with 300 samples per bin.

## 11. If this were continued

1. **Quotient out the O(2) symmetry.** Train on a rotation-invariant
   representation, or rotate each configuration so m points along x, so the
   code cannot spend itself on orientation.
2. **A vorticity-aware objective.** §2c shows the squared error is
   indifferent to vortices by direct measurement. Adding a term that
   penalises differences in plaquette winding is the obvious next design.
3. **Extend the latent_dim sweep past 64, and to L = 32,** to see where the
   slope saturates and whether the 40% KL cost persists.
4. **More seeds at β_KL ≥ 100,** where three are demonstrably not enough.
5. **Larger lattices for T_BKT.** With L ≤ 32 the three-parameter
   finite-size form is barely constrained. Adding L = 64 and 128 would
   tighten the systematic error more than any further statistics at the
   current sizes.
