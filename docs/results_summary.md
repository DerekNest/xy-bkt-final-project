# Results: does β-VAE compression keep or discard the vortex physics of the BKT transition?

**Short answer.** At the specified latent size of 4, every model discards the
vortices from its reconstructions: the β-VAE at every β_KL, the plain
autoencoder, and PCA alike. The latent keeps the **global** mode and loses the
**local** structure. Within a temperature, nonlinear probes recover the
magnetisation fluctuation (R² 0.17–0.38) for every autoencoder and β-VAE, at
every latent width up to 64. They recover almost none of the two quantities
built from sums of local terms, the vortex count and the energy (both
R² < 0.04, and < 0.025 at latent_dim 4 with β_KL ≤ 10). Vortices are one
casualty of losing local structure. Given the energy, z still improves the
vortex prediction slightly. But once the large-scale spin structure is also
given (|m| and the three lowest Fourier shells), that gain disappears
entirely for the autoencoder and β-VAE at L = 16. At L = 32 a residual of
ΔR² ≤ 0.017 survives for them (+0.028 for PCA), and it cannot be attributed to vortices (§2.3).
β_KL is not the binding constraint there; the width of the latent is. Neural codes
only beat linear ones once there is room: the autoencoder trails PCA at
latent_dim 4–8 and overtakes it from 16. The cost of β_KL grows with width
and is largest at latent_dim 64.
Compared with the same architecture without the KL term (the AE), the β-VAE at
β_KL = 1 has a 40% lower vortex-density regression slope (0.206 vs 0.341) and
recovers 46% fewer of the original vortices at their correct locations
(one-to-one recall 0.168 vs 0.309). The vortices it does draw are placed at
least as accurately (precision 0.939 vs 0.915).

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

> **T_BKT = 0.9001 (+0.0023 / −0.0059)**
>
> stat 0.0023 (both directions); sys 0.0055, downward only

against the literature value 0.8929 (Hasenbusch 2005). The statistical error is
a block bootstrap of the per-chain data. The systematic error is half the
spread over eight fit variants: two fit forms (with or without a shift c in
ln L + c), with or without L = 8, and linear or quadratic interpolation of
each crossing on the temperature grid (Stage 6, Part E). The offset is +0.0072,
which is **1.2σ** with both errors combined, compared with 3.2σ on the
statistical error alone. The systematic is dominated by the three-parameter
form, which four sizes constrain poorly. Taking the systematic from the
two-parameter form only gives 0.0021 and 2.3σ.

The systematic is therefore doing the work: it is more than twice the
statistical error. The eight variants and their individual estimates
(statistical errors from the bootstrap):

| fit form | sizes | interpolation | T_BKT | stat | χ²/dof |
|---|---|---|---|---|---|
| a/(ln L)² | 8–32 | linear (Stage 1) | 0.9001 | 0.0023 | 0.13 / 2 |
| a/(ln L)² | 8–32 | quadratic | 0.9002 | 0.0024 | 1.28 / 2 |
| a/(ln L)² | 16–32 | linear | 0.8985 | 0.0055 | 0.02 / 1 |
| a/(ln L)² | 16–32 | quadratic | 0.8959 | 0.0062 | 0.70 / 1 |
| a/(ln L + c)² | 8–32 | linear | 0.8956 | 0.0762 | 0.04 / 1 |
| a/(ln L + c)² | 8–32 | quadratic | 0.8892 | 0.0867 | 0.90 / 1 |
| a/(ln L + c)² | 16–32 | linear | 0.9051 | 0.2307 | 0 dof, not used for sys |
| a/(ln L + c)² | 16–32 | quadratic | 0.9130 | 0.1763 | 0 dof, not used for sys |

The combination rule (Stage 1 variant as the centre; sys = half the range of
the variants with at least one degree of freedom) was written into the
analysis code and its test before the bootstrap was run. It was committed in
the same commit as the results, though, so git history alone does not prove
the order. **The systematic is probably one-sided.** Every variant that sets it
lies at or below the Stage 1 value (0.8892–0.9002), and crossings approach
T_BKT from above. So the true value is more likely below 0.9001 than above it.
The error is therefore quoted asymmetrically:
* upward, statistical only: +0.0023;
* downward, statistical and systematic in quadrature:
  −√(0.00225² + 0.00549²) = −0.0059 (from the unrounded stat and sys).

The literature value lies on the downward side, so the 1.2σ above uses the
0.0059 side and is unchanged. Taking the full distance to the lowest variant
(0.0109) instead of the pre-set half-range would make the downward error
larger still.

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
0.846, against (32/8)^(−1/8) = 0.841 for the critical η = 1/4. Below T_BKT,
η(T) is smaller than 1/4 and varies with temperature, so this check works only
because T = 0.90 sits next to T_BKT. Above T_BKT, |m|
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
rich local structure sits beside six reconstructions (PCA, AE and the β-VAE
at β_KL = 0.01, 1, 10 and 100), each a nearly uniform field with **zero**
defects. The circular standard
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
| \|m\| | 0.02 | 0.001 | 0.24±0.13 |
| T | 0.01 | 0.001 | 0.25±0.13 |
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
  recovered at 0.17–0.38 by every AE and β-VAE, and up to 0.48 by PCA.
* **Vortex density is present only as a weak trace, as the pre-registration
  defines it.** The rule committed before any probe ran (commit `1a55802`,
  12:31; results in `41f6d1d`, 12:45) has two parts. A probe *recovers* a
  target if R² ≥ 0.05 and the 95% CI excludes zero. A CI excluding zero with
  R² < 0.05 is a *weak trace*, which is reported but is not recovery. Across
  all 18 AE and β-VAE rows (β_KL 0.01–100, both L, latent_dim 4–64), 0 recover
  the ρ_v residual and all 18 show a weak trace. The best is R² = 0.035. The
  only row that formally recovers is PCA at L = 16, which clears the
  threshold by 0.0003 and does not hold at L = 32.
* **That conclusion rests on the 0.05 cutoff.** The Stage 6 brief asked for
  "clearly above zero, CI excluding zero". The 0.05 cutoff was my
  operationalisation of "clearly", fixed before the run. Under a CI-only
  reading, all 18 rows would meet pre-registered outcome 1, "encoded but not
  reconstructed". The energy reference would then count as recovered too.
  Both readings are reported here so the reader can judge; the choice changes
  the label, not the numbers.
* **Global kept, local lost.** Across all 18 AE and β-VAE rows (latent_dim
  4–64), the best probe recovers the |m| residual at R² 0.17–0.38. It
  recovers the vortex-count and energy residuals at R² < 0.04 each (< 0.025
  at latent_dim 4, β_KL ≤ 10). This still holds at latent_dim 64, where |m|
  reaches ≥ 0.30 while ρ_v ≤ 0.024 and energy ≤ 0.034. |m| is a global
  quantity. Energy and vortex count are sums of local terms over bonds and
  plaquettes. The codes keep the global mode and lose local structure, and
  vortices are one casualty. Both local scores are near zero, so their
  similarity says only that both are small, not that they match.
* **Is the vortex signal just the energy signal? (Part B2, pre-registered.)**
  Within a temperature, vortex count and energy are correlated (energy alone
  predicts the ρ_v residual at R² ≈ 0.44–0.46). So the probe was rerun to
  predict the ρ_v residual from [z, energy residual] against energy alone,
  with the rule committed before the run (`38a86d3`). The rule: z carries
  vortex-specific information if ΔR² has a CI above zero for the quadratic
  or MLP probe. **By that rule the answer is yes for all 24 model rows**
  (ΔR² = +0.009 to +0.059 with the MLP; +0.011 to +0.042 for the AE and
  β-VAE). Three things limit what "yes" means:
  1. **The gain is MLP-only.** The quadratic probe adds −0.003 to +0.016 at
     latent_dim ≤ 16, and a negative amount at ≥ 32. z helps through a
     nonlinear interaction with energy, not as a separate additive signal.
  2. **At L = 32 the gain (≈ 0.025) is about five times what z predicts on
     its own (≈ 0.005).** That is the signature of a suppressor. z can help
     split the energy into the part vortices explain and the part they do not,
     without itself knowing much about vortices.
  3. **The true |m| residual alone reproduces part of it** (exploratory,
     after the run). Adding |m| to energy gives ΔR² = +0.023 at L = 16 and
     +0.011 at L = 32. Compare z's gain for the AE and β-VAE at latent_dim 4:
     +0.013 to +0.022 at L = 16 and +0.023 to +0.026 at L = 32 (β_KL ≤ 10),
     rising to +0.042 and +0.033 at β_KL = 100. At L = 16, β_KL ≤ 10, the
     global |m| accounts for the gain. At L = 32, at β_KL = 100, and for PCA
     (+0.057), it does not.

* **Does z add anything beyond energy and the global modes? (Part B3,
  pre-registered in `06a775b`.)** The probe was given energy, |m| and the
  spin power spectrum at the three lowest wavevector shells, then asked
  whether z still improves the ρ_v prediction. Results, MLP ΔR²
  (B2 → B3), latent_dim 4:

  | model | L = 16 | L = 32 |
  |---|---|---|
  | AE | +0.020 → +0.000 | +0.026 → +0.012 |
  | β-VAE 1 | +0.016 → −0.003 | +0.024 → +0.010 |
  | β-VAE 100 | +0.042 → +0.008 | +0.033 → +0.016 |
  | PCA | +0.059 → +0.019 | +0.057 → +0.028 |

  * **At L = 16 (AE and β-VAE, β_KL ≤ 10), the gain is fully explained by
    large-scale structure.** No vortex-specific information is detected in the
    latent.
  * **At L = 32, and for PCA and β_KL = 100, a residual survives** (ΔR²
    +0.007 to +0.028; 14 of 24 rows pass the pre-registered rule). As fixed
    in advance, this is called information *beyond energy and the three
    lowest modes*, not vortex information.
  * Two untested candidates for the residual: modes beyond the third shell
    (three shells cover less of the long-wavelength range at L = 32), and the
    split of low-k fluctuations parallel and perpendicular to m, which the
    power spectrum does not capture but PCA's components encode directly.
  * At latent_dim 64, adding z makes the prediction worse (overfitting), so
    the wide codes show nothing beyond the global set either. The energy residual
  alone predicts the ρ_v residual at R² = 0.46 (L = 16) and 0.44 (L = 32).
  The codes carry the within-temperature fluctuation of the *global* quantity
  |m|, and almost none of the *local* disorder that both vortex count and
  energy measure.
* **Which pre-registered outcome occurred: none of the three exactly.** Under
  the 0.05 rule, ρ_v is not recovered and the |m| reference is (18 of 18
  rows), but the energy reference is not (0 of 18). Outcome 2 needs both
  references recovered, and outcome 3 needs both to fail. The
  pre-registration did not anticipate a split reference result, and it is
  reported as such rather than assigned a category.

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
4-dimensional latent is 0.8% of the full dimensionality at L = 16 and 0.2%
at L = 32 (4 of 512 and 4 of 2048).
 The vortex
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
2. **Nonlinearity helps only once there is room.** The AE trails PCA at
   latent_dim 4–8, overtakes it at 16, and at 64 leads by 26%. The β-VAE
   passes PCA only at 16 (0.105 vs 0.094) and is below it again at 32 and 64.
3. **The β_KL cost grows with width.** At latent_dim 4–8 the AE and β-VAE
   are indistinguishable. At 16 the β-VAE is 7% lower (0.105 vs 0.113, with
   seed s.d. 0.001), at 32 it is 17% lower. At 64, the β-VAE retains 0.206 against the
   AE's 0.341: **the KL term gives up 40% of the vortex density the same
   architecture reproduces without it.**

The PCA capacity curve predicted this before any of it was trained. It
forecast 0.269 at k = 64, and the trained PCA delivered 0.271. The two agree
within 3% for latent_dim ≥ 8. At latent_dim 4 they differ (0.020 vs 0.029):
the curve's PCA is fitted on an 8,000-configuration training subsample, the
trained PCA on the full training split.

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
> including PCA and a plain autoencoder. The code keeps the global
> magnetisation mode and only a weak trace of local structure (vortex count
> and energy both R² < 0.04), so β_KL has no measurable effect. At latent_dim 64, comparing the
> β-VAE at β_KL = 1 with the AE (no KL term): the vortex-density regression
> slope is 40% lower (0.206 vs 0.341), and one-to-one location-matched recall
> is 46% lower (0.168 vs 0.309). The vortices it does draw are placed at least
> as accurately (precision 0.939 vs 0.915).
>
> These are two different metrics and need not agree. The slope regresses the
> reconstruction's vortex *density* on the original's across configurations.
> Recall counts matched defects. The β-VAE draws 47% fewer defects in total
> (14 960 vs 28 346), and with precision essentially unchanged, its matched
> defects fall by the same 46%, which is consistent.

## 9. Prior work

Two earlier studies applied machine learning to the 2D XY model. For this
revision, their XY sections were reviewed in the arXiv full texts.

**Hu, Singh & Scalettar (2017)** is the closest prior work. They applied
unsupervised methods, chiefly principal component analysis, to several
classical spin models. For the XY
model (their §IV.5) they used a single lattice, L = 30, encoded exactly as here
(cos θ, sin θ per site).

* **What they found.** PCA's two leading components are equally weighted.
  Projecting onto them gives concentric circles, which they read as the
  continuous rotational symmetry, with low-temperature configurations at large
  radius. They used the radius of that projection as an order-parameter-like
  quantity, which changes sharply near the known T_KT. That is the same
  structure as our §2.1–2.2: the leading PCA components are the magnetisation
  modes, and |m| sits in the radius.
* **On vortices.** They report that PCA on raw spins cannot recognise vortices.
  Feeding PCA the signed vorticity gives no dominant component, because
  vortices and antivortices cancel. Feeding it the *absolute* vorticity does
  show vortex proliferation, with an onset consistent with T_KT.
* **What they did not do for XY.** Their autoencoder was applied to the Ising
  model only, and they extracted no XY transition temperature or finite-size
  analysis.

How this work differs:

1. It trains autoencoders and β-VAEs on the XY spins, at four lattice sizes.
2. It sweeps the KL weight and the latent width.
3. It measures *how much* of the PCA spectrum vortices need (25–30%, §2b)
   rather than only that the leading components miss them.
4. It tests the latent directly with nonlinear probes and within-temperature
   mutual information.
5. It scores reconstructions with a location-matched vortex metric.

**Beach, Golubeva & Melko (2018)** studied *supervised* classification of XY
configurations as above or below T_KT, at L = 8–64. Their inputs were raw
angles or plaquette vorticity, and their networks were a fully connected
network, a CNN, and a deep network built to compute vorticity.

* **Magnetisation, not topology.** On raw angles, the CNN classifies well but
  shows no clear finite-size trend in its transition estimate. The authors
  conclude it is using the finite-size magnetisation.
* **Vorticity inputs and the custom network.** With vorticity as input, the
  transition estimates scale toward T_KT. Their custom deep network can hold a
  vortex-detecting solution as a stable local minimum, but random
  initialisation does not find it.
* **System size.** For their custom network, detecting vortices *hindered*
  classification on small lattices and helped only on large ones. The paper
  puts the threshold at "the large-lattice region, L>32" (§III.3) and at
  "lattices with of over 1000 spins" (§IV). These quotes were checked in the
  paper's own text.

Our unsupervised models make the same choice their CNN does: they encode the
finite-size magnetisation, the largest signal available (§0, §2). Our largest
lattice, L = 32 (1024 spins), sits exactly at the edge of their threshold
(strictly L > 32), and all our other lattices are below it. Their result
concerns a supervised classifier with a vortex-computing architecture, not a
reconstruction objective, so it does not carry over directly. It is consistent
with our finding, and this study did not test it.

### References

* M. Hasenbusch, "The two-dimensional XY model at the transition temperature:
  a high-precision Monte Carlo study," *J. Phys. A* **38**, 5869 (2005);
  arXiv:cond-mat/0502556. Gives β_KT = 1.1199, i.e. T_BKT = 0.8929.
* W. Hu, R. R. P. Singh and R. T. Scalettar, "Discovering phases, phase
  transitions, and crossovers through unsupervised machine learning: A
  critical examination," *Phys. Rev. E* **95**, 062122 (2017);
  arXiv:1704.00080.
* M. J. S. Beach, A. Golubeva and R. G. Melko, "Machine learning vortices at
  the Kosterlitz-Thouless transition," *Phys. Rev. B* **97**, 045207 (2018);
  arXiv:1710.09842.
* D. P. Kingma and M. Welling, "Auto-Encoding Variational Bayes," 2nd
  International Conference on Learning Representations (ICLR), 2014;
  arXiv:1312.6114.
* I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick,
  S. Mohamed and A. Lerchner, "β-VAE: Learning Basic Visual Concepts with a
  Constrained Variational Framework," International Conference on Learning
  Representations (ICLR), 2017.

How each was verified:
* **PRE and PRB entries:** checked on the APS abstract pages (published
  19 June 2017 and 25 January 2018).
* **Hasenbusch:** volume and first page checked via arXiv and a library
  catalogue. Those sources disagree on the last page, so only the first page
  is given.
* **Kingma & Welling:** venue confirmed from a university repository record
  of the ICLR 2014 proceedings.
* **Higgins et al.:** checked against the ICLR 2017 listing.

## 10. What this does and does not establish

**Established:**
- At latent_dim 4, reconstructions contain essentially no vortices, at every
  β_KL and for PCA and the AE alike (slope ≤ 0.052).
- The codes are dominated by the O(2) orientation (m_x, m_y), a pure symmetry
  direction. Because of that symmetry, pooled linear probes are blind to |m|,
  T and ρ_v.
- Nonlinear probes and within-T KSG show |m| and T are in the code. ρ_v is
  present only as a weak trace in the pre-registered sense (R² ≤ 0.035 for
  every AE and β-VAE; ≤ 0.03 nats), and so is the within-T energy. The codes
  keep the global mode and lose local structure.
- Given the energy, z improves the vortex prediction slightly (Part B2), but
  given energy, |m| and the three lowest Fourier shells, it adds nothing for
  the AE and β-VAE at L = 16, latent_dim 4 (Part B3). At L = 32 a residual
  ΔR² ≤ 0.017 survives for the AE and β-VAE (+0.028 for PCA), of undetermined origin. No vortex-specific
  information in the latent is established.
- At latent_dim 64, β_KL = 1 lowers the vortex-density slope by 40% and
  one-to-one location-matched recall by 46% relative to the AE, without
  lowering placement precision.
- Neural codes beat PCA on vortex retention only once the latent is wide
  (latent_dim ≥ 16).
- Posterior collapse is controlled by β_KL/(2L²), with a clean data collapse
  across four lattice sizes.
- T_BKT = 0.9001 (+0.0023 / −0.0059) from the Monte Carlo data, consistent with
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
  |m|, T and ρ_v rises from about 0 to 0.24–0.30 there (one of three seeds
  stays below 0.1), and the within-T probe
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
