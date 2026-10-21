# Stage 5 — Analysis

**What this stage produces:** the per-run analysis pipeline, nine figures, and
[`results_summary.md`](results_summary.md), which is the actual deliverable.
This document covers *how* the numbers were produced and which methodological
choices would be worth defending.

The findings themselves are in `results_summary.md`.

---

## 1. What is computed, and on what

Everything is measured on the **held-out test split** (38,400 configurations,
9,600 per lattice size) — never on training or validation data. For each of
the 124 trained runs:

* latent codes μ(x) and their temperature dependence;
* |Pearson r| and mutual information between every latent dimension and |m|,
  ρ_v, e (and T, as a control);
* the same two quantities **within fixed temperature** (see §3);
* vortex preservation: decode, count vortices, compare with the original;
* reconstruction error resolved by temperature;
* active dimensions, thresholded and threshold-free.

Results are cached per run to `results/analysis/`, so the figures rebuild in
seconds without re-running any model. Full analysis: **1.8 minutes** for all
124 runs.

**Models are analysed at their best-validation checkpoint**, which is what
Stage 3 selected — not the final epoch.

## 2. Three statistics for vortex preservation, not one

`vortex_preservation` returns slope, bulk ratio and correlation, because each
alone can be fooled:

* **slope** — least squares through the origin, forced through it because a
  vortex-free input must give a vortex-free output;
* **ratio** — mean(ρ_v^rec)/mean(ρ_v^orig), the bulk fraction;
* **correlation** — whether the *right* configurations get the vortices.

A model could reproduce the average vortex density while placing the vortices
at random: slope ≈ 1, correlation ≈ 0. That is a completely different claim
from "vortices preserved", and reporting slope alone would hide it. A test
constructs exactly that case (`test_slope_and_correlation_separate_two_different_failure_modes`)
by shuffling the reconstruction against the original.

Two calibration tests anchor the whole chain: an identity "reconstruction"
must give slope exactly 1, and a deliberately blurred field must give slope
below 0.6.

## 3. The temperature control, which changed a conclusion

This is the methodological point most worth defending.

ρ_v is a steep monotone function of T. **Any latent that encodes temperature
will therefore appear to encode vortex density**, with no vortex information
whatsoever. Without a control, "the latent tracks ρ_v" is close to vacuous.

So every association is computed twice: raw, and after subtracting the
temperature-conditional mean from both the latent and the observable
(`residualise_by_temperature`). The second asks the question that matters — at
a *fixed* temperature, where every configuration comes from the same
equilibrium ensemble, does the code know how many vortices this particular
sample happens to contain?

It matters. The raw mutual information with ρ_v *rises* with β_KL, 0.20 → 0.32
nats, which reads as compression improving the latent's grasp of vortex
physics. Within fixed T it is flat at 0.03–0.06. And the raw Pearson
correlation spikes to 0.41 at β_KL = 100, which within T is 0.054 — a pure
temperature artefact that would otherwise have been reported as a result.

Two tests pin the control down: a latent built to encode *only* T must show
no residual association, and a latent built to track per-configuration
fluctuations must survive.

## 4. Why both Pearson and mutual information

The project brief asked for both, and the data shows exactly why.

PCA's strongest per-dimension correlation with |m| is 0.009. Its mutual
information with |m| is 0.79 nats — the highest of any model. Both are
correct: PCA's top components are m_x and m_y, each symmetric about zero and
so individually uncorrelated with |m| = √(m_x²+m_y²), while the pair
determines it exactly.

A test makes the general point with a planted y = x² relationship, where
Pearson is < 0.15 and MI > 0.3.

Mutual information is estimated with sklearn's kNN estimator on a 5,000-sample
subsample drawn with a fixed seed — the estimator is O(n log n) per pair and
there are 124 × 4 × 3 of them.

## 5. Conventions that affect interpretation

* **|Pearson r|, not signed r.** Negating a latent axis is a symmetry of both
  the AE and the VAE, so the sign carries no information and averaging signed
  values over seeds would cancel real structure toward zero.
* **Collapsed dimensions give NaN, not 0.** A dimension with no variance is
  *undefined* with respect to an observable, which is a different statement
  from "uncorrelated". Stage 4 produced runs with zero active dimensions, so
  this case is real and is propagated rather than silently zeroed.
* **The VAE latent is the posterior mean, not a sample.** A stochastic draw
  would add the posterior's own noise to every correlation and understate the
  structure present.
* **Error bars are the spread over 3 seeds**, not a statistical error on a
  mean. The question is how reproducible a result is across initialisations.
* **Reconstruction errors are quoted per site** (SSE / 2L²) wherever lattice
  sizes are compared, since the training loss sums over sites.

## 6. Figures

| figure | content |
|---|---|
| `fig11` | latent means vs T, coloured by T |
| `fig12` | Pearson, MI, and **MI within fixed T** against β_KL |
| `fig13` | **central result** — vortex preservation (slope, ratio, correlation) |
| `fig14` | ρ_v(reconstruction) vs ρ_v(original), per model |
| `fig15` | reconstruction error vs T |
| `fig16` | active dimensions vs β_KL, and vs **effective** β_KL |
| `fig17` | finite-size trends |
| `fig18` | **a configuration and its reconstructions**, vortices marked |
| `fig19` | what the latent spends its capacity on |

`fig18` and `fig19` were not in the project plan. They were added because the
summary statistics said reconstructions contain no vortices, and that claim
needed to be shown directly (`fig18`) and explained (`fig19`) rather than
asserted from a table. `fig19` is what turned "the reconstructions are bad"
into "the code is spending itself on the O(2) orientation".

## 7. Two bugs found during this stage

**A real one, caught by the first run.** Angles are held in float64 on the
numpy side because the plaquette winding sum is a difference of four
nearly-cancelling terms, but **MPS does not support float64 at all** and the
analysis crashed on the first batch. Fixed by casting at the device boundary;
a regression test now passes float64 angles through `encode_and_reconstruct`.

**Dead code in a figure.** `figure_association` called `aggregate` on
`pearson_max`, which is a dict keyed by observable rather than a scalar.
Caught immediately by a TypeError when the figures were first built.

## 8. Tests

```
$ .venv/bin/python -m pytest tests/ -q
168 passed
```

21 new in `tests/test_analyze.py`: the three vortex statistics and their
failure modes, identity and blur calibrations, Pearson recovery and its
absolute-value convention, NaN for collapsed dimensions, MI detecting
nonlinear dependence Pearson misses, MI near zero for independent variables,
MI subsampling reproducibility, the temperature control in both directions,
aggregation over seeds, and the float64 device-boundary regression.
