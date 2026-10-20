# Stage 3 — Models: PCA, autoencoder, β-VAE

**What this stage produces:** the three models, the exact loss definition that
gives β_KL its meaning, and training curves for one lattice size (L = 16)
across the whole β_KL sweep — the evidence needed before committing to the
full Stage 4 sweep.

---

## 1. The three models

| | latent | what it is | why it is here |
|---|---|---|---|
| **PCA** | 4 components | linear, on the flattened (2L²) vector | the best possible *linear* compression in MSE. Anything the networks gain over it is attributable to nonlinearity. |
| **AE** | 4 | conv encoder/decoder, deterministic bottleneck | the β_KL → 0 reference. Whatever the VAE loses relative to this is caused by the KL term, not by the architecture or the training budget. |
| **β-VAE** | 4 | same trunk + diagonal Gaussian latent | the object of study. |

The AE and β-VAE share the *identical* convolutional trunk — a test asserts
their conv weight shapes match exactly, and that the parameter-count
difference is precisely the extra `flat_dim × latent_dim` of the logvar head.
Without that, a difference in results could be an architecture difference
masquerading as a β_KL effect.

PCA is given exactly 4 components to match `latent_dim`, or the baseline
comparison would not be like for like.

## 2. Periodic boundaries in the network

Every convolution uses `padding_mode="circular"`. The Hamiltonian is periodic,
so a zero-padded convolution would tell the network the lattice has edges
where it has none, and the network would spend capacity modelling a boundary
artefact — right where boundary-straddling vortices live.

**This is tested, not assumed.** The encoder downsamples by 4, so translating
the input by 4 sites must translate the feature map by *exactly* 1:

```
test_encoder_is_translation_equivariant_under_periodic_shift   # L = 8,16,24,32
test_zero_padding_breaks_periodicity                           # the control
```

The control matters: without it, the equivariance test could be passing for a
trivial reason. With zero padding the same check fails, as it must.

**The decoder upsamples with `Upsample` + circular conv, not
`ConvTranspose2d`.** PyTorch's transposed convolution has no circular padding
mode, so using one would silently break periodicity on the way back out. A
test asserts no `ConvTranspose2d` exists anywhere in the model.

### Architecture

Two stride-2 convolutions then one stride-1, so the spatial extent ends at
L/4. Three stride-2 stages were rejected: at L = 8 that reaches a 1×1 feature
map, and circular padding requires the pad width to be *smaller* than the
input extent, so a 3×3 circular convolution on a 1×1 map is not even
expressible. L/4 keeps the smallest lattice at 2×2 and divides 8, 16, 24, 32
exactly.

Parameter counts: 190k (L=8) to 292k (L=32).

### The decoder cannot emit an invalid state

The decoder's two output channels are normalised to unit vectors *in the
architecture*, not penalised toward unit length in the loss. So every
reconstruction is a legitimate XY configuration whose vortices can be counted
— which is exactly what the central Stage 5 measurement needs.

## 3. The exact loss normalisation

This is the most important definition in the project, because what β_KL means
depends entirely on it. For a batch of n samples:

```
reconstruction = (1/n) Σ_b [ Σ_{c,i,j} (x_bcij − x̂_bcij)² ]
KL             = (1/n) Σ_b [ Σ_d KL( q(z_d|x_b) ‖ N(0,1) ) ]
loss           = reconstruction + β_KL · KL
```

In words: squared error **summed over the 2 channels and all L² sites, then
averaged over the batch** — *not* averaged over sites. KL **summed over latent
dimensions, averaged over the batch**. Per dimension,
`KL_d = −½(1 + log σ_d² − μ_d² − σ_d²)`.

Three tests pin this down: one checks the reconstruction against a hand
computation *and* asserts it is not the per-site mean; one checks the KL
against the analytic Gaussian formula; one checks KL = 0 exactly for a
posterior equal to the prior.

### The consequence you must state when comparing across L

With the error summed over sites, the reconstruction term scales like 2L²
while the KL term scales like the 4 latent dimensions, which does not depend
on L. **The same numerical β_KL is a 16× weaker regulariser at L = 32 than at
L = 8.**

This is not a bug — it is what the brief specifies, and it keeps the
reconstruction in natural "total squared error per configuration" units. But
it means "the latent collapses at β_KL = 3" is a statement about one
particular L. Every run therefore also records

```
effective_beta_kl = beta_kl / (2 L²)
```

which is the per-site quantity that *is* comparable across sizes. At L = 16,
β_KL = 10 corresponds to an effective 1.95 × 10⁻².

**No KL annealing or warm-up.** Annealing schedules interact with β_KL in a
way that would confound the sweep: a dimension that survives under one
schedule may collapse under another at the same β_KL.

## 4. The epoch count was wrong, and the probe caught it

Stage 0 set `epochs: 200`. That was my guess, and it was wrong.

A 200-epoch probe at L = 16, β_KL = 1:

| epoch | train | val | gap |
|---|---|---|---|
| 5 | 189.25 | 187.06 | −2.19 |
| **21** | — | **184.85** ← best | ~0 |
| 50 | 182.30 | 186.33 | +4.03 |
| 100 | 179.98 | 187.85 | +7.87 |
| 199 | 177.75 | 190.13 | +12.38 |

Validation bottoms out at **epoch 21** and then degrades monotonically while
the training loss keeps falling. The epoch-199 model is **2.86% worse** than
the epoch-21 model. That is 178 epochs of pure overfitting at 4× the cost.

`epochs` is now **50**: a 2.4× margin over the observed plateau, still a fixed
budget shared by every run so β_KL remains the only variable.

**50, not 25.** The VAE runs peak at epochs 15–23, but the **AE peaks at 38** —
with no KL term it keeps improving longer before overfitting. Trimming to 25
on the VAE evidence alone would have truncated the baseline and produced an
unfair comparison.

### Best-validation checkpointing

Each run still trains the same fixed number of epochs; the only change is
*which* epoch is kept, by a rule applied identically to every run. This is not
early stopping and nothing about the optimisation changes. It is worth
0.2–1.0% per run, and both the best-epoch and final-epoch test metrics are
recorded so the cost of the rule is visible rather than hidden.

## 5. Results at L = 16 (`fig9`, `fig10`)

| model | test recon | test KL | PR | best epoch |
|---|---|---|---|---|
| PCA (4 comp) | 189.45 | — | — | — |
| AE | 178.48 | 0 | — | 38 |
| β-VAE 0.01 | **176.70** | 20.67 | 3.98 | 15 |
| β-VAE 0.1 | 177.05 | 14.18 | 3.97 | 17 |
| β-VAE 0.3 | 176.77 | 11.57 | 3.96 | 17 |
| β-VAE 1 | 177.09 | 8.27 | 3.86 | 19 |
| β-VAE 3 | 178.89 | 5.52 | 3.60 | 23 |
| β-VAE 10 | 189.20 | 3.00 | 2.65 | 48 |

Three things worth saying out loud:

1. **β_KL = 0.01 slightly beats the AE** (176.70 vs 178.48). A small KL term
   acts as a regulariser and helps generalisation; it is not a free lunch at
   larger β_KL.
2. **β_KL = 10 lands on top of PCA** (189.20 vs 189.45). Regularised hard
   enough, the nonlinear model is worth no more than the best linear one.
3. **Reconstruction is flat from β_KL = 0.01 to 1** and only degrades beyond
   that. The interesting physics is likely to be at β_KL ≥ 3.

### The specified collapse metric does not discriminate

The brief asks for a count of latent dimensions whose KL exceeds a stated
threshold. With the configured 0.01 nats, **every β_KL from 0.01 to 10 reports
4 active dimensions** — the metric is flat and shows nothing.

The information is in the *hierarchy*, not the count:

| β_KL | per-dimension KL (sorted, nats) | weakest/strongest |
|---|---|---|
| 0.01 | 5.51 5.38 5.17 4.61 | 0.836 |
| 0.1 | 3.91 3.81 3.38 3.07 | 0.784 |
| 0.3 | 3.22 2.99 2.80 2.56 | 0.797 |
| 1 | 2.51 2.49 1.66 1.61 | 0.641 |
| 3 | 1.90 1.82 0.91 0.89 | 0.468 |
| 10 | 1.35 1.24 0.21 0.20 | **0.147** |

A clean 2 + 2 structure emerges: two dimensions stay strong while two are
progressively squeezed. The thresholded count misses it entirely; it only
starts to move at a cutoff of 0.25 nats (4,4,4,4,4,2).

So Stage 5 reports a **threshold-free** measure alongside the specified one:

```
PR = (Σ_d κ_d)² / Σ_d κ_d²
```

the participation ratio of the KL spectrum, borrowed from the inverse
participation ratio used for localisation in condensed matter. If k dimensions
share the KL equally and the rest are zero, PR = k exactly. It falls smoothly
from 3.98 to 2.65 across the sweep (`fig9c`) and cannot be gamed by moving a
cutoff. The thresholded count is still reported, because it was specified and
because the two together are more honest than either alone.

## 6. Tests

```
$ .venv/bin/python -m pytest tests/ -q
147 passed
```

47 new in `tests/test_models.py`: periodicity and its control, no transposed
convolutions, shapes at all four L, decoder output validity, the exact loss
normalisation (including an assertion that it is *not* the per-site mean), the
analytic KL, KL ≥ 0, KL = 0 at the prior, loss = recon + β·KL, effective β
rescaling, reparameterisation stochastic in train and deterministic in eval,
encode returning the mean not a sample, logvar clamping, gradients reaching
every parameter, participation-ratio properties, and five PCA tests including
exact reconstruction at full rank and recovery of a planted linear subspace.

### Two bugs found by the tests

**A real one, in the PCA path.** A 4-component PCA fitted to near-zero-mean
data reconstructs *near-zero vectors*, and the original
`sqrt(x² + y² + 1e-8)` guard then dominates — the "unit-normalised" output was
not unit length at all. Split into an exact numpy normaliser (degenerate
vectors get an arbitrary valid direction) and the torch one (ε stays inside
the sqrt to keep the gradient finite at the origin, which is a real constraint
there). Documented in both docstrings.

**A test that overclaimed, not a code bug.** I asserted the torch normaliser
was exact for a 10⁻⁶-magnitude vector, which it cannot be while bounding the
gradient. Rewritten to assert the actual contract: exact for
ordinary-magnitude vectors, finite for degenerate ones, plus a separate test
that the gradient at the origin is finite.

## 7. Cost of Stage 4

Measured from completed runs, not extrapolated from a benchmark:

| L | min/run | 21 runs |
|---|---|---|
| 8 | 1.3 | 27 min |
| 16 | 2.8 | 59 min |
| 24 | 5.2 | 109 min |
| 32 | 8.8 | 185 min |
| | **total** | **≈ 6.4 h** |

(88 runs: 4 PCA + 12 AE + 72 β-VAE.) Down from the 23.4 h the 200-epoch
configuration implied. The sweep is resumable — each run caches its own
`history.json` and is skipped if present.

One engineering note: the training loop originally called `float(loss)` three
times per batch, each forcing a GPU→CPU synchronisation. Accumulating on
device and syncing once per epoch recovered about 8% (3.69 → 3.40 s/epoch at
L=16). Less than hoped; the benchmark had never included those calls, so it
had been understating the real loop rather than the fix being large.
