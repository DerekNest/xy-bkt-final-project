# Results: does β-VAE compression keep or discard the vortex physics of the BKT transition?

**Short answer: it discards it — but not for the reason the question assumes.**
The vortex physics is already gone at the *weakest* regularisation tested, and
it is gone for the plain autoencoder and for PCA too. β_KL is not the binding
constraint; the 4-dimensional latent is. What β_KL *does* control is a
separate, weaker effect: how much of a coarse scalar correlate of vortex
density survives in the code.

Everything below is measured on the held-out test split (38,400
configurations), with error bars showing the spread over 3 training seeds.

---

## 1. The central result: reconstructions contain no vortices, at any β_KL

Slope of ρ_v(reconstruction) on ρ_v(original), where 1 is perfect preservation
and 0 is total destruction:

| model | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| PCA | 0.052 | 0.029 | 0.013 | 0.010 |
| AE | 0.039±0.001 | 0.022±0.004 | 0.011±0.001 | 0.009±0.000 |
| β-VAE 0.01 | 0.035±0.002 | 0.020±0.002 | 0.015±0.001 | 0.009±0.001 |
| β-VAE 1 | 0.017±0.001 | 0.018±0.001 | 0.013±0.001 | 0.010±0.000 |
| β-VAE 10 | 0.000 | 0.003±0.002 | 0.009±0.001 | 0.007±0.001 |
| β-VAE 100 | 0.001±0.001 | 0.000 | 0.000 | 0.000 |

**No model exceeds a slope of 0.052.** At L=32 the best is 0.010 — the
reconstructions carry one percent of the original vortex density. At L=32 the
originals average ρ_v = 0.0352 (about 36 defects per configuration) while AE
reconstructions average 0.00027, and only 1,237 of 9,600 reconstructions
contain even a single defect against 7,594 of the originals.

`fig18` shows what this means concretely: a T = 1.10 configuration with 18
defects and rich local structure, and beside it seven reconstructions — PCA,
AE and every β_KL — each a nearly uniform field with **zero** defects. The
circular standard deviation of the angle field falls from 0.595 in the
original to 0.194 (AE) and 0.013 (β_KL = 100).

This is a negative result, and it is the honest headline.

## 2. Why: the latent spends its capacity on a symmetry, not on physics

Fraction of each quantity linearly decodable from the 4-dimensional code
(`fig19`, L=32):

| decoding target | β_KL = 0.01 | β_KL = 1 | β_KL = 100 |
|---|---|---|---|
| global orientation (m_x, m_y) | 0.70 | 0.84 | 0.90 |
| \|m\| | 0.02 | 0.001 | 0.38±0.18 |
| T | 0.01 | 0.001 | 0.39±0.18 |
| ρ_v | 0.02 | 0.000 | 0.30±0.18 |

**Across the whole sweep the code is overwhelmingly encoding the global spin
direction** — R² of 0.70 to 0.91 — and almost nothing else. PCA does it
exactly: R² = 1.000 for both m_x and m_y, because its leading components *are*
the uniform cos and sin modes.

That is a rational allocation and a damning one. The 2D XY model has a
continuous O(2) symmetry, so every global orientation is equally likely at
every temperature; the orientation is the single largest source of variance in
the dataset (var(m_x) + var(m_y) = 0.337 against var(\|m\|) = 0.069) and it
carries **no physics whatsoever**. A reconstruction-driven objective has no way
to know that. It spends most of a 4-dimensional budget on a symmetry direction.

There is a second obstruction, but it applies to the β-VAE **only** — see the
correction below. Specifying which 36 of 1024 plaquettes carry a defect takes
log₂C(1024, 36) ≈ 221 bits, plus log₂C(36, 18) ≈ 33 bits for the signs given
net zero charge: about **254 bits**. The β_KL = 0.01 latent at L = 32 carries
KL = 28 nats = 40 bits, so even spending *all* of itself on vortices it is
short by a factor of **6.3**. (Pair correlations reduce the true requirement
further, so 6.3× is an upper bound on the shortfall.)

> **Correction, after external review.** An earlier version of this document
> quoted 360 bits and a 9× shortfall. That counted 36 × log₂(1024), which
> treats the vortices as distinguishable and labelled; they are not, and the
> unordered count above is the right one.
>
> More importantly, that version applied the argument to all three models.
> **It does not apply to the AE or to PCA.** KL/ln2 upper-bounds the
> information the *stochastic* VAE code carries about its input; a
> deterministic autoencoder with four continuous outputs has no such channel
> limit, and neither does PCA. So the bit budget explains why the β-VAE cannot
> carry the vortices, and explains nothing at all about why the AE and PCA
> fail. For those, the causes are §2's orientation argument and §2b below.

**So two things would have to change before this experiment could detect a
β_KL effect on vortex physics: a much larger latent, and a representation that
quotients out the O(2) symmetry.**

## 2b. How much larger? The PCA capacity curve answers it directly

PCA with k components can be evaluated for every k from a single fit, and at
k = 2N it reconstructs exactly, so the curve is anchored at slope 1.0 by
construction (`fig20`). That measures how many *linear* dimensions the
vortices actually need, instead of extrapolating from two trained points:

| k | 4 | 8 | 64 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|---|
| slope, L=16 | 0.020 | 0.057 | 0.269 | 0.716 | **1.000** | — | — |
| slope, L=32 | 0.015 | 0.024 | 0.119 | 0.312 | 0.471 | 0.726 | **1.000** |

Reaching slope 0.5 takes k ≈ 150 of 512 at L = 16 and k ≈ 550 of 2048 at
L = 32 — **about 25–30% of the full dimensionality in both cases**. A
4-dimensional latent is 0.8% of that at L = 16 and 0.2% at L = 32.

The vortex content is therefore genuinely high-dimensional: it is spread
across a large fraction of the spectrum rather than concentrated in a few
leading directions. No small bottleneck of any kind — linear or not — could
hold it. This is the quantitative form of the answer, and it also predicts
the neural sweep: if the autoencoders keep tracking PCA, latent_dim = 64
should give slope ≈ 0.27 at L = 16 and ≈ 0.12 at L = 32.

## 2c. The objective is indifferent to vortices, measured not inferred

Take the test configurations, quench them to zero temperature to annihilate
the defects, and ask what that deletion costs in the training loss's own
units:

| | ρ_v remaining | SSE per site |
|---|---|---|
| original | 0.0355 | 0 |
| 1 relaxation step | 0.0130 | 0.198 |
| 10 steps | 0.0048 | **0.252** |
| 30 steps | 0.0031 | 0.319 |

Removing 86% of the vortices costs **0.252** per site. The trained AE already
incurs **0.446** and PCA **0.459**. **A vortex-free version of the true
configuration scores better than what the models actually produce.** The
objective is not trading vortices away reluctantly — it has larger errors to
fix first and no incentive to represent them at all.

Resolved by temperature (L = 32), the cost is not uniform:

| | below T_BKT | near T_BKT | above T_BKT |
|---|---|---|---|
| ρ_v | 0.0015 | 0.0117 | 0.0694 |
| SSE per site to remove | 0.139 | 0.214 | 0.360 |

This matches what BKT theory predicts and corrects a loose statement in an
earlier draft of this document, which described a vortex as "a single flipped
plaquette". It is not. A *bound* pair below T_BKT is a local distortion and
genuinely cheap to delete; a *free* vortex above T_BKT distorts the phase
field logarithmically over the whole system and costs 2.6× more. Even so, the
most expensive band still sits below the models' own reconstruction error.

## 3. What β_KL does control

β_KL has no visible effect on reconstructions, but a clean one on the code.
The correlation between the vortex density of a reconstruction and that of its
original (L = 32):

| β_KL | 0.01 | 0.3 | 1 | 3 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|---|---|
| corr | 0.521 | 0.536 | 0.528 | 0.505 | 0.453 | 0.292 | 0.037 | 0.049 |

A plateau near 0.52 up to β_KL ≈ 3, a knee at 10–30, and essentially total loss
by 100. So the code retains a *coarse scalar summary* of how many vortices a
configuration contains, even though the decoder cannot place any, and that
summary is destroyed by strong regularisation.

### But most of that is temperature, not vortices

ρ_v is a steep monotone function of T, so **any** latent that encodes
temperature will appear to encode vortex density. Removing the
temperature-conditional mean from both sides (L = 32):

| model | MI(z, ρ_v) raw | MI within fixed T |
|---|---|---|
| PCA | 0.506 | **0.172** |
| AE | 0.186 | 0.029 |
| β-VAE 0.01 | 0.203 | 0.042 |
| β-VAE 1 | 0.220 | 0.061 |
| β-VAE 100 | 0.292 | 0.056 |

The association drops by a factor of 4–5. **At fixed temperature — where every
configuration is drawn from the same ensemble and the only thing that varies is
how many vortices this particular sample happens to contain — the neural codes
retain 0.03–0.06 nats, close to nothing.** The apparent rise of MI with β_KL in
the raw numbers is an artefact of this: it survives the control only weakly.

The same control kills a more dramatic-looking artefact. The raw Pearson
correlation between latent and ρ_v spikes to 0.41 at β_KL = 100; within fixed T
it is 0.054. Reported without the control it would have looked like heavy
compression *improving* the latent's grasp of vortex physics.

## 4. Where the baselines win

**PCA retains more within-temperature vortex information than any neural
model, at every lattice size:**

| within-T MI with ρ_v | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| PCA | 0.135 | 0.179 | 0.178 | 0.172 |
| AE | 0.048 | 0.047 | 0.043 | 0.029 |
| β-VAE 0.01 | 0.068 | 0.049 | 0.038 | 0.042 |
| β-VAE 1 | 0.056 | 0.053 | 0.064 | 0.061 |

A four-component linear projection beats every autoencoder on the one quantity
this project is about, by a factor of 3–6. The autoencoders are better at
*reconstruction* (3–11% lower error per site) and worse at *retaining the
physics*. Whatever the nonlinearity buys, it is not vortex information.

## 5. Where Pearson and mutual information disagree, and why both were needed

PCA's strongest per-dimension Pearson correlation with \|m\| is **0.009** — to
a linear measure, PCA knows nothing about the magnetisation. Its mutual
information with \|m\| is **0.79 nats**, the highest of any model.

Both are correct. PCA's top two components are m_x and m_y. Each is symmetric
about zero, so each is individually uncorrelated with \|m\| = √(m_x² + m_y²),
while the pair determines it exactly. Reporting correlation alone would have
produced the flatly false statement that PCA discards the magnetisation.

## 6. Reconstruction error versus temperature

There *is* a feature, but **not at T_BKT**. For every model at L = 32 the error
rises most steeply at T ≈ 1.08 and peaks at the top of the temperature range.
T_BKT is 0.893.

T ≈ 1.08 is where the specific heat peaks (Stage 1, `fig6`) and where vortex
proliferation is fastest — the entropy-driven crossover *above* the
transition, not the transition itself. The honest statement is that the
reconstruction error tracks configurational disorder, which is maximal well
above T_BKT, and shows **no signature of the BKT transition**. That is
consistent with everything above: a model that never represents vortices has
no way to notice when they unbind.

## 7. The one clean positive result: collapse is governed by effective β

The number of active latent dimensions falls with β_KL, at a threshold that
depends strongly on L — collapse begins at β_KL = 3 for L = 8 but not until
β_KL = 100 for L = 32, a factor of 33.

Plotted against **effective β_KL/(2L²)** instead, all four lattice sizes fall
onto a single curve (`fig16c`). This is a genuine data collapse, and it
confirms the prediction made in Stage 3 from the loss normalisation alone: with
the reconstruction error summed over sites, the regulariser's strength per site
is β_KL/(2L²), and that — not β_KL — is the control parameter.

Practical consequence: **"the latent collapses at β_KL = X" is not a
meaningful statement unless L is named.**

## 8. Finite-size trends

Vortex preservation gets monotonically *worse* with L for every model (PCA
slope 0.052 → 0.010 from L = 8 to 32). This is expected rather than
disappointing: the number of defects grows as L² while the latent stays at 4
dimensions, so the information deficit widens quadratically. Per-site
reconstruction error likewise rises with L (0.236 → 0.446 for the AE).

## 8b. Follow-up: the latent-dimension sweep resolves the main caveat

The study above could not separate "the KL penalty discards vortices" from
"4 dimensions cannot hold vortices", because latent_dim was fixed. A follow-up
sweep at L = 16 (latent_dim 8, 16, 32, 64; PCA + AE + β-VAE at β_KL = 1;
3 seeds; 48 min) settles it. Vortex slope, mean ± s.d. over seeds:

| latent_dim | AE | β-VAE (β_KL=1) | PCA | PCA curve (predicted) |
|---|---|---|---|---|
| 4 | 0.023±0.004 | 0.019±0.001 | 0.029 | 0.020 |
| 8 | 0.051±0.002 | 0.050±0.000 | 0.056 | 0.057 |
| 16 | 0.113±0.001 | 0.105±0.001 | 0.094 | 0.097 |
| 32 | 0.189±0.004 | 0.157±0.001 | 0.165 | 0.168 |
| 64 | **0.341±0.006** | **0.206±0.005** | 0.271 | 0.269 |

Three things follow, and together they answer the project's question properly.

**1. Capacity was the binding constraint.** The slope climbs monotonically
and steeply — 15× from latent_dim 4 to 64 for the AE — with no sign of
saturation. The §2c conclusion stands: the vortex information is
high-dimensional, and a 4-dimensional latent was never going to hold it.

**2. Nonlinearity does help, but only once there is room.** At latent_dim 4
and 8 the autoencoders are *behind* PCA. They overtake it at 16 and by 64 the
AE reaches 0.341 against PCA's 0.271, a 26% advantage. The Stage 5 finding
that "PCA is competitive with the autoencoders" was an artefact of the
bottleneck being too narrow for the nonlinearity to be worth anything.

**3. The β_KL effect finally appears — and this is the answer to the original
question.** At latent_dim 4–16 the AE and the β-VAE are indistinguishable
(0.023 vs 0.019, 0.113 vs 0.105): the KL penalty costs nothing because there
is nothing to lose. From latent_dim 32 they separate, and at 64 the β-VAE
retains only 0.206 against the AE's 0.341 — **the KL term gives up 40% of the
vortex preservation the same architecture achieves without it.**

So the honest answer to *"as a β-VAE compresses more aggressively, does the
latent keep or discard the vortex physics?"* is:

> **It discards it — but the question is only meaningful once the latent is
> wide enough to hold vortex physics in the first place.** At the latent_dim = 4
> originally specified, vortices are absent from every model including PCA and
> a plain autoencoder, so β_KL has no measurable effect. Give the model 64
> dimensions and the KL penalty costs 40% of the vortex fidelity the
> unregularised autoencoder achieves. The β_KL dependence is real, and it was
> invisible at the capacity the study was originally designed around.

The PCA capacity curve predicted this before any of it was trained: it
forecast slope 0.269 at k = 64 and the trained PCA delivered 0.271. That is
worth noting as a method — a one-minute linear calculation anticipated a
five-hour sweep to within 1%.

## 9. What this does and does not establish

**Established:**
- Reconstructions from a 4-dimensional latent contain essentially no vortices,
  at every β_KL and for PCA and the AE alike.
- The codes spend 70–91% of their linearly-decodable content on the O(2)
  orientation, a pure symmetry direction with no physical information.
- A coarse scalar correlate of ρ_v survives in the code up to β_KL ≈ 10 and is
  destroyed by β_KL ≈ 100, but most of it is temperature rather than vortices.
- Posterior collapse is controlled by β_KL/(2L²), with a clean data collapse
  across four lattice sizes.
- PCA outperforms every autoencoder on within-temperature vortex information.

**Not established, and not claimed:**
- ~~*That β-VAEs cannot represent vortex physics.*~~ **Resolved by §8b.** The
  latent-dimension sweep was run: capacity was the binding constraint, and
  once it is relieved the KL penalty does measurably discard vortices (40% of
  the AE's preservation at latent_dim 64). What remains unestablished is
  whether the slope keeps climbing past 64 — it had not saturated — and the
  sweep was done at L = 16 only, with L = 32 covered by the PCA curve rather
  than by trained models.
- *Any claim about β_KL = 100 and 300.* Seed variance there is large
  (participation ratio ±0.47, R² ±0.18) and at L = 8 some seeds collapse to
  zero active dimensions. Three seeds are too few to characterise that regime.
- *A transition in what the latent encodes near β_KL = 100.* The R² for \|m\|,
  T and ρ_v rises from ~0 to ~0.3 there, which would be an interesting
  "compression forces the model to discard the symmetry and keep the physics"
  story — but the error bars span 0.12 to 0.48 and it reverses at β_KL = 300.
  It is suggestive and no more.
- *Anything about T_BKT from the ML side.* No model showed a feature at the
  transition.

## 10. If this were continued

1. **Sweep latent_dim** (4, 8, 16, 32, 64) at fixed β_KL. This is the variable
   the results say is actually binding, and it is a cheaper sweep than the one
   that was run.
2. **Quotient out the O(2) symmetry** — train on a rotation-invariant
   representation, or augment with random global rotations — so the code cannot
   spend itself on the orientation.
3. **More seeds at β_KL ≥ 100**, where three are demonstrably not enough.
4. **A vorticity-aware objective.** §2c now shows the squared error is
   indifferent to vortices by direct measurement, so this moves from
   speculation to the obvious next design: add a term penalising the
   difference in plaquette winding, and see whether the defects return at
   fixed latent width.
5. **A location-matched vortex metric** (`observables.match_vortices`,
   implemented) rather than density alone. Slope and ratio compare vortex
   *counts*; a reconstruction could have the right number in the wrong places
   and still score 1.0. This does not matter at slopes of 0.01, but it becomes
   the real question as soon as capacity brings the density back.
