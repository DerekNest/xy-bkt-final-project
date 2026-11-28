# Talk outline: does a β-VAE keep the vortices of the BKT transition?

PHYSICS 4080 final project talk, December 3, 2026.

**Nov 28 update: the talk is now 15 minutes, 16 main slides.** The spoken
notes in the deck come from `talk/speaker_notes.md`, not from this file. The
"Speaker notes" blocks below are the older, longer versions, kept as
reference. The plain-language guide and rehearsal plan are in
`talk/rehearsal_guide.md`. Slide mapping from this outline to the deck:
slides 1–9 unchanged; outline 10 (energy control) is backup B1; 11–14 are
deck 10–13; outline 15 (pre-registration) is backup B2; 16–18 are deck
14–16; outline backups B1–B4 are deck B3, B4, B5 and B6 (B5 and B6 here are
Q&A notes only). The timing table below is the old 21-minute plan.

**Sources.** Every number below is taken from `docs/results_summary.md` (cited
as RS §n) or `docs/stage_6.md` (cited as S6 Part X). The section order follows
`paper/main.tex`. If a number is changed in those docs, change it here as well.

**Words to avoid on slides and out loud** (these are retracted claims):
- "PCA beats the neural networks by 3–6×" or "0.172 vs 0.029 nats". Those
  numbers were an artefact of pooling across temperature (RS §3, S6 Part C).
- "Vortex information is absent from the latent." Say "not linearly decodable,
  and only a weak trace nonlinearly" (RS §10).
- "Seven reconstructions" in fig18. It shows six.
- "The latent contains vortex information" based on Part B2 alone. The B3
  control is what settles it (RS §2.3).

**Timing at a glance**

| # | slide | time | running total |
|---|---|---|---|
| 1 | The question | 0:45 | 0:45 |
| 2 | BKT: a transition with no order parameter | 1:30 | 2:15 |
| 3 | What earlier ML work found, and the finite-size trap | 1:15 | 3:30 |
| 4 | The Monte Carlo data check out | 1:00 | 4:30 |
| 5 | Setup: three models and what I measure | 1:30 | 6:00 |
| 6 | Result 1: no vortices in any reconstruction at latent_dim 4 | 1:30 | 7:30 |
| 7 | Posterior collapse is set by the effective β | 1:00 | 8:30 |
| 8 | Why a straight-line probe can't read the code | 1:45 | 10:15 |
| 9 | Nonlinear probes: global kept, local lost | 1:30 | 11:45 |
| 10 | Is the leftover vortex signal just energy and large-scale structure? | 1:30 | 13:15 |
| 11 | How much width do vortices need? | 1:00 | 14:15 |
| 12 | The loss function doesn't care about vortices | 1:00 | 15:15 |
| 13 | Widen the latent: where β_KL starts to matter | 1:00 | 16:15 |
| 14 | Omitted, not misplaced | 1:15 | 17:30 |
| 15 | What was pre-registered, and what changed after review | 1:30 | 19:00 |
| 16 | Limits and next steps | 0:45 | 19:45 |
| 17 | Where this fits | 0:45 | 20:30 |
| 18 | Takeaway and AI-use disclosure | 0:45 | 21:15 |

If time runs short, cut slide 7 to one sentence ("collapse depends on
β_KL/(2L²); details in backup") and shorten slide 12. Those two save about a
minute.

---

## Slide 1: The question

**Message:** when a β-VAE compresses XY-model spin configurations harder, does
it keep or throw away the vortices that drive the BKT transition?

**On the slide:**
- Title: "Does β-VAE compression keep the vortices of the BKT transition?"
- Subtitle: "The 2D XY model, a β-VAE, and two baselines (PCA and a plain
  autoencoder)"
- Name, course, date.
- Optional: the T = 1.10 panel of `figures/fig8_samples_L32.png` as a
  background image.

**Time:** 0:45

**Speaker notes:**
> My project asks one question. If you train a β-VAE on snapshots of the 2D XY
> model and turn up the KL weight, so the model has to compress harder, does
> the compressed code keep the vortices that drive the phase transition, or
> does it throw them away? I compare the β-VAE against two baselines: PCA,
> which is the simplest linear compression, and a plain autoencoder with the
> same network but no KL term. The short answer is that at the latent size I
> started with, everything throws the vortices away. The more interesting part
> is why, and what it takes to get them back.

---

## Slide 2: BKT, a transition with no order parameter

**Message:** the XY model is a hard test because the transition isn't
symmetry breaking. It is about vortices binding and unbinding.

**On the slide:**
- H = −J Σ_⟨ij⟩ cos(θ_i − θ_j), planar unit spins on an L × L periodic lattice.
- Mermin–Wagner: no spontaneous breaking of a continuous symmetry in 2D at
  T > 0, so |m| → 0 in the thermodynamic limit at every T > 0.
- Still a transition at T_BKT: below it vortex–antivortex pairs are bound;
  above it they unbind and proliferate.
- Vortex = plaquette winding w_p = ±1. Vortex density ρ_v = (1/N) Σ_p |w_p|.
- Figure: `figures/fig8_samples_L32.png` (four temperatures, vortices circled).

**Time:** 1:30

**Speaker notes:**
> The XY model is just spins that can point anywhere in a plane, and neighbours
> want to line up. In 2D, the Mermin–Wagner theorem says a continuous symmetry
> like this can't break spontaneously at any nonzero temperature. So in an
> infinite system there's no magnetized phase. The usual order parameter is
> zero everywhere.
>
> But there's still a phase transition, the BKT transition, and it's driven by
> topology. A vortex is a spot where the spins wind all the way around once as
> you go around a plaquette. An antivortex winds the other way. In these
> snapshots the red circles are vortices and the blue squares are antivortices.
> At low temperature there are none. Near the transition you see a few, and
> they come in tight pairs. Above it they unbind and there are dozens of them
> all over the lattice.
>
> That's why this is a hard case for unsupervised learning. There's no single
> number like a magnetization that tells you which phase you're in. The
> physics is in where these little defects are, and whether they're paired up.

---

## Slide 3: What earlier ML work found, and the finite-size trap

**Message:** earlier studies found that PCA and CNNs latch onto the finite-size
magnetization, not the vortices. On lattices we can simulate, |m| is still big
even though it goes to zero as L → ∞.

**On the slide:**
- Hu, Singh & Scalettar (PRE 2017): PCA on XY spins (L = 30). The leading
  components trace concentric circles, and the radius acts like an order
  parameter. PCA on raw spins does not recognize vortices.
- Beach, Golubeva & Melko (PRB 2018): supervised CNNs on raw angles classify
  the phases by using the finite-size magnetization. A vortex-computing network
  helped only on large lattices (L > 32).
- Finite size: |m| ∼ L^(−η/2) with η ≤ 1/4. Check from my data at T = 0.90:
  |m| = 0.778 (L = 8) → 0.658 (L = 32), ratio 0.846 vs 0.841 predicted.
- Figure: right panel of `figures/fig6_heat_magnetisation.png` (|m| vs T).
- Question for this project: does a *generative* model with a tunable KL
  penalty do any better?

**Time:** 1:15

**Speaker notes:**
> Two papers set this up. Hu, Singh and Scalettar ran PCA on XY configurations
> and found the top two components just give you the magnetization direction.
> You get circles, and the radius works like an order parameter. But PCA on
> raw spins couldn't see vortices. Beach, Golubeva and Melko trained supervised
> CNNs to classify the phases, and the CNN on raw angles worked mainly by using
> the magnetization.
>
> So why is there any magnetization to use, if Mermin–Wagner says it's zero?
> Because our lattices are finite. Below the transition, correlations decay as
> a power law, so |m| scales like L to the minus η over 2, and η is at most a
> quarter. It does go to zero, but extremely slowly. You can see that in my
> data. At T = 0.90, going from L = 8 to L = 32, |m| only drops from 0.778 to
> 0.658. The ratio is 0.846, and the prediction with η = 1/4 is 0.841. So on
> any lattice you can actually simulate, |m| is the biggest, easiest signal in
> the data. I track it on purpose, because it's exactly what a model can learn
> instead of vortices.

---

## Slide 4: The Monte Carlo data check out

**Message:** the training data are right. The helicity-modulus crossing
extrapolates to T_BKT = 0.9001 (+0.0023/−0.0059), 1.2σ from the literature
value 0.8929.

**On the slide:**
- Wolff cluster sampler, L = 8, 16, 24, 32.
- Υ(T) crosses 2T/π at T*(L) = 0.9614, 0.9353, 0.9263, 0.9222.
- Fit T*(L) = T_BKT + a/(ln L)²: **T_BKT = 0.9001 (+0.0023 / −0.0059)**,
  against 0.8929 (Hasenbusch 2005): **1.2σ**.
- Systematic from eight fit variants. Bias is in the expected direction: T*(L)
  approaches from above.
- Υ is an ensemble quantity, used only for validation. Every per-configuration
  comparison uses ρ_v, |m| and energy.
- Figures: `figures/fig3_helicity_modulus.png` (left),
  `figures/stage6/fig25_tbkt_systematics.png` (right; see figures_needed.md:
  the legend shows a symmetric error and needs fixing).

**Time:** 1:00

**Speaker notes:**
> Before training anything I had to make sure the data were right. I generated
> configurations with the Wolff cluster algorithm at four lattice sizes. The
> standard way to find the BKT temperature is the helicity modulus, which is
> how stiff the system is against a twist. At the transition it should jump,
> and on a finite lattice you find where it crosses the line 2T over π. Those
> crossings drift down as L grows, and extrapolating in 1 over (ln L) squared
> gives 0.9001. The accepted value is 0.8929.
>
> The error bar matters here. The statistical error alone is 0.0023, and on
> that alone I'd be 3.2σ off. But the extrapolation depends on choices: which
> fit form, whether to include L = 8, how to interpolate the crossing. I ran
> all eight combinations, and the spread is more than twice the statistical
> error. With that systematic I'm 1.2σ away. It's also off in the direction
> finite-size scaling predicts. Dropping the smallest lattice moves the
> estimate down toward the literature value.
>
> One thing to be clear on: the helicity modulus is a property of the whole
> ensemble, not of one snapshot. So I only use it here. Everything that
> compares a configuration to its compressed version uses per-configuration
> quantities: vortex density, |m| and energy.

---

## Slide 5: Setup, three models and what I measure

**Message:** same network with and without the KL term, plus PCA. Vortex
survival is scored on the reconstructions, and the code itself is tested with
probes.

**On the slide:**
- Input: each configuration as two channels, (cos θ, sin θ) per site.
- Loss: 𝓛 = ⟨ Σ_{i,c} (x_ic − x̂_ic)² + β_KL · D_KL(q(z|x) ‖ N(0, I)) ⟩
- Three models:
  - β-VAE, swept over β_KL (0.01 to 300)
  - AE: the same network, no KL term, deterministic code
  - PCA with the same number of components
- Main latent size: 4. Follow-up sweep at L = 16: 8, 16, 32, 64.
- Reconstructions decoded from the posterior mean μ.
- Two measurements:
  1. **Vortex slope**: regress ρ_v(reconstruction) on ρ_v(original). 1 means
     kept, 0 means lost.
  2. **Probes on z**: can you predict ρ_v, |m|, energy and T from the code?
- All numbers are on held-out test data (9,600 configurations per L), with 3
  training seeds.
- Optional diagram: encoder → (μ, σ) → z → decoder (see figures_needed.md).

**Time:** 1:30

**Speaker notes:**
> Here's the setup. Each snapshot goes in as two images, the cosine and the
> sine of each spin angle. The β-VAE encodes it into a small latent code and
> decodes it back. The loss has two parts: how far the reconstruction is from
> the input, summed over every site, plus β_KL times a KL term that pushes the
> code toward a standard Gaussian. Turning up β_KL means harsher compression.
>
> The autoencoder is the identical network with the KL term removed, so any
> difference between them is the KL penalty and nothing else. PCA is the
> linear baseline.
>
> I measure two things. First, do vortices come back out? I count vortices in
> each original and its reconstruction, and regress one on the other. A slope
> of 1 means they're kept, and 0 means they're gone. Second, what's in the
> code itself? I train small regression models, called probes, to predict
> physical quantities from the latent vector. Everything is scored on a test
> set the models never saw, with three training seeds each.
>
> One detail: I always decode from the mean of the posterior, μ, not from a
> random sample of z. So any vortex that disappears is because of the code,
> not sampling noise.

---

## Slide 6: Result 1, no vortices in any reconstruction at latent_dim 4

**Message:** at latent_dim 4, every model, at every β_KL, including PCA and the
plain AE, reconstructs a nearly vortex-free field. The slope is never above
0.052.

**On the slide:**
- Figure: `figures/fig18_reconstructions_L32.png`. A T = 1.10 configuration
  with 18 defects next to six reconstructions (PCA, AE, β_KL = 0.01, 1, 10,
  100), each with zero defects.
- Small table (vortex slope, RS §1):

| model | L=8 | L=16 | L=24 | L=32 |
|---|---|---|---|---|
| PCA | 0.052 | 0.029 | 0.013 | 0.010 |
| AE | 0.039 | 0.022 | 0.011 | 0.009 |
| β-VAE, β_KL = 1 | 0.017 | 0.018 | 0.013 | 0.010 |
| β-VAE, β_KL = 100 | 0.001 | 0.000 | 0.000 | 0.000 |

- At L = 32, only 1,237 of 9,600 AE reconstructions contain even one defect,
  against 7,594 of the originals.

**Time:** 1:30

**Speaker notes:**
> Here's the first result. On the left is a real configuration at T = 1.10
> with 18 defects. Next to it are six reconstructions: PCA, the autoencoder,
> and the β-VAE at four KL weights. Every one of them is basically a uniform
> field pointing one way, with zero vortices.
>
> The table says it's not just this example. The best slope anywhere is 0.052,
> PCA at the smallest lattice, and it gets worse as the lattice grows. At
> L = 32 the reconstructions carry about one percent of the original vortex
> density. Out of 9,600 test snapshots, 7,594 originals have at least one
> defect, but only 1,237 autoencoder reconstructions do.
>
> The key point is that the autoencoder, with no KL term at all, and PCA lose
> them too. So at four latent dimensions, β_KL can't be the reason. Something
> else is binding. The rest of the talk is about what. There turn out to be
> three separate ways to lose vortices: the code is too narrow, the loss
> function doesn't reward drawing them, and the latent units can switch off
> entirely. I'll take the last one first because it's quick.

---

## Slide 7: Posterior collapse is set by the effective β

**Message:** the β_KL where latent units switch off depends on L, but plotted
against β_KL/(2L²) all four lattice sizes fall on one curve.

**On the slide:**
- Figure: `figures/fig16_active_dimensions.png`, panels (b) and (c) (or (a)
  and (c)).
- Collapse onset (first β_KL with fewer than 4 live units, KL > 0.01 nats):
  β_KL = 3 (L = 8), 30 (L = 16, 24), 100 (L = 32). That's a factor of 33.
- The reconstruction term is a sum over 2L² numbers, so the KL penalty per
  site is β_KL/(2L²), the **effective β**.
- "The latent collapses at β_KL = X" means nothing unless you say which L.

**Time:** 1:00

**Speaker notes:**
> The third way to lose vortices is posterior collapse: the KL penalty wins,
> and a latent dimension stops carrying any information. At L = 8 that starts
> at β_KL = 3. At L = 32 it doesn't start until 100. That looks like the
> lattice size changes the physics of the model, but it's really bookkeeping.
> The reconstruction error is summed over every site and both channels, which
> is 2L² numbers, while the KL term is a single number. So a given β_KL is
> weaker per site on a bigger lattice. If you divide by 2L², all four sizes
> land on one curve. That was predicted from the form of the loss back in
> Stage 3, before the full sweep was run, and it held up. The practical lesson: a β_KL value doesn't mean anything on
> its own unless you also say the system size.

---

## Slide 8: Why a straight-line probe can't read the code

**Message:** the code is mostly the magnetization *direction*, and by O(2)
symmetry a linear probe scores zero for |m|, T or ρ_v whether or not the code
holds them.

**On the slide:**
- Figure: `figures/fig19_latent_content_L32.png` (orientation is decodable at
  R² 0.70–0.90; |m|, T and ρ_v are near 0).
- The argument, in three lines:
  - z ≈ A |m| (cos φ, sin φ), where φ is the direction of the magnetization.
  - O(2) symmetry: φ is uniform and independent of |m|, T and ρ_v.
  - For any target f that doesn't care about direction:
    **Cov(z, f) ∝ E[|m| f] · E[(cos φ, sin φ)] = 0**.
- Plainest example: PCA's components *are* m_x and m_y, which fix |m|
  exactly. Pearson correlation with |m|: 0.009. Mutual information: 0.79 nats.
- "A straight line can't read a radius off a circle."

**Time:** 1:45

**Speaker notes:**
> So what *is* in the four-number code? My first pass used linear regression,
> and it said the code holds the direction of the magnetization and almost
> nothing else. The R² for |m|, temperature and vortex density were all near
> zero. My first write-up said those quantities were absent from the code.
> That was wrong, and here's why.
>
> The code is dominated by the direction the spins point overall. Call that
> angle φ. The model has to spend capacity on it because it's the biggest
> source of variance in the data, even though it carries no physics. Every
> direction is equally likely by symmetry. Now take anything that doesn't care
> about direction, like |m| or the vortex count. For every configuration
> pointing one way, there's an equally likely one pointing the opposite way
> with the same |m| and the same vortices. When you average, the covariance
> cancels to zero. So a linear probe gets zero whether the information is
> there or not.
>
> PCA is the cleanest example. Its top two components are exactly m_x and m_y,
> which tell you |m| perfectly. Yet the correlation of each with |m| is 0.009,
> while the mutual information is 0.79 nats. The information is in the radius
> of the code, and a straight line can't read a radius. So I needed nonlinear
> probes.

---

## Slide 9: Nonlinear probes, global kept and local lost

**Message:** nonlinear probes find |m| and T in the code easily, but vortex
count and energy, which are both sums of local terms, are barely there
(R² < 0.04).

**On the slide:**
- Probes: linear; quadratic (ridge on z, ‖z‖, z_i², z_i z_j); k-nearest
  neighbours; a small MLP. Fit on train, tuned on validation, scored on test.
- Targets residualized *within temperature*, so knowing T alone scores zero.
- Figure (left): `figures/stage6/fig22_probes_L32.png`, top two panels
  (ρ_v and |m| residuals, all four probes, every model at d = 4, L = 32;
  dashed line at the 0.05 cutoff). Cropped as `talk/slide_figures/s09_probes.png`.
- Card (right): best-probe R², and a line that targets are within-T residuals.
- Numbers behind the figure (best probe, test R², latent_dim 4, RS §2.3), for Q&A:

| L | model | ρ_v | \|m\| | energy | T (pooled) |
|---|---|---|---|---|---|
| 16 | PCA | 0.050 | 0.264 | 0.042 | 0.886 |
| 16 | AE | 0.018 | 0.219 | 0.020 | 0.504 |
| 16 | β-VAE 1 | 0.017 | 0.215 | 0.019 | 0.442 |
| 32 | PCA | 0.012 | 0.232 | 0.016 | 0.924 |
| 32 | AE | 0.006 | 0.178 | 0.008 | 0.544 |
| 32 | β-VAE 1 | 0.005 | 0.196 | 0.008 | 0.522 |

- Bottom line: |m| R² 0.17–0.38 for the AE and β-VAE (up to 0.48 for PCA); ρ_v and energy < 0.04 for every
  AE and β-VAE, up to latent_dim 64.
- Mutual information agrees (KSG, inside each temperature bin, L = 32):
  I(z; ρ_v | T) ≤ about 0.03 nats; I(z; |m| | T) = 0.108–0.222 nats.

**Time:** 1:30

**Speaker notes:**
> So I trained four kinds of probes, from linear up to a small neural network.
> To make sure a probe can't cheat by just knowing the temperature, I
> subtracted the average at each temperature first. So the probe has to
> predict how this snapshot differs from a typical one at the same T.
>
> First, the probes work. Temperature goes from R² of zero with a line to
> between 0.43 and 0.92 with the MLP. The within-temperature wobble in |m|
> comes out at R² between 0.17 and 0.38 for the autoencoder and β-VAE.
>
> But vortex count and energy both come out under 0.04 for every autoencoder
> and β-VAE. That's true even at 64 latent dimensions. Here's the pattern:
> |m| is a global quantity, one number for the whole lattice. Energy and
> vortex count are both sums of local pieces, over bonds and plaquettes. The
> code keeps the global mode and drops the local structure, and vortices are
> one casualty of that. A completely different method, mutual information
> estimated inside each temperature bin, gives the same picture.
>
> So it's not "absent". It's "not linearly decodable, and only a weak trace
> nonlinearly".

---

## Slide 10: Is the leftover vortex signal just energy and large-scale structure?

**Message:** given the energy, |m| and the three lowest Fourier shells, z adds
nothing about vortex count at L = 16. At L = 32 a small residual survives
(ΔR² ≤ 0.017 for AE and β-VAE), and I don't call it vortex information.

**On the slide:**
- Within a temperature, vortices cost energy: energy alone predicts the ρ_v
  residual at R² ≈ 0.44–0.46.
- Test: ΔR² = R²(ρ_v | z + C) − R²(ρ_v | C). Rule committed before each run.
- Table (MLP ΔR², latent_dim 4, RS §2.3):

| model | C = energy → C = energy + \|m\| + 3 lowest k-shells, L = 16 | same, L = 32 |
|---|---|---|
| AE | +0.020 → +0.000 | +0.026 → +0.012 |
| β-VAE 1 | +0.016 → −0.003 | +0.024 → +0.010 |
| β-VAE 100 | +0.042 → +0.008 | +0.033 → +0.016 |
| PCA | +0.059 → +0.019 | +0.057 → +0.028 |

- L = 16 (AE, β-VAE with β_KL ≤ 10): no vortex-specific information detected.
- L = 32: a residual survives. Pre-registered label: "information beyond
  energy and the three lowest modes", *not* vortex information.

**Time:** 1:30

**Speaker notes:**
> A reviewer pushed on this, and it was the right push. Within one
> temperature, a snapshot with more vortices also has more energy, because
> vortices cost energy. So the small vortex signal could just be the energy
> signal. I tested that by giving the probe the energy and asking whether
> adding z helps predict the vortex count. It does help a little, but only
> with the neural-net probe, and the gain looked like z was helping split up
> the energy rather than knowing about vortices.
>
> So I ran a stricter version. I gave the probe the energy, |m| and the spin
> power spectrum at the three longest wavelengths, which is basically all the
> large-scale structure. Then I asked again whether z adds anything. At
> L = 16, for the autoencoder and β-VAE, the gain goes to zero: plus 0.000 and
> minus 0.003. At L = 32, a small amount survives, at most 0.017 for the
> neural codes. I wrote down before the run what I'd call that, and it's
> "information beyond energy and the three lowest modes". I am not calling it
> vortex information. The two obvious candidates are shorter-wavelength modes
> beyond the third shell, and how the long-wavelength fluctuations split
> parallel versus perpendicular to the magnetization. I haven't tested
> either.

---

## Slide 11: How much width do vortices need?

**Message:** PCA can be evaluated at every width. To keep half the vortex
density you need about 25–30% of the full dimensionality, and 4 dimensions is
under 1% of that.

**On the slide:**
- Figure: `figures/fig20_capacity_curve.png`, panel (b) (slope vs k/2N).
- Slope 0.5 needs k ≈ 150 of 512 (L = 16) and k ≈ 550 of 2048 (L = 32).
- A 4-dimensional latent is 0.8% of the full dimensionality at L = 16 and
  0.2% at L = 32.
- The vortex content is spread across the spectrum, not sitting in a few top
  components.

**Time:** 1:00

**Speaker notes:**
> The first reason is width. PCA has a nice property: one fit gives you the
> answer at every number of components, and with all of them it reconstructs
> perfectly, so the curve has to end at a slope of 1. To get halfway, a slope
> of 0.5, you need about 150 out of 512 components at L = 16, and about 550
> out of 2048 at L = 32. Both are about 25 to 30 percent of the full
> dimensionality. A 4-dimensional code is under 1% of the full
> dimensionality. Vortices are small, sharp, local features, so they're spread across
> a huge part of the spectrum instead of sitting in a few leading directions.

---

## Slide 12: The loss function doesn't care about vortices

**Message:** deleting most of the vortices costs less squared error than the
models already make, so the objective gives the model no reason to keep them.

**On the slide:**
- Experiment: quench test configurations toward T = 0 to remove their defects,
  and measure the cost in the training loss's own units.
- Table (RS §2c):

| | ρ_v left | SSE per site |
|---|---|---|
| original | 0.0355 | 0 |
| 10 relaxation steps | 0.0048 | **0.252** |
| trained AE (actual error) | | **0.446** |
| PCA (actual error) | | **0.459** |

- Removing 86% of the vortices costs 0.252 per site. A vortex-free copy of the
  truth would score *better* than the models do.
- By temperature (L = 32): 0.139 below T_BKT, 0.214 near, 0.360 above. Free
  vortices cost 2.6× more than bound pairs to remove.

**Time:** 1:00

**Speaker notes:**
> The second reason is the loss function. I took the real test configurations
> and relaxed them toward zero temperature, which annihilates the vortices.
> Then I measured how much squared error that deletion costs, in the same
> units the models train on. Ten relaxation steps remove 86% of the vortices
> and cost 0.252 per site. The trained autoencoder already makes an error of
> 0.446 per site. So a vortex-free version of the true configuration would get
> a *better* score than what the model actually produces. The model has bigger
> errors to fix first and no reason to spend effort on vortices.
>
> There's some nice physics in it too. Below T_BKT, deleting vortices is cheap,
> because bound pairs are just a local distortion. Above it, a free vortex
> twists the whole field, and removing it costs 2.6 times more. But even the
> most expensive band is still below the models' own error.

---

## Slide 13: Widen the latent, where β_KL starts to matter

**Message:** with more width the vortices come back. The KL term has no
resolvable effect up to 8 dimensions, and its cost grows with width: 7% at 16,
17% at 32, and at 64 the β-VAE keeps 40% less vortex density than the AE.

**On the slide:**
- Figure: `figures/fig21_latent_dim_sweep_L16.png`, panel (b).
- Table (vortex slope, L = 16, RS §8b):

| latent_dim | AE | β-VAE (β_KL = 1) | PCA |
|---|---|---|---|
| 4 | 0.023 | 0.019 | 0.029 |
| 16 | 0.113 | 0.105 | 0.094 |
| 64 | **0.341** | **0.206** | 0.271 |

- The AE climbs 15× from 4 to 64 with no sign of saturating.
- β-VAE below the AE by 7% at 16, 17% at 32 (0.157 vs 0.189), 40% at 64.
- The AE trails PCA at 4–8 and passes it from 16 on. The β-VAE is below PCA
  again at 32 and 64.
- The PCA curve predicted 0.269 at 64 before training. The trained PCA gave
  0.271.

**Time:** 1:00

**Speaker notes:**
> So if width is the problem, give it width. I reran at L = 16 with 8, 16, 32
> and 64 latent dimensions. The vortices come back. The autoencoder's slope
> goes up 15 times from 4 to 64 and is still climbing. The autoencoder trails
> PCA when the code is tiny, and passes it once there's room, from 16 on.
> That's where the nonlinearity starts paying off.
>
> And this is where the original question finally has an answer. At 4 and 8
> dimensions I can't tell the β-VAE and the autoencoder apart. At 16 the
> β-VAE is 7% lower, at 32 it's 17% lower, and at 64 its slope is 0.206
> against 0.341 for the autoencoder. So the KL penalty costs 40% of the
> vortex density the same network keeps without it, and by 32 dimensions the
> β-VAE has dropped below plain PCA. The
> question only has content once the latent is wide enough to hold vortices
> in the first place.

---

## Slide 14: Omitted, not misplaced

**Message:** the vortices the decoders do draw are in the right places (about
nine in ten match). The KL term costs recall, not precision.

**On the slide:**
- Matching rule: a reconstructed vortex counts if the original has a same-sign
  vortex within one plaquette. Chance level: score each reconstruction against
  a *different* original at the same T.
- Figure: `figures/stage6/fig24_matched_vortices_L16_ld64.png`. The original
  has 10 defects. The AE draws 6, all matched. The β-VAE draws 2, both
  matched. Neither draws a spurious one.
- Table (L = 16, latent_dim 64, full test split, S6 Part D):

| | AE | β-VAE (β_KL = 1) |
|---|---|---|
| precision | 0.915 | 0.939 |
| chance precision | 0.342 | 0.377 |
| one-to-one recall | 0.309 | 0.168 |
| defects drawn | 28,346 | 14,960 |

- One-to-one recall 46% lower. The density slope is 40% lower. These are
  **different metrics**: the slope regresses densities across configurations,
  while recall counts matched defects.

**Time:** 1:15

**Speaker notes:**
> A slope only counts vortices. It can't tell a decoder that puts vortices in
> the right places from one that sprinkles the right number at random. So I
> matched them up. A reconstructed vortex counts if the original has a vortex
> of the same sign within one plaquette. For a chance baseline, I scored each
> reconstruction against a different snapshot at the same temperature.
>
> Precision is about 0.9, against a chance level of about 0.36. When these
> decoders draw a vortex, it's almost always a real one. What they lose is
> recall: they just leave vortices out. The β-VAE draws 47% fewer defects than
> the autoencoder, at the same or better precision, so its one-to-one recall
> is 46% lower. That 46% and the 40% from the last slide are different
> measurements, so they don't have to match. They tell the same story,
> though: the KL penalty makes the decoder omit vortices, not misplace them.

---

## Slide 15: What was pre-registered, and what changed after review

**Message:** the decision rules for the latent tests were committed before the
runs, and review caught real mistakes. The corrections made the result
narrower and more solid.

**On the slide:** two columns.

*Fixed before the runs (commit hashes in the repo):*
- Probe rule (`1a55802`, before results in `41f6d1d`): "recovered" means
  R² ≥ 0.05 with the 95% CI above 0. CI above 0 but R² < 0.05 is a "weak
  trace".
- Energy control rule (`38a86d3`) and global-mode control rule (`06a775b`),
  including the wording for a "yes".
- Outcome: none of the three pre-registered outcomes matched exactly (|m|
  recovered, energy not). Reported as a split result, not forced into a
  category.

*Changed after review:*
- "Vortex info is absent from the latent" → "not linearly decodable, weak
  trace nonlinearly" (the O(2) argument).
- PCA "3–6× more vortex info" (0.172 nats) → artefact of pooling residuals
  across T. Done inside each T bin, PCA drops from 0.187 to 0.016 nats.
- Bit budget: 360 bits / 9× → 254 bits / 6.3×, and it applies to the β-VAE
  only.
- T_BKT error: statistical only (3.2σ) → with fit systematics (1.2σ).
- A prior-work error (an XY autoencoder attributed to Hu et al.) and a figure
  caption (six reconstructions, not seven).

**Time:** 1:30

**Speaker notes:**
> I want to be upfront about how this changed. After my first write-up, two
> reviews said my central claim was stronger than the evidence, and they were
> right. I'd said vortex information was absent from the code, based on linear
> probes that, as you saw, can't see it by symmetry. I'd also reported that PCA
> held three to six times more vortex information than the neural nets. That
> turned out to be an artefact. I'd pooled data across temperatures, and the
> spread of the data changes with temperature, which fakes a dependence. Once
> I measured inside each temperature, the gap mostly disappeared.
>
> For the follow-up tests, the decision rules were written down and committed
> to git before each run, so I couldn't move the goalposts after seeing the
> numbers. The 0.05 cutoff for "recovered" was fixed then. I asked for
> "clearly above zero", and the AI assistant picked 0.05 when it wrote the
> rule down, before any result existed. With a looser rule the label on the
> vortex result would change, but the numbers wouldn't. When the results
> didn't fit any of the categories I'd set up, I reported that instead of
> squeezing them into one.
>
> The headline survived all of this. What changed is that it's now narrower
> and better supported.

---

## Slide 16: Limits and next steps

**Message:** what this does not show, and the two experiments that follow
directly.

**On the slide:**
- Not shown:
  - Where the vortex slope saturates. It was still climbing at 64, and the
    sweep was run at L = 16 only.
  - Anything solid at β_KL ≥ 100 (3 seeds; large seed-to-seed variance).
  - What the L = 32 residual is.
  - Any feature at T_BKT from the ML side: reconstruction error rises fastest
    near T ≈ 1.08 (the specific-heat peak), not at T_BKT.
- Next:
  1. Remove the O(2) direction (rotate each configuration so m points along
     x), so the code can't spend itself on orientation.
  2. Add a loss term that penalizes differences in plaquette winding.
  3. Push the width sweep past 64 and to L = 32. Use larger L for T_BKT.

**Time:** 0:45

**Speaker notes:**
> A few things I can't claim. The width sweep hadn't saturated at 64, and I
> only ran it at L = 16. Three seeds aren't enough at very high β_KL. I don't
> know what the L = 32 residual is. And none of the models found the
> transition itself. The reconstruction error rises fastest near T = 1.08,
> which is where the specific heat peaks and vortices proliferate, not at
> T_BKT.
>
> The two obvious next steps both come straight from the results. First, take
> the global direction out of the input, so the code stops wasting capacity on
> a pure symmetry. Second, since the squared error doesn't care about
> vortices, add a term that does: penalize getting the winding numbers wrong.

---

## Slide 17: Where this fits

**Message:** what's from class, what I had to learn, and where else the same
problem shows up.

**On the slide:** three cards.
- *From class:* PCA; autoencoders and VAEs; KL divergence, mutual
  information; regression and kNN probes.
- *Stuff I had to learn:* BKT and the helicity modulus; Wolff Monte Carlo,
  finite-size scaling; the symmetry trick that blinds linear probes; KSG
  mutual information.
- *Other places it'd show up:* vortices in superfluid and superconducting
  films; dislocations in 2D melting; skyrmions in magnets; vortices in
  turbulence data.
- Footer: same problem in all of them, MSE plus a small latent smooths out
  small defects.

**Time:** 0:45

**Speaker notes:**
> Quick slide on where this fits. The ML side is all stuff from class: PCA,
> autoencoders and VAEs, KL divergence, mutual information, and the regression
> models I used as probes. What I had to learn on my own was mostly the
> physics, BKT, the helicity modulus, finite-size scaling, plus the symmetry
> argument for why linear probes come out blind, and the KSG estimator.
>
> And this isn't just an XY model thing. If you compress any field with small
> topological defects, MSE and a small latent are going to smooth them out.
> Same issue for vortices in superfluid and superconducting films, which have
> the same BKT transition, dislocations in 2D melting, skyrmions in magnets,
> vortices in turbulence sims. If you're doing ML on any of those, you'd want
> to check the latent is big enough and the loss actually cares about the
> defects.

---

## Slide 18: Takeaway and AI-use disclosure

**Message:** one sentence.

**On the slide:**
> **At a 4-dimensional latent, every model, with or without the KL penalty,
> keeps the global magnetization and drops the vortices; the cost of β_KL
> grows with the width of the latent, and it makes the decoder leave vortices
> out rather than put them in the wrong place.**

AI-use disclosure (small text box):
- I used Claude Code (Anthropic) for this project: writing and testing code,
  running analyses, drafting write-ups and the paper, and drafting this talk.
- I set the research question, the physics, the models and the stage-by-stage
  protocol, and I reviewed each stage before the next one started.
- Everything is itemized in `AI_USE.md` in the project repo.

**Time:** 0:45

**Speaker notes:**
> So the one-sentence version: at a small latent, all of these models, with or
> without the KL penalty, keep the global magnetization and drop the vortices.
> The KL penalty only starts to cost vortices once the latent is wide, and
> then it makes the decoder leave vortices out, not put them in the wrong
> places.
>
> Per the course policy: I used Claude Code throughout, for writing code,
> running analyses, drafting the write-ups and the paper, and drafting this
> talk. I set the question and the physics, and the project ran stage by
> stage, with me reviewing each stage's validation before the next one. It's
> all itemized in AI_USE.md in the repo. Happy to take questions.

---

## Backup slides (for Q&A)

**B1. No signature of the transition.** `figures/fig15_error_vs_temperature.png`
(error rises most steeply at T ≈ 1.08, not at T_BKT ≈ 0.89–0.90) and
`figures/stage6/fig23_ksg_per_temperature_L32.png` (I(z; ρ_v | T) is flat
through T_BKT, and I(z; |m| | T) rises sharply above T ≈ 1.05). RS §6.

**B2. T_BKT fit variants.** The eight-row table in RS §0, plus the one-sided
systematic argument and the 2.3σ alternative (form A only).

**B3. KSG and the pooling artefact.** Figure: `figures/stage6/fig23_ksg_per_temperature_L32.png`
(I(z; y | T) per temperature bin for ρ_v, |m| and energy). The 2×2 table from S6 Part C (PCA: 0.187
pooled vs 0.016 within-T, full z; AE: 0.025 vs −0.002), plus the calibration
row (recovers 100% at d = 1, 78% at d = 4, 51% at d = 8, 30% at d = 16, 15% at
d = 32, 6% at d = 64).

**B4. Bit budget (β-VAE only).** Specifying 36 defects among 1024 plaquettes
with signs takes about 254 bits. The β_KL = 0.01 latent at L = 32 carries
KL = 28 nats = 40 bits, which is short by 6.3×. Does not apply to the AE or
PCA. RS §2.5.

**B5. Full slope table and the β_KL correlation plateau.** RS §1 table, and the
RS §3 table: correlation 0.521 at β_KL = 0.01, a knee at 10–30, and 0.037 by
β_KL = 100. Raw latent–ρ_v correlation is 0.41 at β_KL = 100 but 0.054 within
fixed T. That is temperature, not vortices. `figures/fig13_vortex_preservation.png`.

**B6. Prior work in more detail.** RS §9 bullets for Hu et al. and Beach et al.
