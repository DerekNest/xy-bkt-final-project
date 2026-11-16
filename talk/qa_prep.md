# Q&A prep

Answers are written to be said out loud. Each one points to the section to
reread beforehand: RS = `docs/results_summary.md`, S6 = `docs/stage_6.md`.
Questions marked **(N)** are ones Prof. Nussinov is especially likely to ask.

---

## Physics and data

**1. (N) If Mermin–Wagner says there's no order, why is |m| nonzero in your
data?**
Mermin–Wagner is about the infinite system. On a finite lattice below T_BKT,
correlations decay as a power law, so |m| ∼ L^(−η(T)/2) with η ≤ 1/4. It does
go to zero, but very slowly. In my data at T = 0.90, |m| drops from 0.778 at
L = 8 to 0.658 at L = 32. That's a ratio of 0.846, against 0.841 predicted with
the critical η = 1/4. The check only works because T = 0.90 is right next to
T_BKT, since η varies with T below it. So |m| is a finite-size effect, but on
lattices you can simulate it's the biggest signal in the data, and that's why
I track it. *(RS §0, "Why |m| is in the analysis at all")*

**2. (N) Why not use the helicity modulus per configuration? That's the
quantity that actually sees the transition.**
A single configuration doesn't have a helicity modulus. Υ is built from a mean
and a second moment, a fluctuation term, over thousands of configurations at
fixed (L, T). It's a property of the ensemble. So I use it only to validate the
Monte Carlo data and locate T_BKT. Everything that compares a snapshot to its
code or its reconstruction uses per-configuration quantities: ρ_v, |m| and the
energy. A per-configuration twist response would be a different quantity, and I
didn't test one. *(RS §0, "Υ is used for this and nothing else")*

**3. Your T_BKT is 0.9001 and the literature says 0.8929. Isn't that off?**
On the statistical error alone (0.0023) it would be 3.2σ. But the extrapolation
depends on choices: fit form, whether to include L = 8, and how to interpolate
the crossing. Running all eight combinations gives a systematic of 0.0055,
which is more than twice the statistical error, and that puts me at 1.2σ. The
systematic is probably one-sided, because every variant that sets it sits at or
below 0.9001, and crossings approach T_BKT from above. If I only used the
two-parameter fit form, the systematic would be 0.0021 and the gap 2.3σ. I
report both. With L ≤ 32, 1/(ln L)² only spans 0.08–0.23, so bigger lattices
would help more than more statistics. *(RS §0; S6 Part E)*

**4. Was the T_BKT error rule chosen after seeing the answer?**
The combination rule (Stage 1 fit as the centre, systematic = half the range of
the variants with at least one degree of freedom) was written into the analysis
code and its test before the bootstrap was run. It was committed in the same
commit as the results, though, so git history alone can't prove the order. I
say that in the write-up. *(RS §0)*

## The models and the setup

**5. (N) What does "effective β" mean?**
The reconstruction term is a squared error summed over every site and both
channels, so it's a sum of 2L² terms, while the KL term is one number per
configuration. So the same β_KL is weaker per site on a bigger lattice. The real
control parameter is β_KL/(2L²). In practice: collapse starts at β_KL = 3 for
L = 8 but not until 100 for L = 32, a factor of 33, yet against β_KL/(2L²) all
four sizes fall on one curve. *(RS §7; fig16c)*

**6. (N) Why decode from μ and not from a sample of z?**
The posterior mean is the code's best single summary of the input. Decoding a
random sample adds noise on top, and that noise would change the reconstructed
field. I wanted any difference in vortices to come from what the code holds,
not from sampling. It also makes the β-VAE directly comparable to the AE, whose
code is deterministic. An audit of the code confirmed every reconstruction uses
μ with the model in eval mode, so no vortex slope had to be redone. *(RS
preamble; S6 Part A, item 2)* [The first two sentences are my reasoning. The
docs only record that μ is used.]

**7. What is the "vortex slope" exactly?**
For each test configuration I count the vortex density of the original and of
its reconstruction, then regress one on the other across the test set. A slope
of 1 means vortices are kept on average, and 0 means they're all lost. It counts
vortices but doesn't check where they are, which is why I added the
location-matched metric. *(RS §1; paper Sec. III.B)*

**8. How do you count a vortex on a lattice?**
For each plaquette, I take the four bond angle differences going around it,
wrap each into (−π, π], and add them up. Divided by 2π, that gives a winding
number of −1, 0 or +1. On a periodic lattice the windings sum to zero exactly,
so vortices and antivortices always come in equal numbers. *(paper Sec. II.A)*

## What the latent contains

**9. Explain again why the linear probe is blind.**
The code mostly stores the direction of the magnetization, so z is roughly
|m| times (cos φ, sin φ). By the O(2) symmetry, every direction φ is equally
likely and independent of |m|, T and the vortex count. Take any quantity f that
doesn't depend on direction. For every configuration pointing one way, there's
an equally likely one pointing the opposite way with the same f, so the
covariance of z with f averages to zero. A linear probe then scores R² ≈ 0
whether or not the information is there. PCA shows it most clearly: its
components are exactly m_x and m_y, which determine |m|, yet their correlation
with |m| is 0.009, while the mutual information is 0.79 nats. *(RS §2.2, §5)*

**10. (N) Why the 0.05 threshold for "recovered"?**
The brief for the follow-up said "clearly above zero, CI excluding zero", and
0.05 was the operational version of "clearly", fixed and committed before any
probe ran (commit `1a55802`, results in `41f6d1d`). [Per AI_USE.md, the AI
assistant proposed the 0.05 value, and I approved it before the run.] The
conclusion does depend on it. With a CI-only rule, all 18 AE and β-VAE rows
would count as "encoded but not reconstructed", and the energy reference would
count as recovered too. The numbers don't change, only the label, so I report
both readings. The best ρ_v score for any AE or β-VAE is 0.035. *(RS §2.3)*

**11. Doesn't the energy-control test (B2) say z does carry vortex
information?**
By the letter of the pre-registered rule, yes: adding z to the energy improved
the vortex prediction in all 24 rows. But three things limit it. The gain only
shows up with the MLP probe. At L = 32 it's about five times what z predicts on
its own, which is the signature of a suppressor. And the true |m| alone
reproduces part of it. So B2 couldn't separate "z knows about vortices" from
"z knows global modes that help split up the energy". B3 was designed to
separate them. *(RS §2.3, Part B2; S6 Part B2 "Reading")*

**12. (N) What could the L = 32 residual be?**
After conditioning on energy, |m| and the three lowest Fourier shells, z still
adds ΔR² up to 0.017 for the AE and β-VAE at L = 32, and up to 0.028 for PCA.
Two candidates, neither tested. First, modes beyond the third shell: the three
shells reach |k| ≤ 2·(2π/L), which covers a smaller physical range at L = 32
than at L = 16, and that fits the residual surviving only at L = 32. Second,
the split of long-wavelength fluctuations into parts parallel and perpendicular
to m. The power spectrum doesn't capture that split, but PCA's components encode
it directly, which fits PCA having the largest residual. As fixed in advance, I
call it "information beyond energy and the three lowest modes", not vortex
information. *(RS §2.3, Part B3; S6 Part B3)*

**13. (N) Why does KSG mutual information fail at high latent dimension?**
KSG estimates MI from nearest-neighbour distances. With only 300 samples per
temperature bin, in many dimensions the neighbours are far apart and the
estimate is biased toward zero. I calibrated it on Gaussians with a known
0.2 nats of MI. It recovers 100% at d = 1, 78% at d = 4, 51% at d = 8, 30% at
d = 16, 15% at d = 32 and 6% at d = 64. The real data agree: the |m| reference
falls to 0.002 nats at latent_dim 64 while the MLP probe finds |m| *better*
there. So I only trust KSG at latent_dim 4, where all models share the same bias.
*(RS §2.4; S6 Part C, "Calibration")*

**14. Why residualize within temperature, and why with train-split means?**
ρ_v depends strongly on T, so any code that knows T would look like it knows
vortices. Subtracting the mean at each temperature removes that route. The
original Stage 5 version subtracted test-split means. The audit caught that,
and Stage 6 uses train-split means, so nothing about the test set leaks into
the targets. *(S6 Part A, last paragraph; S6 Part B, "Targets")*

**15. What was wrong with the earlier "PCA has 3–6× more vortex information"
result?**
It came from subtracting each temperature's mean and then pooling all
temperatures into one mutual-information estimate. That removes the mean
dependence on T but not the dependence of the spread. At high T both the latent
and ρ_v fluctuate more, so the pooled residuals stay linked through temperature
even when they're independent at fixed T. Estimating inside each temperature
bin cuts PCA from 0.187 to 0.016 nats. The direction (PCA slightly ahead at
latent_dim 4) survives, but every value is small. *(RS §3 correction box, §4;
S6 Part C, "Does the PCA-vs-AE gap survive?")*

## Width, β_KL and the information budget

**16. (N) Why doesn't the β-VAE information-budget argument apply to the AE or
PCA?**
For the β-VAE, the KL term bounds how much information a noisy code can carry.
KL divided by ln 2 is a limit in bits. Placing about 36 defects on 1024
plaquettes with signs takes about 254 bits, and the β_KL = 0.01 code at L = 32
carries 40 bits, so it's short by 6.3×. The AE and PCA codes are deterministic,
four continuous numbers with no noise, so there's no channel limit of that
kind. Their limits come from width and the objective instead, which is what the
capacity curve and the quench experiment show. My first version applied the
budget to all three models, and that was a mistake. *(RS §2.5)*

**17. If the KL term matters at 64 dimensions, why say it doesn't matter at 4?**
At latent_dim 4 and 8 the β-VAE at β_KL = 1 and the AE are indistinguishable
in vortex slope (0.019 vs 0.023 at 4, 0.050 vs 0.051 at 8), and PCA and the AE
lose vortices just as badly. So at 4 dimensions the width is the binding
constraint, not β_KL. The gap opens as the latent widens: 7% at 16 (0.105 vs
0.113, seed s.d. 0.001), 17% at 32, and 40% at 64, where the AE reaches 0.341
and the β-VAE 0.206. *(RS §8b)*

**18. Your 40% and 46% numbers disagree. Which is right?**
Both. They're different metrics. The 40% is the vortex-density regression slope
(0.206 vs 0.341), which compares densities across configurations. The 46% is
one-to-one location-matched recall (0.168 vs 0.309), which counts matched
defects. They're consistent: the β-VAE draws 47% fewer defects (14,960 vs
28,346) at essentially the same precision, so its matched defects fall by about
the same amount. *(RS §8b, "The answer to the question")*

**19. Couldn't the matched vortices just be luck, since high-T configurations
are full of vortices?**
That's why there's a chance baseline: each reconstruction is also scored
against a different original at the same temperature, which keeps both
densities and destroys only the spatial correspondence. Chance precision is
0.34–0.38. The models get 0.84–0.95. And a one-to-one bound corrects for one
reconstructed vortex matching two adjacent originals. *(S6 Part D)*

**20. Why does β_KL = 100 score higher on the vortex residual than β_KL = 1?**
At L = 16 it does: 0.035 vs 0.017. A likely reason, not tested, is that with
only 1–2 live dimensions less of the code goes to orientation and more to
temperature, and the pooled T score agrees (0.67 vs 0.44). But three seeds are
too few at β_KL ≥ 100, so I don't make claims there. *(S6 Part B, "Other
observations"; RS §10)*

## Prior work and the bigger picture

**21. (N) How is this different from Hu, Singh & Scalettar 2017?**
They ran PCA on the XY model at one size, L = 30, with the same (cos θ, sin θ)
encoding. They found the leading components give circles whose radius acts like
an order parameter, and that PCA on raw spins can't recognize vortices. Their
autoencoder was applied to the Ising model only. I train autoencoders and
β-VAEs on XY spins at four sizes and sweep both the KL weight and the latent
width. I measure *how much* of the PCA spectrum vortices need (25–30%), not
just that the leading components miss them. And I test the latent directly
with nonlinear probes and within-temperature MI, and score reconstructions with
a location-matched metric. My §2.1–2.2 result is really the same structure they
saw: the leading PCA components are the magnetization modes, and |m| sits in
the radius. *(RS §9)* [Read their XY section yourself before the talk; the
summary in the docs came through an automated fetch of the full text.]

**22. (N) How is this different from Beach, Golubeva & Melko 2018?**
Theirs is supervised: networks trained to classify configurations as above or
below T_KT, at L = 8–64. On raw angles their CNN classified well but used the
finite-size magnetization. With vorticity as input, the estimates scaled toward
T_KT, and a network built to compute vorticity helped only on large lattices,
which they put at L > 32, or over 1000 spins. Mine is unsupervised, and the
reconstruction objective makes the same choice their CNN made: it encodes the
magnetization. My biggest lattice, L = 32 (1024 spins), is right at the edge of
their threshold, so their result is consistent with mine, but it's about a
different objective and I didn't test it directly. *(RS §9)*

**23. Did any model find T_BKT?**
No. Reconstruction error rises most steeply around T ≈ 1.08, which is where the
specific heat peaks and vortices proliferate fastest. That's the crossover
above the transition, not T_BKT itself. The within-temperature MI of z with ρ_v
also shows no feature near T_BKT. *(RS §6; figs 15, 23)*

**24. Isn't the conclusion just "a 4-number code is too small"? Why is that
interesting?**
Partly, yes, and the capacity curve puts a number on how small: vortices need
about 25–30% of full dimensionality for a linear code. But it's not only width.
The quench experiment shows the squared-error loss would prefer a vortex-free
field anyway, the symmetry makes the code waste capacity on orientation, and the
KL effect only appears once there's room. That points to specific fixes: remove
the O(2) direction, and add a winding-aware loss term. *(RS §2b, §2c, §11)*

**25. How did you use AI, and how do you know the numbers are right?**
I used Claude Code for code, analyses, write-ups and drafts, and it's itemized
stage by stage in AI_USE.md. I set the question, the physics and the stage
protocol, and every stage stopped for my review of its validation output before
the next one. The Monte Carlo was checked against the spin-wave limit and the
literature T_BKT, the decision rules for the latent tests were committed before
the runs, and the write-up's numbers were checked against the stored results.
Two external reviews caught real errors, and the corrections are recorded in
the docs. *(AI_USE.md; S6 Part F)*
