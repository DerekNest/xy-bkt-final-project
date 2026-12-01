# Speaker notes (15-minute version)

These go into the deck's notes panel. `talk/extract_inputs.py` reads every
`## Slide N` and `## Backup BN` section below. Plain text only: `**` is
stripped, and the lines stay as written.

Each slide has:
- **Say:** the script. It's timed at about 140 words a minute. You don't have to say it word for word, but it shows how much fits in the time.
- **Point at:** what to point at on the slide while you talk.
- **Know:** the numbers to have ready.
- **If asked:** short answers. Longer ones are in `talk/qa_prep.md`.

The facts and sources are in `talk/outline.md`. If a number changes there,
change it here too.

Timing: 16 slides, about 15:00. The checkpoints are slide 5 by 3:30,
slide 9 by 8:00 and slide 13 by 12:30. If you're behind at a checkpoint,
use the "short version" line on the next slide.

---

## Slide 1: The question

Time: 0:40 (running 0:40)

Say:
Hi, I'm Derek. My project asks one question. If you train a beta-VAE on snapshots of the 2D XY model, and you turn up the KL weight so it has to compress harder, does the compressed code keep the vortices that drive the phase transition, or does it throw them away?

I compare it against two baselines: PCA, and a plain autoencoder that's the same network without the KL term.

Short answer: at the latent size I started with, every model throws the vortices away. The interesting part is why, and what it takes to get them back.

Point at: the title. Nothing else on this slide.

Know: three models, beta-VAE, AE, PCA. Main latent size 4.

---

## Slide 2: BKT, a transition with no order parameter

Time: 1:30 (running 2:10)

Say:
The XY model is a grid of spins that can point any direction in a plane, and neighbors want to line up. That's the whole Hamiltonian up there.

In 2D, Mermin-Wagner says a continuous symmetry like this can't break at any nonzero temperature. So in an infinite system there's no magnetized phase, and the usual order parameter is zero everywhere.

But there's still a phase transition, the BKT transition, and it's about vortices. A vortex is a spot where the spins wind all the way around once as you walk around a little square. An antivortex winds the other way.

[let the animation run] This is a 32 by 32 lattice getting heated up. Red circles are vortices, blue squares are antivortices. At low temperature there are none. Near T_BKT, the red line on the bar, a few show up, and they come in tight pairs. Above it the pairs come apart and there are dozens of them everywhere.

So that's why this is a hard test for unsupervised learning. There's no single number that tells you the phase. The physics is in where these little defects are and whether they're paired.

Point at: the animation. Wait for a pair to pop up near T_BKT and point at it. Point at the T_BKT line on the bar.

Know: T_BKT is about 0.89 in units of J. Vortex density rho_v is the number of defects divided by the number of sites. At L = 32 there are 1024 plaquettes.

If asked about the animation: it's a Metropolis simulation heated slowly, just for illustration. The training data came from a Wolff cluster sampler at fixed temperatures.

If asked why pairs: on a periodic lattice the windings have to add up to zero, so every vortex comes with an antivortex somewhere.

---

## Slide 3: What earlier ML work found, and the finite-size trap

Time: 1:00 (running 3:10)

Say:
Two papers set this up. Hu, Singh and Scalettar ran PCA on XY snapshots. The top two components just give you the direction of the magnetization. You get a circle, and its radius acts like an order parameter. PCA couldn't see vortices. Beach, Golubeva and Melko trained CNNs to classify the phases, and the CNN on raw angles mostly used the magnetization too.

But if Mermin-Wagner says the magnetization is zero, why is it there? Because our lattices are finite. Below the transition, |m| shrinks like L to a tiny power, so it does go to zero, just really slowly. In my data at T = 0.90 it only drops from 0.78 to 0.66 going from L = 8 to 32, which matches the prediction. So on any lattice you can simulate, |m| is the biggest, easiest signal in the data. That's what a model can learn instead of vortices.

Point at: the |m| vs T plot. It stays well above zero below T_BKT.

Know: |m| goes like L^(-eta/2) with eta at most 1/4. Ratio 0.846 measured vs 0.841 predicted.

If asked "isn't |m| zero by Mermin-Wagner?": only in the infinite system. It goes to zero, just slowly.

---

## Slide 4: The Monte Carlo data check out

Time: 0:40 (running 3:50)

Say:
Before training anything I made sure the data were right. I generated snapshots with the Wolff cluster algorithm at four lattice sizes. The standard check is the helicity modulus, which is how stiff the spins are against a twist. You find where it crosses 2T over pi at each size and extrapolate. I get T_BKT = 0.900, and the accepted value is 0.893. Counting the uncertainty from the fit choices, that's 1.2 sigma off, and it's off in the direction finite-size scaling predicts.

Short version: "The Monte Carlo data reproduce the known T_BKT to within 1.2 sigma."

Point at: left plot, where the curves cross the straight line. Right plot, the extrapolated point next to the literature value.

Know: 0.9001 vs 0.8929 (Hasenbusch 2005). On the statistical error alone it's 3.2 sigma. With the systematic from eight fit variants it's 1.2 sigma.

If asked why the helicity modulus isn't used later: it's a property of the whole ensemble, not of one snapshot. Everything after this uses per-snapshot quantities: vortex density, |m| and energy.

---

## Slide 5: Setup, three models and what I measure

Time: 1:15 (running 5:05)

Say:
Here's the setup. Each snapshot goes in as two images, the cosine and the sine of each angle. At L = 32 that's 2048 numbers. The encoder squeezes that down to just 4 numbers, z, and the decoder tries to rebuild the whole snapshot from those 4. [optional: draw the bottleneck on the board here]

The loss is the squared error of the rebuild, plus beta times a KL term that pushes the code toward a plain Gaussian. Turning up beta means harsher compression.

The autoencoder is the exact same network with the KL term removed, so any difference between the two is the KL penalty and nothing else. PCA is the linear baseline.

I measure two things. First, do vortices come back out? I count them in the original and in the rebuild and fit a line. A slope of 1 means kept, and 0 means lost. Second, what's in the code itself? I train small models called probes to predict physics quantities from z. Everything is on test data the models never saw, with three seeds each.

Point at: the arrow diagram, then the z box (the bottleneck), then the three cards.

Board sketch (optional, 15 seconds): a wide rectangle labeled "2048 numbers", a funnel into 4 dots labeled "z", a funnel back out to a wide rectangle labeled "rebuild". Write "loss = (x - x-hat)^2 + beta KL" under it. That's the whole idea.

Know: beta_KL from 0.01 to 300. 9,600 test snapshots per lattice size. Reconstructions are decoded from the mean mu, not a random sample, so missing vortices come from the code, not from sampling noise.

---

## Slide 6: Result 1, no vortices at latent size 4

Time: 1:10 (running 6:15)

Say:
First result. On the left is a real snapshot at T = 1.10 with 18 defects. Next to it are reconstructions from the autoencoder and the beta-VAE. Every one is basically a smooth field with zero vortices.

It's not just this example. The vortex slope is never above 0.05 for any model, any beta, any lattice size. At L = 32, about 7,600 of the 9,600 test snapshots have at least one defect, but only about 1,200 of the autoencoder's rebuilds do.

The key part is that the autoencoder, which has no KL term at all, loses them too, and so does PCA. So at 4 dimensions the KL penalty can't be the reason. Something else is going on. It turns out there are three separate ways to lose vortices: the code is too small, the loss doesn't reward drawing them, and the latent units can switch off. I'll start with the last one because it's quick.

Point at: the original (count a couple of circles), then the empty reconstructions. Then the two big numbers.

Know: max slope 0.052 (PCA, L = 8). 1,237 of 9,600 AE rebuilds have a defect, vs 7,594 originals.

---

## Slide 7: Posterior collapse is set by the effective beta

Time: 0:40 (running 6:55)

Say:
Posterior collapse is when the KL penalty wins and a latent dimension stops carrying anything. At L = 8 it starts at beta = 3. At L = 32 it doesn't start until 100. That looks like the lattice size matters, but it's just bookkeeping. The squared error is summed over 2L-squared numbers, and the KL term is one number. So divide beta by 2L-squared, and all four sizes fall on one curve. So a beta value doesn't mean anything unless you say the system size.

Short version: "Collapse depends on beta over 2L-squared, not beta alone. Details in the paper."

Point at: the left panel (curves spread apart), then the right panel (on top of each other).

Know: collapse onset beta = 3 (L = 8), 30 (L = 16, 24), 100 (L = 32), a factor of 33. "Active" means KL above 0.01 nats.

---

## Slide 8: Why a straight-line probe can't read the code

Time: 1:15 (running 8:10)

Say:
So what is in the 4-number code? My first try used linear regression. It said the code holds the direction of the magnetization and nothing else. |m|, temperature and vortex count all came out near zero. My first write-up said those were absent from the code. That was wrong, and here's why.

The code is mostly the overall direction the spins point. Call that angle phi. By symmetry every direction is equally likely. Now take anything that doesn't care about direction, like |m| or the vortex count. For every snapshot pointing one way, there's an equally likely one pointing the opposite way with the same |m|. Average over them and the covariance cancels to zero. So a straight line scores zero whether the information is there or not.

PCA is the cleanest example. Its top two components are literally m_x and m_y, which give you |m| exactly. But the correlation with |m| is 0.009. The information is in the radius, and a straight line can't read a radius off a circle. So I needed nonlinear probes.

Point at: the high bars for orientation, then the near-zero bars for |m|, T and rho_v. Then the Cov = 0 line.

Know: orientation R² 0.70 to 0.90. PCA: correlation 0.009, mutual information 0.79 nats.

If you want to draw it: a circle of dots in the (z1, z2) plane. Distance from the center is |m|. Any straight line through it averages to zero.

---

## Slide 9: Nonlinear probes, global kept and local lost

Time: 1:10 (running 9:20)

Say:
So I trained four kinds of probes, from linear up to a small neural net. So a probe can't cheat by just knowing the temperature, I subtracted the average at each temperature first. The probe has to predict how this snapshot differs from a typical one at the same T.

The probes do work. The wobble in |m| comes out at R² between 0.17 and 0.38. But vortex count and energy both come out under 0.04 for every autoencoder and beta-VAE, even at 64 latent dimensions.

The pattern: |m| is one global number for the whole lattice. Energy and vortex count are sums of little local pieces. The code keeps the global mode and drops the local stuff, and vortices are a casualty of that. I also checked whether the tiny vortex signal that's left is just energy in disguise. At L = 16 it is. That test is in the backup.

So "absent" was wrong. It's "not linearly readable, and only a weak trace nonlinearly."

Point at: top panel (rho_v): every bar under the dashed 0.05 line. Bottom panel (|m|): bars well above it. The y-axes have different scales, so say that.

Know: dashed line = 0.05 cutoff, set before the results. |m| 0.17 to 0.38 for AE and beta-VAE (PCA up to 0.48). rho_v and energy below 0.04.

If asked about the energy control: within one temperature, more vortices means more energy. Given energy, |m| and the three longest-wavelength modes, z adds nothing about vortex count at L = 16. At L = 32 a tiny bit survives (at most 0.017), and I don't call that vortex information. (Backup B1.)

---

## Slide 10: How much width do vortices need?

Time: 0:50 (running 10:10)

Say:
Reason one is width. PCA is handy here because one fit gives you every size of code at once, and with all the components it rebuilds perfectly, so the curve has to end at a slope of 1. To keep half the vortices you need about 150 of 512 components at L = 16, and about 550 of 2048 at L = 32. That's a quarter or more of everything. A 4-number code is under one percent. Vortices are small, sharp, local things, so they're spread across the whole spectrum instead of sitting in a few top directions.

Point at: the curve and where it crosses 0.5.

Know: 25 to 30% of full dimensionality to reach slope 0.5. 4 dims is 0.8% (L = 16) and 0.2% (L = 32).

---

## Slide 11: The loss function doesn't care about vortices

Time: 0:50 (running 11:00)

Say:
Reason two is the loss. I took real test snapshots and cooled them toward zero temperature for ten steps, which wipes out 86 percent of the vortices. Then I measured how much squared error that deletion costs, in the same units the models train on. It costs 0.25 per site. The trained autoencoder already makes an error of 0.45 per site. So a vortex-free copy of the true snapshot would score better than what the model actually produces. The model has bigger problems to fix first and no reason to spend effort on vortices.

Bit of physics in it too: below T_BKT, removing vortices is cheap because bound pairs are a small local twist. Above it, a free vortex bends the whole field, and removing it costs 2.6 times more.

Point at: the bar chart. Green bar (delete vortices) shorter than the model bars.

Know: 0.252 (delete 86% of vortices) vs 0.446 (AE) and 0.459 (PCA). By temperature at L = 32: 0.139 below, 0.214 near, 0.360 above.

---

## Slide 12: Widen the latent, where beta starts to matter

Time: 1:00 (running 12:00)

Say:
So if width is the problem, give it width. I reran at L = 16 with 8, 16, 32 and 64 latent dimensions, and the vortices come back. The autoencoder's slope goes up 15 times from 4 to 64 and is still climbing.

And this is where my original question finally gets an answer. At 4 and 8 dimensions the beta-VAE and the autoencoder are the same. At 16 the beta-VAE is 7 percent lower, at 32 it's 17 percent lower, and at 64 it's 0.21 against 0.34. So the KL penalty costs about 40 percent of the vortices the same network keeps without it. The question only makes sense once the code is big enough to hold vortices in the first place.

Short version: "With more width the vortices come back, and that's when the KL penalty starts costing them: 40 percent at 64 dimensions."

Point at: the gap between the AE and beta-VAE lines opening up on the right.

Know: d = 64: AE 0.341, beta-VAE 0.206, PCA 0.271. AE passes PCA from d = 16 on.

---

## Slide 13: Omitted, not misplaced

Time: 0:50 (running 12:50)

Say:
A slope only counts vortices. It can't tell a decoder that puts them in the right places from one that sprinkles the right number at random. So I matched them up: a drawn vortex counts if the original has one of the same sign within one square.

When these decoders draw a vortex, about 9 times out of 10 it's a real one, against about 1 in 3 by chance. What the beta-VAE loses is recall. It draws about half as many vortices as the autoencoder, at the same precision. So the KL penalty makes the decoder leave vortices out, not put them in the wrong place.

Point at: the original (10 defects), the AE panel (6 drawn, all matched), the beta-VAE panel (2 drawn, both matched).

Know: precision 0.915 (AE) and 0.939 (beta-VAE) vs chance 0.34 to 0.38. Recall 0.309 vs 0.168. The 46% recall drop and the 40% slope drop are different measurements, so they don't have to match.

---

## Slide 14: Limits and next steps

Time: 0:45 (running 13:35)

Say:
A few things I can't claim. The width sweep was still climbing at 64, and I only ran it at L = 16. And none of the models found the transition itself. The error rises fastest near T = 1.08, where vortices multiply, not at T_BKT.

I also want to say this changed along the way. Reviews caught two claims that were stronger than the evidence: the "absent" claim you saw, and a PCA number that turned out to be an artifact of pooling across temperatures. For the follow-up tests I wrote the decision rules down and committed them before running anything.

Next steps come straight from the results: rotate each snapshot so the code stops spending itself on direction, and add a loss term that cares about winding numbers.

Point at: the left card, then the right card.

Know: pooling artifact: PCA went from 0.187 nats pooled to 0.016 inside each temperature. Rules committed before the runs (backup B2).

---

## Slide 15: Where this fits

Time: 0:40 (running 14:15)

Say:
Quick slide on where this fits. The ML side is all from class: PCA, autoencoders and VAEs, KL divergence, mutual information, the regression probes. What I had to learn was mostly the physics, BKT and finite-size scaling, plus the symmetry argument and the mutual information estimator.

And it's not just an XY thing. Compress any field with small defects using MSE and a small latent, and they get smoothed out. Same issue for vortices in superconducting films, dislocations in 2D melting, skyrmions in magnets, vortices in turbulence. If you do ML on any of those, check that the code is big enough and the loss actually cares about the defects.

Point at: each card as you name it.

---

## Slide 16: Takeaway

Time: 0:45 (running 15:00)

Say:
So, does β-VAE compression keep the vortices? The width of the code decides first, and the KL penalty only trims what a wide code keeps.

Small code, 4 dims: every model drops the vortices. The best vortex slope anywhere is 0.052, and that includes the plain autoencoder and PCA, so the KL term isn't the reason.

Wide code, 64 dims: vortices come back, and the KL penalty costs about 40% of them. It leaves them out rather than misplacing them: about nine in ten vortices it draws are in the right place.

Why the small code loses them, in three words each: too narrow, wrong target, spent on |m|. Half the vortex density takes about a quarter of all dimensions; squared error doesn't reward keeping them; and the code spends itself on the global magnetization.

AI use is itemized in AI_USE.md. Thanks, happy to take questions.

Point at: the two big numbers, then the three-part row.

---

## Backup B1: Energy and large-scale controls

Use if someone asks "isn't the vortex signal just energy?"

Within one temperature, more vortices means more energy, so energy alone predicts the vortex residual at R² of about 0.45. The test is how much z adds on top of a set of controls C. Left of each arrow, C is energy. Right of the arrow, C is energy, |m| and the three longest-wavelength Fourier shells. At L = 16 the gain goes to zero for the AE and the beta-VAE. At L = 32 a little survives, at most 0.017, and I committed beforehand to calling that "information beyond energy and the lowest modes," not vortex information.

## Backup B2: What was committed before the runs, and what changed

Use if someone asks how you avoided fitting the story to the results.

The probe rule (recovered means R² of at least 0.05 with the CI above zero) and both control rules were committed to git before each run. None of the three pre-registered outcomes matched exactly, and that's how it's reported. After review: "absent" became "not linearly decodable," the PCA "3 to 6 times more" claim was a pooling artifact, the bit budget shrank to 254 bits (beta-VAE only), and T_BKT got fit systematics (3.2 sigma became 1.2 sigma).

## Backup B3: No signature of the transition

Every model's error rises most steeply near T = 1.08, where the specific heat peaks and vortices multiply, not at T_BKT of about 0.89.

## Backup B4: The eight T_BKT fit variants

The systematic is half the range of the variants with at least one degree of freedom, and it's applied downward only. With form A alone it would be 2.3 sigma.

## Backup B5: Pooling across temperature inflated the old MI numbers

The spread of the data changes with temperature, so pooling the residuals fakes a dependence. Inside each temperature bin, PCA drops from 0.187 to 0.016 nats.

## Backup B6: The beta-VAE's channel is 6.3 times too small

Placing 36 defects among 1024 plaquettes, with signs, takes about 254 bits. The beta = 0.01 latent carries about 40 bits. This only applies to the beta-VAE. The AE and PCA have no channel limit.
