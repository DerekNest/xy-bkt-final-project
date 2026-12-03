# Speaker notes (15-minute version)

Note (Dec 3): in the live Google deck, each talk slide's notes were cut down to the Time line and the Say text, because Derek reads from them. This file keeps the full version (One line, Point at, Know, If asked).

Note (Dec 3, later): right before the talk the live deck was stretched to about 17 to 18 minutes. Wording was added on slides 2 to 8, 12, 13 and 16, backup B1 moved into the talk after slide 9, and a new animation slide ("Smoothing a snapshot erases its vortices", talk/slide_figures/s11_smoothing.gif from talk/make_animation_smoothing.py) was added before slide 11. The live deck notes are the current script; the sections below are the earlier version.

These go into the deck's notes panel. `talk/extract_inputs.py` reads every
`## Slide N` and `## Backup BN` section below. Plain text only: `**` is
stripped, and the lines stay as written.

Each slide has:
- **One line:** the point of the slide. If you blank, say this and point at the plot.
- **Say:** the script. It's timed at about 140 words a minute. You don't have to say it word for word, but it shows how much fits in the time.
- **Point at:** what to point at on the slide while you talk.
- **Know:** the numbers to have ready.
- **If asked:** short answers. Longer ones are in `talk/qa_prep.md`.

The facts and sources are in `talk/outline.md`. If a number changes there,
change it here too.

Timing: 16 slides, about 14:00 of script, which leaves a minute for the
animation, pointing and clicking. The checkpoints are slide 5 by 3:30,
slide 9 by 8:00 and slide 13 by 12:00. If you're behind at a checkpoint,
use the "short version" line on the next slide.

What worked for the other groups, from the peer-review notes:
- Talk to the plot, not to the notes. The group that read its slides was the hardest to follow.
- Speak up and face the room. Two groups were hard to hear.
- Slow down on the results (slides 6 and 12). One group rushed its results at the end.
- Draw one thing on the board (slide 5). The U-Net drawing was the clearest moment of that talk.

---

## Slide 1: The question

Time: 0:40 (running 0:40)

One line: Does compressing harder throw away the vortices?

Say:
Hi, I'm Derek. My project asks one question. If you train a beta-VAE on snapshots of the 2D XY model, and you turn up the KL weight so it has to compress harder, does the compressed code keep the vortices that drive the phase transition, or does it throw them away?

I compare it against two baselines: PCA, and a plain autoencoder that's the same network without the KL term.

Everyone knows compressing loses information. What I wanted to know is which information goes first. Short answer: the vortices do, the one thing that actually drives the transition, and it happens in every model I tried. The interesting part is why, and what it takes to get them back.

Point at: the title. Nothing else on this slide.

Know: three models, beta-VAE, AE, PCA. Main latent size 4.

---

## Slide 2: BKT, a transition with no local order parameter

Time: 1:25 (running 2:05)

One line: The transition is about vortex pairs coming apart, not about magnetization.

Say:
The XY model is a grid of spins that can point any direction in a plane, and neighbors want to line up. That's the whole Hamiltonian up there.

In 2D, Mermin-Wagner says a continuous symmetry like this one can't break at any nonzero temperature. So in an infinite system there's no magnetized phase, and the magnetization is zero everywhere.

But there's still a phase transition, the BKT transition, and it's about vortices. A vortex is a spot where the spins wind all the way around once as you walk around a little square. An antivortex winds the other way.

[let the animation run] This is a 32 by 32 lattice getting heated up. Red circles are vortices, blue squares are antivortices. At low temperature there are none. Near T_BKT, the line on the bar, a few show up, and they come in tight pairs. Above it the pairs come apart and there are dozens everywhere.

That's why this is a hard test for unsupervised learning. No local quantity you can read off one snapshot tells you the phase. The physics is in where these defects are and whether they're paired.

Point at: the animation. Wait for a pair to pop up near T_BKT and point at it. Point at the T_BKT line on the bar.

Know: T_BKT is about 0.89 in units of J. Vortex density rho_v is the number of defects divided by the number of sites. At L = 32 there are 1024 plaquettes.

If asked about the animation: it's a Metropolis simulation heated slowly, just for illustration. The training data came from a Wolff cluster sampler at fixed temperatures.

If asked why they're bound in pairs: a single vortex costs energy that grows like the log of the system size, and a tight pair doesn't. The entropy of a free vortex also grows like log L, so above some temperature the entropy wins and pairs come apart. (On a periodic lattice the windings also add up to zero, so vortices and antivortices come in equal numbers.)

If asked "isn't the helicity modulus an order parameter?": it does tell the phases apart, but it's a response of the whole system, not something local, and one snapshot doesn't have one. That's the next-but-one slide.

---

## Slide 3: What earlier ML work found, and the finite-size trap

Time: 0:55 (running 3:00)

One line: On a finite lattice the magnetization is the biggest signal, and that's what ML tends to learn.

Say:
People have tried ML on this model before. When they ran PCA or trained neural nets on XY snapshots, the models mostly picked up the overall magnetization, not the vortices.

But if Mermin-Wagner says the magnetization is zero, why is it there at all? Because real lattices are finite. It does go to zero as the lattice grows, just really slowly. In my data it only drops from 0.78 to 0.66 going from L = 8 to 32. So on any lattice you can simulate, |m| is the biggest, easiest signal, and that's what a model learns instead of vortices.

Point at: the |m| vs T plot. It stays well above zero below T_BKT.

Know: below T_BKT, |m| goes like L^(-eta/2) with eta at most 1/4. Ratio 0.846 measured vs 0.841 predicted.

If asked "isn't |m| zero by Mermin-Wagner?": only in the infinite system. It goes to zero, just slowly.

---

## Slide 4: The Monte Carlo data check out

Time: 0:15 (running 3:15)

One line: The simulation reproduces the known T_BKT.

Say:
Before training anything, I checked that my simulation gets the known transition temperature. I get 0.900 and the accepted value is 0.893, so the data are good.

Point at: left plot, where the curves cross the straight line. Right plot, the extrapolated point at the left edge next to the dotted literature line. (The legend is too small to read from the back, so point, don't refer to it.)

Know: 0.9001 vs 0.8929 (Hasenbusch 2005). On the statistical error alone it's 3.2 sigma. With the systematic from eight fit variants it's 1.2 sigma.

If asked why the helicity modulus isn't used later: it's a property of the whole ensemble, not of one snapshot. Everything after this uses per-snapshot quantities: vortex density, |m| and energy.

---

## Slide 5: Setup, three models and what I measure

Time: 1:20 (running 4:35)

One line: Same network with and without the KL term, plus PCA. Two measurements.

Say:
Here's the setup. Each snapshot goes in as two images, the cosine and the sine of each angle. At L = 32 that's 2048 numbers. The encoder squeezes that down to just 4 numbers, z, and the decoder tries to rebuild the whole snapshot from those 4. [optional: draw the bottleneck on the board here]

The loss is the squared error of the rebuild, plus beta times a KL term that pushes the code toward a plain Gaussian. Turning up beta means harsher compression. People add the KL term because it makes the code smooth enough to generate new snapshots from, and it tends to make each number in the code mean one thing. My question is what that costs.

The autoencoder is the exact same network with the KL term removed, so any difference between the two is the KL penalty and nothing else. PCA is the linear baseline.

I measure two things. First, do vortices come back out? I count them in the original and in the rebuild and fit a line. A slope of 1 means kept, and 0 means lost. Second, what's in the code itself? I train small models called probes to predict physics quantities from z. Everything is on test data the models never saw, with three seeds each.

Point at: the arrow diagram, then the z box (the bottleneck), then the three columns.

Board sketch (optional, 15 seconds): a wide rectangle labeled "2048 numbers", a funnel into 4 dots labeled "z", a funnel back out to a wide rectangle labeled "rebuild". Write "loss = (x - x-hat)^2 + beta KL" under it. That's the whole idea.

Know: beta_KL from 0.01 to 300. 9,600 test snapshots per lattice size. Reconstructions are decoded from the mean mu, not a random sample, so missing vortices come from the code, not from sampling noise.

---

## Slide 6: Result 1, no vortices at latent size 4

Time: 1:10 (running 5:45)

One line: At 4 dimensions no model rebuilds vortices, not even the plain autoencoder or PCA.

Say:
First result. Slow down here. On the left is a real snapshot at T = 1.10 with 18 defects. Next to it are reconstructions from the autoencoder and the beta-VAE. Every one is basically a smooth field with zero vortices.

It's not just this example. The vortex slope is never above 0.05 for any model, any beta, any lattice size. At L = 32, about 80 percent of the test snapshots have at least one defect, but only 13 percent of the autoencoder's rebuilds do.

The key part is that the autoencoder, which has no KL term at all, loses them too, and so does PCA. So at 4 dimensions the KL penalty isn't the main reason. There are three separate ways to lose vortices: the code is too small, the loss doesn't reward drawing them, and the latent units can switch off. I'll start with the last one because it's quick.

Point at: the original (count a couple of circles), then the empty reconstructions. Then the two big numbers.

Know: max slope 0.052 (PCA, L = 8). 1,237 of 9,600 AE rebuilds have a defect (13%), vs 7,594 originals (79%). The example was picked by position in the test set, not by looks. It happens to be a low one: a typical snapshot at this temperature has about 50 defects, so the typical case is worse for the models.

If asked "does KL really do nothing at 4 dimensions?": on the smallest lattice it does. At L = 8, beta = 1 gives a slope of 0.017 against the autoencoder's 0.039. That fits the next slide: beta is effectively four times stronger at L = 8 than at L = 16. But every model is already under 0.05, so there's very little left to lose.

---

## Slide 7: Posterior collapse is set by the effective beta

Time: 0:25 (running 6:10)

One line: Collapse depends on beta over 2L-squared, not on beta alone.

Say:
Quick side point. If you turn beta up far enough, the KL penalty wins and parts of the code just switch off. Where that happens depends on the lattice size, because the squared error adds up over every spin and the KL term is one number. Once I scale beta by the lattice size, all four sizes fall on one curve. So a beta value doesn't mean much unless you also say the system size.

Short version: "Collapse depends on beta over 2L-squared, not beta alone. Details in the paper."

Point at: the left panel (curves spread apart; blue is L = 8, pink is L = 32), then the right panel (on top of each other).

Know: collapse onset beta = 3 (L = 8), 30 (L = 16, 24), 100 (L = 32), a factor of 33. "Active" means KL above 0.01 nats.

---

## Slide 8: Why a straight-line probe can't read the code

Time: 0:40 (running 6:50)

One line: Linear probes score zero by symmetry, even when the information is there.

Say:
What's actually in those 4 numbers? I started with linear regression, and it only finds which way the spins point. |m|, temperature and vortex count all score about zero.

But a straight-line fit has a blind spot here. Picture the code as a point on a circle. Which way it points is the angle, and |m| is how far out it is. A straight line can't measure distance from the center. So I switched to nonlinear probes.

Point at: the gray line up high (orientation), then the lines along the bottom (|m|, T and rho_v). Then the Cov = 0 line.

Know: orientation R² 0.70 to 0.90. PCA: correlation 0.009, mutual information 0.79 nats.

If you want to draw it: a circle of dots in the (z1, z2) plane. Distance from the center is |m|. Any straight line through it averages to zero.

---

## Slide 9: Nonlinear probes, global kept and local lost

Time: 1:00 (running 7:50)

One line: The code keeps the big picture (how lined up the spins are) and loses the small details, like vortices and energy.

Say:
So I trained four kinds of probes, from linear up to a small neural net. To stop a probe cheating by just knowing the temperature, I subtracted the average at each temperature first. The probe has to predict how this snapshot differs from a typical one at the same T.

The probes do work: they get a good chunk of |m| back. But they get basically nothing for vortex count or energy, in every model, even at 64 dimensions.

The pattern here is that |m| is about the whole lattice at once: how lined up the spins are overall. Energy and vortex count depend on the small details, what's happening in each little square. The code holds onto the big picture and drops the small details, and vortices are one of those details.

Point at: top panel (rho_v): every point under the dashed 0.05 line. Bottom panel (|m|): points well above it. The y-axes have different scales, so say that. The axis labels are small, so say what the six groups are: PCA, the autoencoder, then four beta values.

Know: dashed line = 0.05 cutoff, set before the results. |m| 0.17 to 0.38 for AE and beta-VAE (PCA up to 0.48). rho_v and energy below 0.04.

If asked whether the weak vortex trace is just energy: energy alone doesn't explain it. Given energy plus |m| plus the three longest-wavelength modes, the 4-dimensional code adds nothing about vortex count at L = 16 for beta up to 10. A little survives at L = 32 and in a few other rows (at most 0.017), and I don't call that vortex information. (Backup B1.)

---

## Slide 10: How much width do vortices need?

Time: 0:45 (running 8:35)

One line: Half the vortex density takes over a quarter of all the dimensions.

Say:
Reason one is width. PCA is handy here because one fit gives you every size of code at once, and with all the components it rebuilds perfectly, so the curve has to end at a slope of 1. To get a vortex slope of one half you need about 150 of 512 components at L = 16, and about 550 of 2048 at L = 32. That's 25 to 30 percent of everything. A 4-number code is under one percent. Vortices are small, sharp, local things, so they're spread across the whole spectrum instead of sitting in a few top directions.

Point at: the curve and where it crosses 0.5.

Know: 25 to 30% of full dimensionality to reach slope 0.5 (29% at L = 16, 27% at L = 32). 4 dims is 0.8% (L = 16) and 0.2% (L = 32).

---

## Slide 11: The loss function doesn't care about vortices

Time: 0:40 (running 9:55)

One line: Deleting the vortices costs less squared error than the models already make.

Say:
Reason two is the loss. Here's a test. I took real snapshots and smoothed them just enough to erase 86 percent of the vortices. Then I graded that smoothed copy the same way the models get graded. Its error is 0.25. The trained autoencoder's error is 0.45.

So a copy of the real snapshot with almost no vortices gets a better score than the model does. The loss barely notices the vortices are gone, so the model has very little pressure to keep them.

The table shows the same thing in every temperature range.

Point at: the bar chart. Red bar (delete vortices) shorter than the two gray model bars.

Know: 0.252 (delete 86% of vortices) vs 0.446 (AE) and 0.459 (PCA). These are per spin component, meaning per input number; per site they're doubled. By temperature at L = 32: 0.139 below, 0.214 near, 0.360 above, all under the models' error. Don't read the table as "free vortices cost more": below T_BKT there are almost no vortices, so that 0.139 is mostly spin waves.

---

## Slide 12: Widen the latent, where beta starts to matter

Time: 1:05 (running 11:00)

One line: With more width the vortices come back, and then the KL penalty lowers the vortex slope by 40%.

Say:
So if width is the problem, give it width. Slow down here too, this is the answer. I reran at L = 16 with 8, 16, 32 and 64 latent dimensions, and the vortices come back. The autoencoder's slope goes up 15 times from 4 to 64 and is still climbing.

And this is where my original question finally gets an answer. At 4 and 8 dimensions the beta-VAE and the autoencoder are the same. At 16 the beta-VAE is 7 percent lower, at 32 it's 17 percent lower, and at 64 it's 0.21 against 0.34.

So the answer is yes: compressing harder does throw vortices away. With the KL penalty, the vortex slope is 40 percent lower, which means it redraws a lot fewer of the real vortices than the same network without the penalty. It just only shows up once the code is big enough to hold vortices in the first place.

Short version: "With more width the vortices come back, and that's when the KL penalty starts costing them: a 40 percent lower slope at 64 dimensions."

Point at: the gap between the red AE line and the blue beta-VAE line opening up on the right.

Know: d = 64: AE 0.341, beta-VAE 0.206, PCA 0.271. AE passes PCA from d = 16 on. All of this is L = 16 and beta = 1, three seeds.

---

## Slide 13: Omitted, not misplaced

Time: 0:45 (running 11:45)

One line: The vortices that come back are in the right places. The KL penalty makes the decoder leave some out.

Say:
A slope only counts vortices. It can't tell a decoder that puts them in the right places from one that sprinkles the right number at random. So I matched them up: a drawn vortex counts if the original has one of the same sign within one square.

When these decoders draw a vortex, about 9 times out of 10 it's a real one, against about 1 in 3 by chance. What the beta-VAE loses is recall. It draws about half as many vortices as the autoencoder, at the same precision. So the KL penalty makes the decoder leave vortices out, not put them in the wrong place.

Point at: the original (10 defects), the AE panel (6 drawn, all matched), the beta-VAE panel (2 drawn, both matched).

Know: precision 0.915 (AE) and 0.939 (beta-VAE) vs chance 0.34 to 0.38. Recall 0.309 vs 0.168. Three numbers, three measurements: slope 40% lower, recall 46% lower, defects drawn 47% fewer. They don't have to match.

---

## Slide 14: Limits and next steps (moved to the backups on Dec 3; not presented)

Time: 0:40 (running 12:35)

One line: What I can't claim, and what I'd do next.

Say:
A few things I can't claim. The width sweep was still climbing at 64, and I only ran it at L = 16 with one beta. And none of the models found the transition itself. The error rises fastest near T = 1.08, where vortices multiply, not at T_BKT.

For the follow-up tests I wrote down the decision rules before running anything.

Next steps come straight from the results: rotate each snapshot so the code stops spending itself on direction, and add a loss term that cares about winding numbers.

Point at: the left column, then the right column.

Know: pooling artifact: PCA's per-dimension estimate went from 0.187 nats pooled to 0.020 inside each temperature (full-latent: 0.264 to 0.016). Rules committed before the runs (backup B2).

---

## Slide 15: Where this fits

Time: 0:35 (running 13:00)

One line: Course topics, what I had to learn, and where else the same problem shows up.

Say:
Where this fits. The ML side is all from class: PCA, autoencoders and VAEs, KL divergence, mutual information, the regression probes. What I had to learn was mostly the physics, BKT and finite-size scaling, plus the symmetry argument and the mutual information estimator.

And it's not just an XY thing. Compress any field with small defects using squared error and a small latent, and they get smoothed out. Same issue for vortices in superconducting films, dislocations in 2D melting, skyrmions in magnets, vortices in turbulence. If you do ML on any of those, check that the code is big enough and the loss actually cares about the defects.

Point at: each column as you name it.

---

## Slide 16: Takeaway

Time: 1:05 (running 14:05)

One line: Width decides first. The KL penalty then trims what a wide code keeps.

Say:
So, does beta-VAE compression keep the vortices? The width of the code decides first, and the KL penalty then trims what a wide code keeps.

Small code, 4 dimensions: every model drops the vortices, including the plain autoencoder and PCA.

Wide code, 64 dimensions: vortices come back, and the KL penalty lowers the vortex slope by 40 percent. The vortices it does draw are in the right places.

Why the small code loses them: it's too narrow, the squared-error loss doesn't care, and the few numbers it has go to how lined up the spins are overall, not the small details.

The bigger point: a model trained on squared error keeps whatever is biggest in the picture. Here the physics that matters is small in the picture, so it's the first thing to go. If you want a model to keep it, the loss has to care about it.

What I'd try next: rotate each snapshot so the code stops spending numbers on direction, and add a loss term that counts vortices.

I used Claude Code for the code and the drafts, and it's itemized in AI_USE.md. Thanks, happy to take questions.

Point at: the two big numbers, then the bottom row.

Know: the 40% is at L = 16, beta = 1. "Correctly placed" means the same sign within one square (chance is about 1 in 3). The slide's three reasons are width, the loss and what the code is spent on; collapse (slide 7) is the separate third way, and it only bites at large beta.

---

## Backup B1: Energy and large-scale controls

Use if someone asks "isn't the vortex signal just energy?"

Within one temperature, more vortices means more energy, so energy alone predicts the vortex residual at R² of about 0.45. The test is how much z adds on top of a set of controls C. Left of each arrow, C is energy. Right of the arrow, C is energy, |m| and the three longest-wavelength Fourier shells. At L = 16 the gain goes to zero for the AE and for the beta-VAE up to beta = 10. Something small survives at L = 32, at beta = 100, and in some of the wider codes (at most 0.017 for the AE and beta-VAE), and I committed beforehand to calling that "information beyond energy and the lowest modes," not vortex information.

## Backup B2: What was committed before the runs, and what changed

Use if someone asks how you avoided fitting the story to the results.

The probe rule (recovered means R² of at least 0.05 with the CI above zero) and both control rules were committed to git before each run. None of the three pre-registered outcomes matched exactly, and that's how it's reported. After review: "absent" became "not linearly decodable," the PCA "3 to 6 times more" claim was a pooling artifact, the bit budget shrank to 254 bits (beta-VAE only), and T_BKT got fit systematics (3.2 sigma became 1.2 sigma).

## Backup B3: No signature of the transition (in the main talk since Dec 3, after slide 13)

Time: 0:40 (running 12:25)

One line: No model finds the transition. The error rises fastest near T = 1.08.

Say:
One last result. Did any model find the transition on its own? No. This is each model's rebuild error against temperature. If a model had learned the transition, you'd expect something to happen at T_BKT, around 0.89. Nothing does. The error climbs fastest up near 1.08, which is where the vortices really start multiplying.

So the models notice when the snapshots get messy, and they miss the transition itself. That fits everything else: the transition is about vortex pairs coming apart, and at 4 dimensions the code doesn't hold vortices.

Point at: the steepest part of the curves near T = 1.08, then further left around 0.89, where the curves are smooth.

Know: L = 32, one curve per model and beta. T = 1.08 is also where the specific heat peaks.

## Backup B4: The eight T_BKT fit variants

The systematic is half the range of the variants with at least one degree of freedom, and it's applied downward only. With form A alone it would be 2.3 sigma.

## Backup B5: Pooling across temperature inflated the old MI numbers

The spread of the data changes with temperature, so pooling the residuals fakes a dependence. Inside each temperature bin, PCA's per-dimension estimate drops from 0.187 to 0.020 nats, and the full-latent estimate from 0.264 to 0.016.

## Backup B6: The beta-VAE's channel is 6.3 times too small (in the main talk since Dec 3, after slide 10)

Time: 0:40 (running 9:15)

One line: Just writing down where the vortices are takes about 6 times more bits than the beta-VAE's code carries.

Say:
Here's another way to see how much room vortices need. Take a snapshot with 36 defects on the 32 by 32 lattice. Just to write down where they are and which way each one winds, you need about 254 bits. The beta-VAE's code carries about 40 bits, and that's at the weakest penalty I ran. So it's about 6 times too small to store the vortex positions, before it stores anything else.

The autoencoder and PCA don't have a bit limit like this. For them it's the width from the last slide, and the loss, which is next.

Point at: the two big numbers, 254 against 40.

Know: 254 bits is for 36 defects among 1024 plaquettes, with signs. 40 bits is the beta = 0.01 latent (28 nats). 6.3 times is an upper bound, because paired vortices take fewer bits to describe.
