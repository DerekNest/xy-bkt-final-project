# Rehearsal guide

For the Dec 3 talk. Read sections 1 to 3 first. You need those to understand the talk. The rest is for practice.

- The script for each slide is in the deck's speaker notes. The same text is in `talk/speaker_notes.md`.
- Longer answers to likely questions are in `talk/qa_prep.md`.

---

## 1. The whole project in one minute

You took a physics system with a famous phase transition, compressed snapshots of it with neural networks, and checked whether the compressed version keeps the thing that drives the transition.

- **The system** is the 2D XY model: a grid of little arrows (spins) that can point any direction in a flat plane. Neighbors like to point the same way. At low temperature they mostly line up. At high temperature they're a mess.
- **The thing that matters** is vortices: spots where the arrows swirl all the way around once. The phase transition (BKT) happens when vortex pairs that were stuck together come apart.
- **The compression** is a beta-VAE: a network that squeezes each snapshot (2048 numbers at L = 32) into 4 numbers, then rebuilds the snapshot from those 4. Turning up "beta" makes the squeeze harsher.
- **The question:** does harsher compression throw away the vortices?
- **The answer:**
  - At 4 numbers, everything throws the vortices away. That includes a plain autoencoder with no beta at all, and PCA.
  - So beta isn't the reason at that size. There are three other reasons:
    - The code is way too small.
    - The loss function doesn't care about vortices.
    - Latent units can switch off.
  - Once you give the network 16 to 64 numbers, vortices come back. That's when beta starts to cost you: at 64 numbers, the beta-VAE keeps about 40% fewer vortices than the same network without beta.
  - And when it does drop vortices, it leaves them out. It doesn't put them in the wrong place.

If someone stops you in the hall and asks what your project is, say:

> "I checked whether VAEs keep the vortices in the XY model. They don't at small sizes, for reasons that have nothing to do with the VAE part, and once they're big enough the VAE penalty costs about 40 percent of them."

---

## 2. The ideas you need to actually get

You don't need the math for most of these. You need to be able to say each one in a sentence.

| idea | what to say |
|---|---|
| XY model | A grid of spins that point anywhere in a plane. Energy is lower when neighbors line up. |
| Vortex | Walk around one little square of the grid. If the arrows turn a full 360 degrees as you go, that's a vortex. If they turn the other way, it's an antivortex. |
| BKT transition | Below T_BKT (about 0.89), vortices only exist in tight vortex–antivortex pairs. Above it the pairs come apart and free vortices are everywhere. Kosterlitz and Thouless got a Nobel for this (2016). |
| Mermin–Wagner | In 2D, this kind of system can't truly line up at any nonzero temperature in an infinite system. So the usual "how lined up is it" order parameter is zero, and that's why the vortices are the real story. |
| \|m\| (magnetization) | How lined up the whole grid is, from 0 to 1. Should be zero for an infinite system, but on a 32×32 grid it's still big (around 0.66 at T = 0.9). Models love learning it because it's the biggest signal. |
| Helicity modulus | How stiff the spins are against a twist. It jumps at T_BKT. You only used it to check that the simulation data were right. |
| Wolff algorithm | The Monte Carlo method that made the data. It flips big clusters of spins at once, so it doesn't get stuck near the transition. |
| Autoencoder (AE) | Encoder squeezes the input down to a few numbers (the latent code, z). Decoder rebuilds the input from z. It's trained to make the rebuild match. |
| VAE / beta-VAE | An autoencoder plus a penalty (the KL term) that pushes the code toward random noise. Bigger beta means a bigger penalty, which means harsher compression. |
| KL divergence | A measure of how different two probability distributions are. Here it measures how far the code is from plain Gaussian noise. |
| Posterior collapse | When the KL penalty wins and a latent dimension stops carrying any information. |
| PCA | The linear version of compression: keep the top few directions of variation. It's the baseline. |
| Vortex slope | Your main score. Count vortices in the original and in the rebuild, then fit a line. Slope 1 means all kept. Slope 0 means all lost. |
| Probe | A small model trained to predict something (like vortex count) from the code z. If a probe can do it, the information is in the code. |
| R² | How much of the variation a prediction explains. 1 is perfect, 0 is no better than guessing the average. |
| Mutual information | How much knowing one thing tells you about another, in nats. Unlike correlation, it also catches nonlinear relationships. |

---

## 3. The story in six beats

This is the spine of the talk. If you forget a slide, remember which beat you're on.

1. **Setup (slides 1–5).** BKT is about vortices, not magnetization. Earlier ML papers ended up learning the magnetization. You test whether a beta-VAE does better. The data check out.
2. **Surprise (slide 6).** At 4 dimensions, nothing keeps vortices. That includes the plain autoencoder and PCA. So it isn't the VAE's fault.
3. **What is in the code? (slides 7–9).**
   - Collapse depends on lattice size in a simple way.
   - Linear probes are blind here because of symmetry.
   - Nonlinear probes show the code keeps the global stuff (|m|) and drops the local stuff (vortices, energy).
4. **Why? (slides 10–11).** Two reasons:
   - Too small: you'd need about 25% of all the dimensions to keep half the vortices.
   - The loss doesn't care: deleting vortices costs less error than the models already make.
5. **The real answer to the question (slides 12–13).**
   - Give it more room and the vortices come back.
   - Then the KL penalty costs 40% of them.
   - It drops them. It doesn't misplace them.
6. **Wrap-up (slides 14–16).** Limits, where else this applies, one-sentence takeaway, AI disclosure.

---

## 4. Slide by slide: the point, the number, the handoff

The handoff is the sentence that gets you to the next slide. Practicing these is what makes a talk sound smooth.

| # | the point in one line | the number to remember | handoff to the next slide |
|---|---|---|---|
| 1 | Does compressing harder throw away vortices? | 3 models, latent size 4 | "First, what's a vortex and why it matters." |
| 2 | BKT is driven by vortex pairs coming apart. | T_BKT ≈ 0.89 | "So what have people found when they throw ML at this?" |
| 3 | ML tends to learn \|m\|, which only exists because the lattice is finite. | \|m\| 0.78 → 0.66 | "Before any ML, I checked my data." |
| 4 | The simulation reproduces the known T_BKT. | 0.900 vs 0.893, 1.2σ | "Here's the setup." |
| 5 | Same network with and without KL, plus PCA. Two measurements. | 2048 numbers → 4 | "So, do vortices survive?" |
| 6 | No model keeps vortices at size 4, not even the AE. | slope ≤ 0.05 | "Three ways to lose vortices. First the quick one." |
| 7 | Collapse depends on beta/(2L²). | factor of 33 | "So what is in the code?" |
| 8 | Linear probes score zero by symmetry, even when the info is there. | r = 0.009, MI = 0.79 nats | "So I used nonlinear probes." |
| 9 | The code keeps global \|m\| and loses local vortices and energy. | \|m\| R² up to 0.38, vortices < 0.04 | "Why does it drop them? Reason one." |
| 10 | Vortices need a huge fraction of the dimensions. | 25–30% for half | "Reason two." |
| 11 | Deleting vortices costs less error than the models already make. | 0.25 vs 0.45 | "So what if we give it more room?" |
| 12 | More room brings vortices back, and then the KL costs 40% of them. | 0.21 vs 0.34 at 64 | "But are the ones it draws in the right place?" |
| 13 | Right place, about 90% of the time. The KL makes it leave them out. | precision ≈ 0.9 | "Some limits." |
| 14 | What isn't shown, what changed after review, next steps. | (none) | "Where this fits." |
| 15 | Course topics, what you learned, other physics. | (none) | "So, one sentence." |
| 16 | Takeaway: width first, KL trims; two numbers and three reasons. | (none) | "Happy to take questions." |

---

## 5. Questions you'll probably get

Short answers. The longer versions are in `talk/qa_prep.md`.

- **"Why is \|m\| nonzero if Mermin–Wagner says it's zero?"** That's only for an infinite system. On a finite lattice it goes to zero, but extremely slowly, like L to the minus one-eighth.
- **"Why didn't you use the helicity modulus per snapshot?"** It isn't defined for one snapshot. It's an average over many. I used it only to check the data.
- **"Why 4 latent dimensions?"** I picked a small code on purpose, to see what a tight squeeze keeps. Then I swept up to 64 to see when vortices come back.
- **"Did the models find the transition?"** No. Reconstruction error rises fastest around T = 1.08, where vortices multiply, not at T_BKT. That's backup B3.
- **"Isn't the vortex signal just energy?"** At L = 16, yes. Given energy and the large-scale modes, the code adds nothing. At L = 32 a tiny bit is left over, and I don't call it vortex information. That's backup B1.
- **"How would you fix it?"** Rotate each snapshot so the code doesn't waste space on direction, and add a loss term that penalizes getting the winding numbers wrong.
- **"What did the AI do?"** It wrote and ran the code and drafted the write-ups. I set the question, the physics and the stage plan, and reviewed each stage. It's all in AI_USE.md.
- **If you don't know:** "Good question, I didn't test that. My guess is ___, and the way to check would be ___." That's a perfectly good answer.

---

## 6. Rehearsal plan (Nov 28 to Dec 3)

| day | what to do | time |
|---|---|---|
| Fri Nov 28 | Read sections 1 to 3 of this guide. Click through the deck once without talking. | 30 min |
| Sat Nov 29 | Read the notes out loud for slides 1–8, slowly. Then do it again without looking at the "Say" text, just the slide. | 45 min |
| Sun Nov 30 | Same for slides 9–16. Then one full run with the notes open. Time it. | 1 hr |
| Mon Dec 1 | Two full runs, timed, with notes only as backup. Practice the handoffs in section 4. Have someone ask you 3 questions from section 5. | 1 hr |
| Tue Dec 2 | Two full runs standing up, out loud, with a clicker or arrow keys. Aim for 14:30 to 15:30. Optional: practice the slide 5 board sketch once. | 45 min |
| Wed Dec 3 | One run in the morning. Before class: open the deck, check the animation plays on slide 2, and turn on speaker notes. | 20 min |

**Timing checkpoints:** be on slide 5 by 3:30, slide 9 by 8:00, and slide 13 by 12:30. If you're late, use the "Short version" lines on slides 4, 7 and 12 (they save about 1:30).

**Tips that matter most:**
- Slow down on slides 6 and 12. Those are the two results people should remember.
- On slide 2, stop talking for a few seconds and let the animation play. Pointing at a vortex pair as it shows up is the best moment in the talk.
- You don't have to say every number. If a number is on the slide, point at it instead of reading it.
- The other groups did well with graphs, pointing and drawing. Every main result slide has a plot now. Point at each one when you talk about it.

---

## 7. What's new in this version of the deck

- **Slide 2 has an animation.** A 32×32 lattice heats from T = 0.6 to 1.4, with vortices circled as they show up. It plays in Google Slides and PowerPoint. In a PDF it shows only the first frame. Made by `talk/make_animation.py`.
- **Slide 11 is now a bar chart** instead of two numbers.
- **Slide 5's notes have an optional board sketch** of the bottleneck, like group 2's U-Net drawing.
- **Cut to 16 main slides, about 15 minutes.** The energy-control slide and the pre-registration slide moved to backup (B1, B2). Slide 14 now covers the review corrections in two sentences.
