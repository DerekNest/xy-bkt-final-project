# AI use disclosure log

Course policy requires disclosure of substantive AI use. This file records, per
stage, what was AI-generated, what was human-specified, and what was verified.

Tool: Claude Code (Anthropic), model Claude Opus 5, run locally in the Claude
desktop app. Working protocol: the project is built one stage at a time; each
stage stops for human review of its validation output before the next begins.

---

## Stage 0 — Repository setup (2026-10-20)

**Human-specified (Derek):** the research question; the full repo layout; the
list of required packages; the physics content of every later stage (Wolff
algorithm and its cluster-growth probability, the observable formulas including
the helicity-modulus expression, the validation checks, the model architectures
and the β_KL sweep values); all ground rules, including the
`temperature`/`beta_kl` naming convention and the stage-by-stage stop protocol.

**AI-generated in this stage:**
* Directory tree, `.gitignore`, `requirements.txt`, `README.md`.
* `config.yaml` — all parameter *values* not fixed by the project brief were
  chosen by the AI and are flagged for review: thermalisation length
  (4000 cluster updates), autocorrelation pilot length (20000), Sokal windowing
  constant (c = 5), the three-segment temperature grid, conv channel widths
  [32, 64, 128], training length (200 epochs), batch size (256), learning rate
  (1e-3), the 0.01-nat active-latent threshold, and the 70/15/15 split.
* `src/hardware.py` — device and toolchain detection.
* `src/config_io.py` — config loading and validation, hash-derived per-chain
  seeds, config/seed/git/device provenance stamped into every output file.
* `tests/test_config.py` — 11 tests covering config validity, grid density
  around T_BKT, seed determinism and independence, and npz round-tripping.
* Stub module docstrings for the Stage 1/3/5 files.
* This file and `docs/stage_0.md`.

**AI judgement calls made and reported, not hidden:**
* Chose Python 3.12 over the system's default 3.14, because `numba` has no
  3.14 wheels and Stage 1 depends on `numba`.
* Derived per-chain seeds from a hash of the chain label rather than a
  sequential stream, so the dataset is not sensitive to grid ordering.
* Store only `theta` on disk and derive the (cos, sin) encoding at load time:
  exactly equivalent, half the bytes.

**Verification by human:** the config was reviewed before Stage 1 began. Test
suite run output is recorded in `docs/stage_0.md`.

---

## Stage 1 — Monte Carlo simulation (2026-10-20)

**Human-specified (Derek):** the Hamiltonian; the choice of the Wolff cluster
algorithm and its three defining steps (random reflection vector, the bond
probability `p = 1 - exp(min(0, -(2/T)(r·s_i)(r·s_j)))`, reflect the cluster);
every observable formula including the helicity-modulus expression and the
plaquette-winding prescription; the four required unit tests; all five
validation checks and their qualitative expectations; the parameter ranges.

**AI-generated in this stage:**
* `src/xy_model.py` — numba-jitted Wolff update with caller-owned scratch
  buffers, neighbour table, angle wrapping, energy, and a local Metropolis
  reference sampler written specifically to cross-check Wolff.
* `src/observables.py` — all observables, FFT autocorrelation, Sokal automatic
  windowing, blocked jackknife.
* `src/simulate.py` — the per-chain pipeline (thermalise → pilot → measure τ →
  produce), the multiprocessing driver, and the runtime estimator.
* `src/validate_mc.py` — per-chain reduction, crossing finder, resampled
  crossing errors, weighted 1/ln²L extrapolation, six pass/fail checks, report.
* `src/plotting.py` — shared figure style.
* `tests/test_xy_model.py` (20), `tests/test_observables.py` (35),
  `tests/test_validation.py` (13).
* `docs/stage_1.md` and the seven figures in `figures/`.

**AI judgement calls made and reported, not hidden:**
* **Reformulated one of the required tests.** The brief asks that a hand-built
  single vortex give "exactly one plaquette with w = +1". On a torus the
  winding numbers must sum to zero, so that configuration cannot exist. Split
  into an interior-only single-vortex test plus a vortex–antivortex dipole test
  (which *is* legal on a torus and has exactly one +1 and one −1), plus a
  global "total winding is zero" invariant. Documented in `docs/stage_1.md` §3.
* Chose to grow the cluster with unreflected angles and reflect at the end,
  rather than reflect-as-you-go, because the brief specifies reflection as a
  final step and the two conventions need opposite exponent signs.
* Used the `(-pi, pi]` wrap form `pi - ((pi - d) mod 2pi)` to match the brief's
  stated interval exactly.
* Added the Metropolis reference sampler, which the brief did not ask for,
  because two independent samplers agreeing is the only strong check that the
  cluster bond probability is correct.
* Set the numerical pass/fail thresholds for the six validation checks.

**A bug found and fixed during development, recorded for honesty:** the first
plaquette traversal was clockwise rather than counterclockwise, which gave
every vortex the wrong sign. Caught by testing against the textbook field
`atan2(y − y0, x − x0)`, whose winding is known to be +1.

**Result requiring interpretation rather than acceptance:** the extrapolated
T_BKT = 0.9001 ± 0.0023 sits 0.8% above the literature 0.8929 — roughly 3σ in
terms of the *statistical* error alone. `docs/stage_1.md` §5 explains why the
statistical error is not the dominant uncertainty and what the defensible claim
actually is. This was not smoothed over or re-tuned.

---

## Stage 2 — Data pipeline (2026-10-20)

**Human-specified (Derek):** the two-channel `(cos θ, sin θ)` encoding of shape
`(2, L, L)`; storing e, |m|, ρ_v and T alongside each configuration; the
requirement of a fixed, seeded train/val/test split identical for every model;
showing dataset sizes and sample configurations with vortices marked.

**AI-generated in this stage:**
* `src/dataset.py` — consolidation of the 128 chains into per-L memory-mappable
  arrays, split assignment, the `XYDataset` reader and its torch wrapper,
  encode/decode, the leakage diagnostics, and the sample-configuration figure.
* `tests/test_dataset.py` (21 tests).
* `docs/stage_2.md`, `figures/fig8_samples_L*.png`.
* New `config.yaml` keys: `split_mode`, `split_gap`, `processed_subdir`.

**AI judgement calls made and reported, not hidden:**
* **Chose a blocked split over a random one**, and added the config switch plus
  the diagnostics to justify it. Stored configurations are 2τ apart and so
  still ~13.5% correlated; a random split would put ~46% of adjacent pairs on
  opposite sides of a split boundary, versus 0.1% for blocked. The trade-off
  (blocking is more exposed to slow drift) is stated in `docs/stage_2.md` §3.
* Stored only `theta` and derive the two channels on access, rather than
  writing the encoded array to disk.
* Memory-mapped rather than loaded the angle arrays.
* Added `src/dataset.py`, a module not in the specified repo layout, rather
  than putting pipeline code in `models.py`.
* Chose the cyclic `twilight` colormap for the sample figure, because a
  non-cyclic map puts a false seam through a smooth angle field.

**Measurement worth noting:** the measured lag-1 correlation between stored
configurations is 0.136–0.155 across the four lattice sizes, against the e⁻²
≈ 0.135 predicted for a 2τ spacing with an exponential autocorrelation. This
was not tuned for; it is independent confirmation that the Stage 1 τ estimates
are right.

**A test that was wrong, not the code:** the first version of the leakage
calibration test used `np.repeat(x, 2)` and asserted a correlation above 0.9.
`np.repeat` makes only every other adjacent pair identical, so 0.52 was the
correct answer. The test was rewritten to use a monotone ramp and an AR(1)
series; the diagnostic function itself was not changed.

---

## Stage 3 — Models (2026-10-20)

**Human-specified (Derek):** the three models and their roles; convolutional
encoder/decoder with circular padding for periodic boundaries; decoder output
normalised to unit vectors; Gaussian latent for the β-VAE; the exact loss form
(MSE summed over sites, averaged over batch, plus beta_kl × KL) and the
instruction to document that normalisation; latent_dim = 4, beta_kl ∈ {0.01,
0.1, 0.3, 1, 3, 10}, 3 seeds; Adam; architecture and epochs fixed across the
sweep; per-dimension KL logging to detect posterior collapse with a stated
threshold; training curves for one L before the full sweep.

**AI-generated in this stage:**
* `src/models.py` — `ConvEncoder`/`ConvDecoder`, `Autoencoder`, `BetaVAE`,
  `PCAModel`, spin normalisation (torch and numpy), `active_dimensions`,
  `participation_ratio`.
* `src/train.py` — training loop, evaluation, best-validation checkpointing,
  PCA fitting, job enumeration, cost estimation, and the Stage 3 figures.
* `tests/test_models.py` (47 tests).
* `docs/stage_3.md`, `figures/fig9_*`, `figures/fig10_*`.

**AI judgement calls made and reported, not hidden:**
* **Changed `epochs` from 200 to 50**, on the evidence of a 200-epoch probe
  showing the best validation at epoch 21 and monotonic degradation after. The
  original 200 was also an AI choice (Stage 0), so this corrects an earlier
  error rather than overriding a human decision. Kept at 50 rather than 25
  because the AE peaks at epoch 38.
* **Added best-validation checkpointing.** The epoch budget stays fixed and
  identical for every run, so this is a uniform selection rule and not early
  stopping; both best-epoch and final-epoch test metrics are recorded.
* **Added the participation ratio** as a threshold-free collapse measure,
  because the specified 0.01-nat threshold reports 4 active dimensions at
  every β_KL in the sweep and so carries no information. The specified metric
  is still reported alongside it.
* Two stride-2 convolutions plus one stride-1 (L/4 bottleneck) rather than
  three stride-2 stages, because the latter reaches a 1×1 feature map at L = 8
  where a 3×3 circular convolution is not expressible.
* `Upsample` + circular convolution in the decoder instead of
  `ConvTranspose2d`, which has no circular padding mode.
* Logged `effective_beta_kl = beta_kl / (2L²)`, since the summed-over-sites
  normalisation makes a fixed β_KL a 16× weaker regulariser at L = 32 than at
  L = 8.
* Removed per-batch GPU→CPU synchronisations from the training loop (~8%).

**A real bug the tests caught:** a 4-component PCA on near-zero-mean data
reconstructs near-zero vectors, where the `sqrt(x²+y²+1e-8)` normalisation
guard dominates and the output is not unit length. Fixed with a separate exact
numpy normaliser; the torch path keeps ε inside the sqrt because the gradient
at the origin must stay finite.

**A test that was wrong, not the code:** the first version asserted the torch
normaliser was exact for a 10⁻⁶-magnitude vector, which is incompatible with
bounding the gradient. Rewritten to assert the documented contract.

**A claim of mine that the measurement did not support:** I predicted that
removing the per-batch synchronisations would give a large speedup. It gave
about 8%. The benchmark had never included those calls, so it had been
understating the real loop — the fix was real but small, and the original
estimate was wrong for a different reason (the epoch count).

---

## Stage 4 — Full sweep (2026-10-20 to 2026-10-21)

**Human-specified (Derek):** run every (L, model, β_KL, seed) combination;
give the time estimate first; approval to extend the β_KL grid given the
Stage 3 evidence, with the cost stated in advance.

**AI-generated in this stage:** the sweep execution and verification, the
summary tables, `docs/stage_4.md`. No new source code.

**AI judgement calls:**
* Proposed extending the β_KL grid to 30, 100, 300 (+2.7 h) on the evidence
  that β_KL = 10 does not reach collapse. Derek approved before launch. The
  sweep confirmed this was necessary: at β_KL = 10, L=24 and L=32 still sit at
  participation ratio 3.43 and 3.67 of 4.
* Launched under `nohup caffeinate -i` so an idle laptop could not kill a
  9-hour run.

**Process failure, recorded:** the Stage 3 commit was pushed over a failing
test. `pytest` was piped to `tail`, which masked its exit status, so the `&&`
chain proceeded. The failure was benign (a Stage 0 test pinning the β_KL grid
at exactly 6 values, broken by the approved extension) and was fixed in the
following commit, but the check did not do its job and the pipeline was at
fault, not the test.

**Results that need caveats rather than celebration:** seed variance on the
participation ratio reaches ±0.47 at β_KL ≥ 100 against ±0.01–0.04 at low
β_KL; per-site reconstruction is non-monotonic between β_KL = 100 and 300 at
L=16; and at L=8, β_KL = 300 some seeds end with zero active latent
dimensions. All are documented in `docs/stage_4.md` §5 rather than smoothed.

---

## Stage 5 — Analysis (2026-10-21)

**Human-specified (Derek):** all seven analyses (latent vs T; Pearson *and*
mutual information against |m|, ρ_v and e; vortex preservation as the central
result; reconstruction error vs T; active dimensions vs β_KL; comparison with
PCA and AE; finite-size trends); publication-quality figures with labelled
axes, units and error bars over seeds; a results summary that states negative
results without overclaiming.

**AI-generated in this stage:** `src/analyze.py` (per-run analysis, caching,
nine figures, CLI), `tests/test_analyze.py` (21 tests), `docs/stage_5.md`,
`docs/results_summary.md`.

**AI judgement calls made and reported, not hidden:**
* **Added the within-temperature control** (`residualise_by_temperature`),
  which was not requested. ρ_v is a steep function of T, so any latent
  encoding temperature appears to encode vortex density. The control changed a
  conclusion: raw MI with ρ_v *rises* with β_KL (0.20 → 0.32 nats) and the raw
  Pearson spikes to 0.41 at β_KL = 100, but within fixed T these are 0.03–0.06
  and 0.054. Without it the report would have claimed compression improves the
  latent's grasp of vortex physics.
* **Added `fig18` and `fig19`**, neither in the plan. The summary statistics
  said reconstructions contain no vortices; that needed showing directly and
  explaining, not asserting from a table. `fig19` produced the central
  mechanistic finding — the code spends 70–91% of its decodable content on the
  O(2) orientation.
* Reported three vortex statistics rather than one, because slope alone cannot
  distinguish "preserved" from "right average, random placement".
* Used |Pearson r| rather than signed r (latent sign is arbitrary), and
  propagated NaN for collapsed dimensions rather than zero.
* Analysed the posterior mean rather than a sample, and the best-validation
  checkpoint rather than the final epoch.
* Subsampled mutual information to 5,000 configurations with a fixed seed.

**A bug the first run caught:** angles are float64 for the winding sum, but
MPS has no float64 and the analysis crashed immediately. Fixed at the device
boundary, with a regression test.

**Results deliberately not overclaimed:** the β_KL = 100 rise in decodable
|m|, T and ρ_v (R² ~0 → ~0.3) would make an attractive "compression forces the
model to keep the physics" story, but the seed spread is ±0.18 and it reverses
at β_KL = 300. It is recorded as suggestive only. Likewise the whole study
cannot separate "the KL penalty discards vortices" from "4 dimensions cannot
hold vortices", because latent_dim was held fixed by design; the evidence
points at the latter and `results_summary.md` §9 says so explicitly.

---

## Follow-up — external review and latent_dim sweep (2026-10-21)

**Source of the critique:** Derek relayed a detailed review from a separate
Claude conversation. Three of its points identified genuine errors or gaps in
the Stage 5 write-up. They were verified before being accepted, and all are
now corrected in `docs/results_summary.md` with the correction marked in the
text rather than silently rewritten.

**Accepted and verified:**
1. *The information budget was overcounted and over-applied.* 36 × log₂(1024)
   = 360 bits treats vortices as labelled; the unordered count is
   log₂C(1024,36) + log₂C(36,18) ≈ 254 bits, a 6.3× shortfall rather than 9×.
   More seriously, KL/ln2 bounds only the stochastic VAE channel — it says
   nothing about a deterministic AE or PCA, so the argument could never have
   explained their failure. Both corrected in §2.
2. *A vortex is not "a single flipped plaquette".* A bound pair is local and
   cheap; a free vortex distorts the phase field logarithmically. Measured:
   removing vortices costs 0.139 SSE/site below T_BKT and 0.360 above, a 2.6×
   difference. Corrected in §2c and §10.
3. *Slope measures density, not location.* `observables.match_vortices` now
   reports location-matched precision and recall, with a test constructing the
   exact failure mode (same vortex count, wrong positions).

**Acted on, and it changed the plan:**
4. *The PCA capacity curve is nearly free.* Fitting PCA once and truncating to
   each k gives the whole capacity curve in about a minute, anchored at slope
   1.0 at k = 2N. It showed vortices need ~25–30% of the full dimensionality,
   answering the capacity question that the 5.2-hour neural sweep was launched
   to probe. On that evidence Derek stopped the full sweep; it was relaunched
   at L = 16 only, since PCA already covers L = 32.
5. *Test MSE indifference directly.* A zero-temperature quench removes 86% of
   vortices for 0.252 SSE/site against the AE's own 0.446 — the objective
   literally prefers a vortex-free field. This replaces an inference-by-
   elimination with a measurement.

**Checked and found not to bite:** convergence at wider bottlenecks (best
epoch 21–26 at latent_dim 8 and 16, none near the 50-epoch budget) and
posterior collapse at larger nominal width (8/8 dimensions active at
β_KL = 1).

**Not yet done:** the rotation-canonicalisation experiment (train on
configurations rotated so the mean magnetisation points along x), which would
test the orientation-waste hypothesis directly. It needs training runs and was
deferred.

**A bug in my own probing, recorded:** a first hand-written check of the
capacity trend sliced the first 3000 configurations off the test split. The
splits are ordered by temperature, so that sampled only the coldest,
nearly vortex-free configurations and reported slope ≈ 0 for every model. The
error was caught by a sanity check on the subsample's mean ρ_v, and
`test_capacity_curve_samples_across_all_temperatures` now guards it.

**Latent-dimension sweep result (2026-10-21).** Run at L = 16 for latent_dim
8, 16, 32, 64 (48 min after the full 4-size sweep was stopped on the strength
of the PCA capacity curve). It resolved the main caveat in §9: capacity was
the binding constraint, the autoencoders overtake PCA only once latent_dim
reaches 16, and the β_KL effect appears only at latent_dim >= 32, where the
β-VAE retains 0.206 vortex slope against the AE's 0.341. The PCA capacity
curve had predicted 0.269 at k = 64 against a measured 0.271. Figure and
numbers generated by `analyze.figure_latent_dim_sweep`; narrative in
`docs/results_summary.md` §8b, written by the AI and subject to Derek's
review.

## Stage 6 — review follow-ups

**Part A (audit).** The AI read the code and stored results and answered the
five audit questions with quoted lines (`docs/stage_6.md`, Part A). Two of the
answers went against the existing write-up: the per-model MI number is a
per-dimension maximum, and fig19's linear R² is blind by symmetry. The AI also
found that the Stage 5 within-T residualisation used test-split means.

**Part B (nonlinear probes).** Derek's brief fixed the targets, probes, models
and the three outcome categories. The AI chose the operational thresholds:
"recovers" means seed-mean R² ≥ 0.05 with the 95% CI lower bound > 0. It also
chose the ridge and kNN grids, the fixed MLP architecture, the within-T block
bootstrap, and the energy-only ρ_v diagnostic. The AI wrote all of these into
`docs/stage_6.md` and committed them (1a55802) before any probe result was
computed. A pre-run check found that kNN fails at latent_dim 64, even on T
(R² ≈ −0.9 on val and test). The probe was not changed after this was seen.
The failure is reported in the results instead.

**Part C (KSG mutual information).** Derek specified the estimator, k values,
the within-T binning, the targets and the tests. The AI implemented it and
added four things. (1) A Gaussian calibration at n = 300 and d = 1–64. It
showed the estimator is uninterpretable above latent_dim 8, so the high-d flag
was extended from the brief's 32/64 down to 16. (2) A within-bin shuffle null.
(3) Tie-breaking jitter for the discrete ρ_v, with a test against an exact
discrete-target MI. (4) A 2×2 decomposition that reproduced the Stage 5
"PCA 0.172 vs AE 0.029" and traced it mostly to pooling residuals across
temperature, not to the per-dimension maximum the review had suspected. Two
test tolerances the AI had set were adjusted after the first run, and the
reasons are recorded in the test docstrings. The 4-D Gaussian test was moved
from MI ≈ 0.58 to ≈ 0.3 nats, the range the latents actually show, because
k = 10 underestimates by about 0.06 at the higher value. The artefact test
threshold went from 0.1 to 0.05 because the observed artefact was 0.077.

**Part D (location-matched vortices).** The AI ran the existing
`match_vortices` as specified and added a per-plaquette mask helper for the
figure. It also added two controls the brief did not ask for. (1) A shuffled
same-temperature chance baseline: at high T, a random original already
"matches" about 35% of reconstructed defects. (2) A one-to-one recall bound,
added after the AI noticed in the figure that 6 reconstructed defects
"recovered" 8 originals. The first version of that bound ignored the
matched-originals side and was corrected to the minimum of the two before
reporting. The figure example was picked by a fixed rule (median defect count
in the T = 1.10 bin) chosen before any reconstruction was viewed.

**Part E (T_BKT systematics).** Derek specified the fit forms, dropping L = 8,
and the bootstrap. The AI implemented them and added a second interpolation
method (local quadratic) as a third choice dimension, following the gap found
in the Part A audit. The AI wrote the rule for combining stat and sys into
`combine()` and its test before the run: Stage 1 choice as the centre, sys as
half the range over variants with ≥ 1 dof. The AI also reported the
sensitivity the rule hides: excluding the poorly constrained form B gives 2.3σ
instead of 1.2σ. The figure's y-range was clipped after the first render
because the zero-dof curve dominated the scale. No numbers changed.

**Part F (results_summary rewrite).** The AI rewrote `docs/results_summary.md`
after Derek approved Parts B–E. It checked the three citations through web
search and the APS abstract pages. PRE 95, 062122 and PRB 97, 045207 were
confirmed on the publisher pages. Hasenbusch's J. Phys. A 38, 5869 was
confirmed through arXiv and a library record, and the last page is left out
because those sources disagree. The ML papers are summarised from their
abstracts only, and the document states that. Every changed number was then
checked against `results/stage6/` and `results/`; three slips were corrected
before committing (a PCA probe range, the lower end of the pooled-T range, and
the β_KL range of Part B). The AI added a finite-size check of |m| from the
Stage 1 chains (ratio 0.846 vs 0.841) to support the order-parameter
paragraph. All prose remains subject to Derek's review.

**Part F revision (2026-10-27).** Derek forwarded two reviews of the rewrite.
The AI made the changes listed at the end of `docs/stage_6.md`. The prior-work
section was rewritten after the AI read the XY sections of Hu et al. and Beach
et al. through an automated web-fetch summary of the arXiv full texts. That
read found and corrected an earlier error (an XY autoencoder attributed to
Hu et al.). Because the summaries came through a fetch tool, Derek should
still read those sections himself before presenting.

**Part B2 (energy-controlled probe).** Suggested by a reviewer. The AI wrote
the decision rule and committed it before the run (38a86d3). While testing,
before the run, it found that kNN's ΔR² is biased downward when z is
uninformative, and recorded that (33a0c41). The verdict was "yes" for all 24
rows. The AI then flagged that the rule's label overreads what ΔR² measures:
the gain is MLP-only, has a suppressor signature, and is partly reproduced by
|m| alone. It ran one exploratory check (the true |m| in place of z), labelled
as post hoc, instead of re-labelling the pre-registered result. The decisive
follow-up is proposed, not run. The AI also verified the Beach et al.
spin-count threshold against verbatim quotes from the paper (L > 32;
"over 1000 spins") and changed the T_BKT error to asymmetric (+0.0023/−0.0060).

**Part B3 (decisive conditioning test).** At Derek's request, the AI
conditioned the vortex probe on energy, |m| and the spin power spectrum at the
three lowest k-shells. The covariate set, shell count and decision rule were
committed before the run (06a775b), together with tests of the Fourier
features' invariances. The verdict was mixed (14 of 24 yes), and it is
reported in the pre-registered wording ("beyond energy and the three lowest
modes", not "vortex information"). The two candidate explanations for the
L = 32 residual are labelled untested.

**Paper draft (2026-10-27).** The AI drafted `paper/main.tex` (REVTeX) from
`docs/results_summary.md`. It also verified six classic references (Wolff;
Kosterlitz & Thouless; Nelson & Kosterlitz; Mermin & Wagner; Kraskov et al.;
Berezinskii) by web search. A script checked every decimal in the draft
against the verified documents, and checked the LaTeX structure. The draft
has not been compiled, because LaTeX is not installed. While checking figure
captions, the AI found a carried-over error: the summary said fig18 shows
"seven reconstructions (every β_KL)", but it shows six (four β_KL values).
That error is fixed in both files. The prose is a draft for Derek's revision.

**Talk start and paper revision (2026-11-11).** At Derek's request, two AI
subagents worked in parallel. One drafted `talk/` (a slide outline with
speaker notes, Q&A prep, and figure needs). The other revised `paper/main.tex`
(editorial and APS-conventions pass, figures regenerated without baked-in
titles by `paper/make_figures.py`, first compile with tectonic). The talk
agent flagged several doc problems. The main session checked each against
`results/` and fixed four of them:
* the β_KL = 100 row of the fig19 table in results_summary §2.1;
* the AE/β-VAE |m| range (0.17–0.38, not 0.48);
* the scope of the L = 32 residual (AE/β-VAE only);
* a rounding error in the T_BKT downward error (0.0059, not 0.0060).
It also made two figure fixes in `src/`: the asymmetric error bar in fig25,
and readable ticks in fig21(b). The talk speaker notes are written in Derek's
voice for him to revise; he must be able to explain all of it.

**Slide deck (2026-11-11).** At Derek's request, the AI built the Google Slides
deck from `talk/outline.md`. It cropped existing figures into
`talk/slide_figures/` (no new data), wrote `talk/build_deck.js` (pptxgenjs) to
produce `talk/bkt_vae_talk.pptx` with speaker notes, and uploaded it to
Derek's Google Drive, where it was converted to Google Slides. Every number on
the slides was checked against the verified docs. Visual QA used Google's own
PDF export of the converted deck; one glyph and the inconsistent bullets were
fixed and the deck re-uploaded. The AI also corrected the slide 15 speaker
note: the 0.05 threshold was chosen by the AI, not "approved" by Derek, and
the note now leaves the wording to him.

**Final review of paper and talk (2026-11-16).** At Derek's request, the AI
reviewed `paper/main.tex` against the stored results and revised it. It found
and fixed three overstated or wrong statements (the "under 1% of what a linear
code needs" figure, "no KL effect up to latent_dim 16", and "the autoencoders
overtake PCA", which holds for the AE only), tightened the physics wording in
the introduction, added the ELBO sentence and the quench caveat, and wrote the
acknowledgments and data-availability statement. The same corrections went
into `docs/results_summary.md`, `talk/outline.md`, `talk/qa_prep.md` and the
deck (slides 11, 13, 17 and the slide 15 note). Details in `paper/NOTES.md`.

**Takeaway slide (2026-12-01).** At Derek's request, the AI rebuilt slide 16 of
the Google Slides deck in place through the Google Slides connector: an answer
line, the two key numbers (slope <= 0.052 at 4 dims; -40% at 64 dims) and three
reasons, with the AI-use line restored as a footer. It updated the slide's
speaker notes, mirrored the same text in `talk/build_deck.js` and
`talk/speaker_notes.md`, and checked the rendered slide in Google's PDF export.
It also wrote `docs/review_prompt.md`, a prompt for a read-only review of the
paper and slides.

**Review and talk fixes (2026-12-01).** At Derek's request, the AI did a
read-only review of the paper, the Drive deck and the talk notes against
`results/`, and then, when asked, edited the deck and the speaker notes (the
paper was not changed). Deck, through the Google Slides connector: slide 2 now
says "no local order parameter" and "a continuous symmetry cannot break";
slide 6 gives the percentages and says its example is a low-defect one
(median 50); slide 7 names the curve colors; slide 10's title says "vortex
density" and 25-30%; slide 11 is relabeled "per component" (the code divides
by 2L^2), says "nearly vortex-free", and replaces the unsupported "free
vortices cost 2.6x more" footer with the upper-bound caveat; slide 12's title
says the slope is 40% lower; slides 14 and 18 no longer call the leftover
probe signal L = 32 only; slide 16 adds the scope (L = 16, beta_KL = 1) and
rewords two of the three reasons; slide 19's pooling numbers are like for like
(0.187 to 0.020). Underscore subscripts (T_BKT, beta_KL) were set as real
subscripts. `talk/speaker_notes.md` was rewritten to match (a one-line point
per slide, shorter closing slides, delivery tips taken from Derek's peer-review
notes on the other groups) and synced into the deck's notes panel;
`talk/build_deck.js` mirrors the text changes. The review's paper findings were applied on 2026-12-03 (next entry).

**Paper fixes from the review (2026-12-03).** At Derek's request, the AI
applied the review's findings to `paper/main.tex` and rebuilt `main.pdf`
(11 pages, no overfull boxes). Scope: the "no further information at L = 16"
claim is limited to d = 4 and beta_KL <= 10 in the abstract, results and
conclusion, with the passing L = 16 rows named; the "KL matters only from
d = 16" claim is limited to L = 16 and beta_KL = 1, and the L = 8 exception
in Table II is stated. Units: the quench and error numbers are labeled per
spin component (the code divides by 2L^2). The temperature-band reading
"cheap bound pairs, costly free vortices" is replaced by the upper-bound
caveat. Tables III, IV and VI now carry confidence intervals or seed s.d.
from `results/stage6/*.md`. The pooled-versus-binned MI pair is like for like
(0.264 to 0.016). The Fig. 4 caption says how the example was picked and that
it is the lowest-defect one at its temperature. One reference was added
(Kosterlitz 1974, checked against the DOI record) with a sentence deriving the
extrapolation form. `docs/results_summary.md` was not changed, so its
"per site" wording and "0.187 to 0.016" pair still differ from the paper.


**Reproduction instructions (2026-12-10).** At Derek's request, the AI added the
"Reproducing the results" section to `README.md` (commands for the tests, the
figures, the paper build, the Stage 5 and 6 analyses and retraining, each
checked against the scripts' own `--help`), and built zip archives of the
repository for submission. No results, code or paper text changed.

**Prose pass (2026-12-11).** At Derek's request, after he flagged a dense paragraph and
an outside read called the prose over-polished, the AI reworded about ten
sentences in `paper/main.tex` (the finite-size magnetization paragraph and
several short closing or "not X but Y" sentences) without changing any number
or claim, changed the affiliation to the university with no department, and
relabeled the Fig. 13 axis as "squared error per spin component" in
`src/analyze.py` so the caption no longer has to correct it. The AI-use
acknowledgment in the paper is unchanged.

**Second prose pass (2026-12-11).** After a second outside read, the AI shortened the
abstract by about a third (dropping the control-test and recall figures, which
remain in the results), removed the sentence about when the T_BKT error rule
was written together with its caveat, and simplified three captions and
sentences that repeated that rules were fixed in advance. No number changed.
