# Stage 2 — Data pipeline

**What this stage produces:** the 256,000 Stage 1 configurations consolidated
into four memory-mappable arrays (one per lattice size), each configuration
carrying its four physics labels and a fixed train/val/test assignment that
every model in Stages 3–5 will share byte-for-byte.

No new physics here. The job is to make sure that when the β-VAE later looks
good or bad, it is not because of how the data was packaged.

---

## 1. The encoding: why (cos θ, sin θ) and not θ

Each configuration is handed to the networks as **two channels,
`(cos θ, sin θ)`, shape `(2, L, L)`**.

Feeding raw angles would be a mistake, and it is worth being able to say why in
one sentence: **θ and θ + 2π are the same physical state but are maximally far
apart numerically.** A reconstruction loss computed on raw angles would see a
huge error across the branch cut where there is no physical error at all, and
the network would waste capacity learning to avoid a discontinuity that only
exists in the representation.

The (cos, sin) pair fixes this. It is:

* **continuous** — two spins either side of ±π map to nearby points. The test
  `test_encoding_is_continuous_across_the_branch_cut` makes this concrete:
  angles at `π − 10⁻³` and `−π + 10⁻³` differ by more than 6 in raw angle but
  by less than 0.01 once encoded;
* **single-valued** — one point on the unit circle per physical state;
* **already bounded in [−1, 1]**, with cos² + sin² = 1 at every site, so **no
  normalisation layer or input scaling is applied**. Anything else would
  distort the geometry of the circle.

Decoding uses `atan2(sin, cos)`, which depends only on the *direction* of the
output vector. That matters in Stage 3, where the decoder emits two channels
normalised to unit length — the decode is insensitive to any residual magnitude
error.

**Verified, not assumed:** `test_encoding_preserves_the_physics` round-trips
real equilibrium configurations through encode→decode and confirms the energy
agrees to 10⁻⁵ and the vortex field is *bit-identical*.

### On-disk layout

Only `theta` is stored, as a memory-mappable `.npy` (`float32`); the two
channels are built on access. They are exactly recoverable from θ, so storing
both would double half a gigabyte for zero information. Memory-mapping rather
than loading means several training runs can share one copy through the OS page
cache instead of each holding its own 250 MB.

```
data/processed/L32_theta.npy     (64000, 32, 32) float32, memmapped
data/processed/L32_meta.npz      labels, split codes, chain index, provenance
```

## 2. Dataset sizes

| L | chains | configs | train | val | test | input shape | θ on disk |
|---|---|---|---|---|---|---|---|
| 8 | 32 | 64,000 | 44,800 | 9,600 | 9,600 | (2, 8, 8) | 15.6 MB |
| 16 | 32 | 64,000 | 44,800 | 9,600 | 9,600 | (2, 16, 16) | 62.5 MB |
| 24 | 32 | 64,000 | 44,800 | 9,600 | 9,600 | (2, 24, 24) | 140.6 MB |
| 32 | 32 | 64,000 | 44,800 | 9,600 | 9,600 | (2, 32, 32) | 250.0 MB |
| **all** | **128** | **256,000** | **179,200** | **38,400** | **38,400** | | **469 MB** |

Each configuration carries four labels: `temperature`, `energy_per_spin`,
`magnetization`, `vortex_density`. These are **the Stage 1 values, copied, not
recomputed** — so the physics labels and the network inputs are guaranteed to
describe the same array. A test checks the consolidated labels against the raw
chain files.

## 3. The split, and the leakage question nobody asks about

The split is **70/15/15, stratified by temperature, blocked in Markov time**,
derived from a single seed (`seeds.split = 7`).

### Stratification

Every (L, T) chain is split 70/15/15 *individually*, so all 32 temperatures
appear in all three splits in the same proportion. An unstratified random split
over the pooled data would leave some temperatures thinly represented in
validation, and the central analysis is *latent structure versus T* — a
temperature missing from the test set would be a hole right through the result.

Confirmed in the output: the mean temperature is 0.9663 in train, val and test,
identical to four decimals.

### Blocked, not random — and why that is a real decision

Stage 1 stored configurations **2τ_int apart**. That is enough to make them
*nearly* independent, but not exactly: for an exponentially decaying
autocorrelation, neighbours still share roughly **e⁻² ≈ 0.135** of their
correlation.

Measured lag-1 correlation of the energy within chains:

| L | 8 | 16 | 24 | 32 |
|---|---|---|---|---|
| lag-1 corr | 0.1363 | 0.1373 | 0.1358 | 0.1554 |

That is a satisfying result on its own — **the measured value lands almost
exactly on the predicted e⁻² = 0.135**, which is independent confirmation that
the Stage 1 τ estimates and the 2τ spacing are doing what the theory says.

But it means a *random* split would scatter train and test configurations
directly next to each other in Markov time, giving the test set a small free
peek at the training data. How small?

| | blocked (default) | random |
|---|---|---|
| adjacent pairs straddling a split | **64** (2 per chain) | ~29,745 |
| out of total adjacent pairs | 63,968 | 63,968 |
| fraction | **0.1%** | 46% |

Blocking cuts each chain into three contiguous stretches, so only the two block
boundaries can leak. With 64 straddling pairs out of 64,000, there are too few
even to *estimate* a cross-split correlation — which is exactly the point, and
the Stage 2 report says so rather than printing a meaningless number.

A `split_gap` option exists to discard configurations on either side of each
boundary and remove even those 64 pairs. It is set to 0 because 0.1% of pairs at
13% correlation is not worth discarding data for, but the knob is there and is
tested.

**Honest caveat:** blocking trades one risk for another. If a chain had any slow
drift, a blocked split would put the drift *between* the splits rather than
averaging over it. Stage 1 verified thermalisation with the energy traces
(`fig1`), and the label means below confirm no drift survived.

### Label means agree across splits

If the split shifted the physics, every later model comparison would be
meaningless. At L = 32:

| split | n | ⟨T⟩ | ⟨e⟩ | ⟨\|m\|⟩ | ⟨ρ_v⟩ |
|---|---|---|---|---|---|
| train | 44,800 | 0.9663 | −1.3289 | 0.5173 | 0.0351 |
| val | 9,600 | 0.9663 | −1.3283 | 0.5170 | 0.0352 |
| test | 9,600 | 0.9663 | −1.3286 | 0.5177 | 0.0352 |

Agreement is at the 0.05% level, far inside the statistical error. The other
three lattice sizes behave the same way.

### Reproducibility of the split

The RNG for each chain's split is keyed on `(split_seed, L, T)` — a hash, not a
sequential stream — so the assignment depends on nothing but that chain's
identity. The split is therefore identical for PCA, the AE and every β_KL and
seed in the sweep, which is what makes cross-model comparison legitimate. A
test asserts this is a pure function of the seed.

## 4. Sample configurations (`fig8_samples_L*.png`)

Four panels per lattice size, at T = 0.58, 0.88, 1.10, 1.40, with spins drawn
as unit arrows coloured by angle and every defect marked: **red circles for
w = +1, blue squares for w = −1**, drawn at the plaquette centre (offset half a
lattice spacing from the sites).

The colormap is `twilight`, which is **cyclic** — the colour at θ and θ + 2π
must be identical, and an ordinary colormap would put a visible seam through a
perfectly smooth field.

What the figure shows, which is the whole physical story of this project in one
image:

| T | L=32 | What you are looking at |
|---|---|---|
| 0.58 | 0 vortices | smooth, slowly varying field — the quasi-ordered phase |
| 0.88 | 4 pairs, ρ_v = 0.0078 | just below T_BKT: a handful of **tightly bound ± pairs** |
| 1.10 | 21 pairs, ρ_v = 0.0410 | pairs unbinding, defects spreading apart |
| 1.40 | 54 pairs, ρ_v = 0.1055 | free vortices everywhere — the disordered phase |

Note that **every panel has exactly as many vortices as antivortices.** That is
not a coincidence or a fitting choice — it is the zero-total-winding constraint
from Stage 1 showing up visually.

This is the structure the β-VAE will be asked to preserve. Panel 2 is the
interesting case: those bound pairs are a small, localised, low-amplitude
feature of an otherwise smooth field, which is exactly the kind of thing an
aggressively regularised autoencoder is likely to throw away.

## 5. Tests

```
$ .venv/bin/python -m pytest tests/ -q
100 passed
```

21 new tests in `tests/test_dataset.py`: encoding shapes and unit-norm,
encode/decode round trip, continuity across the branch cut, decode robustness
to non-unit vectors, physics preservation through the round trip, blocked and
random split sizes, split contiguity, gap behaviour, split reproducibility from
the seed, blocked-vs-random straddling counts, partition disjointness,
stratification, label/configuration consistency, labels matching the raw files,
idempotent rebuild, torch wrapper, and a calibration test for the leakage
diagnostic itself.

One of those caught a bad test rather than bad code: the first version of the
leakage calibration used `np.repeat(x, 2)`, which makes only every *other*
adjacent pair identical, so the correct answer was 0.52 and not the 0.9 I had
asserted. The test was wrong; it now uses a monotone ramp (correlation exactly
1) and an AR(1) series.

## 6. A note on the repo layout

`src/dataset.py` is not in the original project layout, which jumps from
`validate_mc.py` to `models.py`. The Stage 2 pipeline needed somewhere to live
and putting it in `models.py` would have mixed data handling with architecture.
Everything else follows the specified layout.

## 7. Disk usage so far

| | |
|---|---|
| `data/raw/` (128 chains) | 432 MB |
| `data/processed/` (4 consolidated arrays) | 470 MB |
| **total** | **~900 MB** |

Both are gitignored and regenerable from `config.yaml` plus the seeds:
`python -m src.simulate` then `python -m src.dataset --build`, about 30 seconds
total.
