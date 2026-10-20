# Stage 1 — Monte Carlo simulation of the 2D XY model

**What this stage produces:** 256,000 decorrelated equilibrium configurations
(4 lattice sizes × 32 temperatures × 2,000 configs), each labelled with its
energy, magnetisation and vortex density, plus the physics validation that says
the data is trustworthy.

Everything downstream — every claim about what the β-VAE keeps or discards —
rests on this stage being right. That is why it gets a Metropolis cross-check
and six numerical pass/fail criteria rather than a glance at a plot.

---

## 1. The model

$$H = -J\sum_{\langle ij\rangle}\cos(\theta_i - \theta_j)$$

on an $L\times L$ square lattice, periodic in both directions, $J=k_B=1$. Each
site carries a planar unit spin $\mathbf{s}_i=(\cos\theta_i,\sin\theta_i)$.
There are $N=L^2$ sites and $2N$ nearest-neighbour bonds.

The thing to be able to say in one sentence at the presentation: **this model
has no ordered phase at any $T>0$** (Mermin–Wagner — a continuous symmetry
cannot break in two dimensions), and yet it *does* have a phase transition. The
transition is topological. Below $T_{\rm BKT}$ vortices exist only as tightly
bound $\pm1$ pairs; above it the pairs unbind and free vortices proliferate.
That is the Berezinskii–Kosterlitz–Thouless transition, and the vortices are
precisely the structure we will later ask the β-VAE whether it keeps.

## 2. The sampler: Wolff single-cluster

### Why not Metropolis

Near a critical point, a local update has an autocorrelation time that grows
with the correlation length — critical slowing down. The transition region is
exactly where we need the best statistics, so a local sampler is the wrong
tool. A cluster algorithm flips a large correlated region in a single move and
largely defeats this.

### The derivation (this is the part to be ready to reproduce)

Pick a random unit vector $\mathbf{r}$ at angle $\phi$. Split each spin into
parts parallel and perpendicular to $\mathbf{r}$, writing
$a_i=\mathbf{s}_i\cdot\mathbf{r}=\cos(\theta_i-\phi)$. Then

$$\mathbf{s}_i\cdot\mathbf{s}_j = a_i a_j + (\text{perpendicular part}),$$

and the reflection $\mathbf{s}\to\mathbf{s}-2(\mathbf{s}\cdot\mathbf{r})\mathbf{r}$
flips the sign of $a_i$ while leaving the perpendicular part untouched. So as
far as the reflection is concerned, only the $-Ja_ia_j$ piece of each bond
matters. Writing $a_i=\varepsilon_i|a_i|$ with $\varepsilon_i={\rm sign}(a_i)=\pm1$,
that piece is

$$-J|a_i||a_j|\,\varepsilon_i\varepsilon_j,$$

which is **an Ising model in the variables $\varepsilon_i$** with a
bond-dependent but strictly *ferromagnetic* coupling $K_{ij}=J|a_i||a_j|\ge0$.
Applying the standard Wolff/Swendsen–Wang rule to that embedded Ising model, a
bond is activated with probability $1-e^{-2K_{ij}/T}$ when
$\varepsilon_i=\varepsilon_j$ and with probability 0 otherwise. Both cases
collapse into one expression:

$$p = 1-\exp\!\big[\min\big(0,\,-\tfrac{2J}{T}a_ia_j\big)\big],$$

because the argument is negative exactly when the embedded Ising signs agree.
The perpendicular components drop out of the probability entirely — that is why
the trick works for a continuous-spin model at all.

In angle form the reflection is $\theta' = \pi + 2\phi - \theta$.

### Two implementation details that are easy to get wrong

* **The cluster is grown with the *original*, unreflected angles and reflected
  only once it is complete.** The derivation above licenses growing in a fixed
  embedded Ising model. "Reflect as you go" implementations are also correct
  but need the *opposite sign* in the exponent; mixing the two conventions
  gives a perfectly well-behaved Markov chain that samples the wrong
  distribution.
* **Randomness inside the jitted kernels comes from numba's own generator
  state**, which is independent of `numpy.random`. Reproducing a chain means
  calling `seed_numba_rng`, not seeding a `Generator`.

The hot loop is `numba`-compiled and runs at 1.6 µs/update (L=8) to 11 µs/update
(L=32) near $T_{\rm BKT}$.

## 3. Observables

| Quantity | Formula | Note |
|---|---|---|
| Energy per spin | $e=-\frac{J}{N}\sum_{\langle ij\rangle}\cos\Delta\theta$ | $e=-2$ for the aligned state |
| Magnetisation | $\lvert m\rvert = \lvert\frac1N\sum_i \mathbf{s}_i\rvert$ | finite-size artefact; $\to0$ as $L\to\infty$ |
| Specific heat | $C=(\langle E^2\rangle-\langle E\rangle^2)/(NT^2)$ | $E$ is the **total** energy |
| Vortex density | $\rho_v=\frac1N\sum_{\rm plaq}\lvert w\rvert$ | $w$ = plaquette winding number |
| Helicity modulus | $\Upsilon_x=\frac{J}{N}\langle\sum_x\cos\Delta\theta\rangle-\frac{J^2}{NT}\langle(\sum_x\sin\Delta\theta)^2\rangle$ | averaged over $x$ and $y$ |

### The wrap is the whole game for vortices

For each plaquette we sum four angle differences around a counterclockwise
loop, **wrapping each difference into $(-\pi,\pi]$ before summing**, and then
$w={\rm round}(\text{sum}/2\pi)$.

Why the wrap matters: two spins at $+0.99\pi$ and $-0.99\pi$ differ by
$0.02\pi$ physically, but their raw difference is $1.98\pi$. Without wrapping,
the plaquette sum would register a full turn where there is none, manufacturing
vortices out of the branch cut. The code uses
`pi - ((pi - d) mod 2pi)` rather than the more familiar
`((d + pi) mod 2pi) - pi`, because the latter lands on $[-\pi,\pi)$ and this
project's convention is the half-open interval $(-\pi,\pi]$.

### A test from the brief that had to be reformulated — and why

The brief asks for a test that *"a hand-built single vortex gives exactly one
plaquette with $w=+1$"*. **On a torus that configuration does not exist.** The
plaquette phases telescope around a closed surface, so the winding numbers must
sum to zero over the whole lattice: vortices are only ever created in $\pm1$
pairs. Building $\theta={\rm atan2}(y-y_0,x-x_0)$ and measuring it confirmed
this immediately — the core plaquette carried $+1$ and three compensating
charges appeared on the plaquettes spanning the periodic seam.

So the check is split into two, which together are stronger than the original:

1. **Interior single vortex** — on the plaquettes away from the seam, the
   `atan2` field has exactly one $+1$ and nothing else (and the negated field
   exactly one $-1$). Tested at $L=8,12,16$.
2. **Vortex–antivortex dipole** — the smallest configuration carrying a vortex
   that is *legal* on a torus has exactly one $+1$ and exactly one $-1$ over
   the whole lattice, with no seam artefacts. Tested at $L=8,16,24$.

Plus a third that is the real workhorse: **total winding is zero for every
configuration**, checked on random states and on equilibrium states at
$T=0.4,0.9,1.4$. A wrong corner ordering in the plaquette traversal breaks this
immediately. (It caught exactly that during development: the first traversal
was clockwise, and every vortex came out with the wrong sign.)

## 4. Decorrelation

For each $(L,T)$ chain:

1. thermalise 4,000 cluster updates, recording a downsampled energy trace;
2. run a 20,000-update pilot, measuring $e$ and $|m|$ after **every** update;
3. estimate $\tau_{\rm int}$ for both by **Sokal automatic windowing** —
   $\tau_{\rm int}(W)=\tfrac12+\sum_{t=1}^{W}\rho(t)$, truncated at the first
   $W\ge 5\,\tau_{\rm int}(W)$. The truncation is essential, not cosmetic:
   $\rho(t)$ at large $t$ is pure noise of order $1/\sqrt{n}$, and summing it
   to $n$ would add a random walk of variance $\sim n$ to the estimate;
4. store configurations $\lceil 2\tau_{\rm int}\rceil$ updates apart, using the
   larger of the two $\tau$ estimates.

The windowing is validated against an **AR(1) process**, which has
$\rho(t)=\phi^t$ exactly and hence $\tau_{\rm int}=\tfrac12+\phi/(1-\phi)$ —
the only honest way to test the estimator is against a process whose answer is
known analytically.

### A result that looks alarming and is not

$\tau_{\rm int}$ measured in cluster updates **grows at high temperature**, from
$\approx10$ at $T_{\rm BKT}$ to $\approx200$ at $T=1.5$ for $L=32$. That is the
opposite of critical slowing down, and it is an artefact of the unit.

A Wolff cluster at $T=1.5$ occupies 0.8% of the lattice. One "update" therefore
barely moves anything, and you need $\sim N/|C|$ of them to touch every spin
once. Converting to lattice sweeps — multiplying $\tau$ by the cluster fraction
$\langle|C|\rangle/N$ — gives `fig7` right panel, where **all four lattice sizes
collapse onto one curve of 1–7 sweeps with no growth near $T_{\rm BKT}$**. That
collapse is the real statement: the Wolff algorithm has eliminated critical
slowing down, exactly as intended.

## 5. Validation results

All six checks pass. Each criterion was fixed from physics before the run, not
tuned afterwards.

| # | Check | Result | Verdict |
|---|---|---|---|
| 1 | Low-$T$ spin-wave limit $e\approx-2+T/2$ | max deviation 0.0345 for $T\le0.62$; residual$/T^2$ constant to 1.63× | **PASS** |
| 2 | $\Upsilon$ crossing extrapolates to $T_{\rm BKT}$ | $0.9001\pm0.0023$ vs literature $0.8929$ | **PASS** |
| 2b | $T^*(L)$ drifts down with $L$ | 0.9614 → 0.9353 → 0.9263 → 0.9222 | **PASS** |
| 3 | Vortex-density onset | $\rho_v<0.0032$ below $T=0.80$; ×16 rise from 0.80 to 1.10 | **PASS** |
| 4 | Specific heat: broad finite peak above $T_{\rm BKT}$ | peaks at $T\approx1.08$–1.15; height grows only 1.13× from $L=8$ to 32 | **PASS** |
| 5 | Autocorrelation resolved | 0 chains hit the $\tau$ cap; worst $\tau$ = 6.7 sweeps | **PASS** |

### Check 1 — the spin-wave limit

At low $T$ the harmonic expansion gives $H\approx-2N+\frac12\sum_{\langle ij\rangle}(\Delta\theta)^2$,
and equipartition assigns $T/2$ to each of the $N-1$ non-uniform quadratic
modes, so $e\approx-2+T/2$.

The measured deviation is **positive and $\propto T^2$** (`fig2`, right panel),
which is what the next order of the spin-wave expansion predicts. $L=8$ sits
visibly below the others because of the $(N-1)/N$ factor from the uniform mode
carrying no energy — a 1.6% effect at $N=64$ and negligible by $L=16$. This is
a passing check *with* an understood systematic, not a perfect one.

### Check 2 — the key check

Kosterlitz–Thouless theory predicts that $\Upsilon$ jumps discontinuously from
$2T_{\rm BKT}/\pi$ to zero at the transition (Nelson–Kosterlitz 1977, the
"universal jump"). On a finite lattice the jump is smeared into a smooth
crossing of the line $2T/\pi$, and the crossing point $T^*(L)$ estimates
$T_{\rm BKT}$ from above.

The crossings were located by linear interpolation on $g(T)=\Upsilon(T)-2T/\pi$,
with the uncertainty propagated by resampling each $\Upsilon$ point from its own
jackknife width and re-locating the crossing 2,000 times.

Fitting $T^*(L) = T_{\rm BKT} + a/\ln^2 L$ gives

$$T_{\rm BKT} = 0.9001 \pm 0.0023, \qquad a = 0.266,\qquad \chi^2/{\rm dof}=0.06.$$

**Be honest about this number.** The literature value is 0.8929, so the fit sits
$0.0072$ high — about $3\sigma$ in terms of the quoted *statistical* error. The
statistical error is not the dominant uncertainty here, for two reasons:

* The pure $1/\ln^2 L$ form is the leading term only. Higher-order logarithmic
  corrections are neglected, and with $L\le32$ they are not small — $\ln^2(32)/\ln^2(8)$
  is barely a factor of 2.4, so the lever arm on the extrapolation is short.
  Published high-precision determinations use lattices up to $L\sim2048$.
* $\chi^2/{\rm dof}=0.06$ on 2 degrees of freedom means the four points lie
  *closer* to the line than their error bars suggest. A fit this clean on four
  points is luck, not evidence of accuracy; it certainly does not license
  quoting $\pm0.0023$ as the total uncertainty.

The defensible claim is: **the crossings drift downward with $L$ in the manner
BKT theory predicts, and extrapolate to within 0.8% of the accepted
$T_{\rm BKT}$.** That is the right level of confidence for four lattice sizes.

### Check 4 — why a *finite* peak is the correct answer

The BKT transition shows **no divergence** in the specific heat. The transition
is driven by vortex unbinding and the free energy is non-analytic only in an
essential-singularity sense; what survives on a finite lattice is a broad bump
sitting slightly *above* $T_{\rm BKT}$, coming from the entropy of unbinding
rather than from criticality. The peak height grows by only 1.13× from $L=8$ to
$L=32$ — consistent with size-independence. A sharp peak growing with $L$ would
mean something was wrong.

## 6. How the sampler was actually verified

Three independent layers, in increasing order of strength:

1. **Unit tests on exact values** — aligned state $E=-2N$, checkerboard
   $E=+2N$, reflection preserves unit length and matches
   $\mathbf{s}-2(\mathbf{s}\cdot\mathbf{r})\mathbf{r}$ exactly, reflection is an
   involution, global rotation leaves $E$ and $|m|$ unchanged.
2. **Structural tests** — the reflected set is always a single connected
   component of the lattice graph; the neighbour table is symmetric and wraps;
   cluster fraction rises monotonically as $T$ falls (a sign error in the
   exponent inverts this).
3. **The cross-check that matters: Wolff vs Metropolis.** A local Metropolis
   sampler was written purely as a reference. It shares no code with the Wolff
   update and satisfies detailed balance by a completely different mechanism.
   At $T=0.6$ and $T=1.2$ the two agree on $\langle e\rangle$ and
   $\langle|m|\rangle$ to well within 4σ (measured: 0.5σ and 0.4σ). A wrong sign
   or a factor of 2 in the bond probability still produces a valid-looking
   Markov chain — it just samples the wrong distribution, and this is the test
   that would catch it.

## 7. Cost

| | |
|---|---|
| Chains | 128 (4 sizes × 32 temperatures) |
| Configurations | 256,000 |
| Dataset on disk | 432 MB (`float32` angles, compressed `.npz`) |
| Total CPU time | 2.9 min |
| **Wall clock, 8 processes** | **26 s** |

Far below the 30-minute threshold that requires asking first. Each chain is an
independent process; the `.npz` for each carries its own config, derived seed,
git commit and device, so any single chain can be regenerated without touching
the rest.

## 8. Tests

```
$ .venv/bin/python -m pytest tests/ -q
79 passed in 2.12s
```

20 for the lattice and sampler, 35 for the observables, 13 for the analysis
layer and the simulate→validate round trip, 11 carried over from Stage 0.

## 9. Known limitations, stated up front

* **$T_{\rm BKT}$ comes out 0.8% high**, for the finite-size reasons in §5. Not
  a bug; a limitation of four small lattices and a leading-order fit form.
* **$L\le32$.** Set by the ML stage, not the physics: the β-VAE sweep is
  72 training runs and the configurations must stay small enough to train many
  times over.
* **$\tau$ is estimated once per chain from a pilot**, then held fixed. If the
  pilot under-resolved $\tau$ the production spacing would be too short; the
  `converged` flag from the windowing is recorded per chain and no chain hit
  the cap.
* **The specific heat is the noisiest observable** (visible error bars in
  `fig6`), because it is a variance of a variance. It is not used downstream —
  it is a validation check only.
