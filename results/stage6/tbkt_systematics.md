# Stage 6 Part E — systematic error on T_BKT

Block bootstrap: 2000 draws, 20 blocks per (L, T) chain resampled independently. Reference (Hasenbusch 2005): 0.8929.

## Crossing temperatures T*(L)

| L | linear | quadratic | difference |
|---|---|---|---|
| 8 | 0.9614 ± 0.0023 | 0.9616 ± 0.0022 | +0.0002 |
| 16 | 0.9353 ± 0.0017 | 0.9365 ± 0.0018 | +0.0013 |
| 24 | 0.9263 ± 0.0011 | 0.9258 ± 0.0014 | -0.0006 |
| 32 | 0.9222 ± 0.0022 | 0.9230 ± 0.0023 | +0.0008 |

## Fits

| variant | sizes | T_BKT | stat (bootstrap s.d.) | a | c | χ² / dof | c at bound (central / bootstrap) |
|---|---|---|---|---|---|---|---|
| A-linear | 8,16,24,32 | 0.9001 | 0.0023 | 0.266 | 0 (fixed) | 0.13 / 2 | — |
| A-quadratic | 8,16,24,32 | 0.9002 | 0.0024 | 0.268 | 0 (fixed) | 1.28 / 2 | — |
| A-noL8-linear | 16,24,32 | 0.8985 | 0.0055 | 0.282 | 0 (fixed) | 0.02 / 1 | — |
| A-noL8-quadratic | 16,24,32 | 0.8959 | 0.0062 | 0.309 | 0 (fixed) | 0.70 / 1 | — |
| B-linear | 8,16,24,32 | 0.8956 | 0.0762 | 0.375 | 0.31 | 0.04 / 1 | no / 1% |
| B-quadratic | 8,16,24,32 | 0.8892 | 0.0867 | 0.571 | 0.73 | 0.90 / 1 | no / 1% |
| B-noL8-linear | 16,24,32 | 0.9051 | 0.2307 | 0.134 | -0.66 | — / 0 (exact) | no / 62% |
| B-noL8-quadratic | 16,24,32 | 0.9130 | 0.1763 | 0.033 | -1.58 | — / 0 (exact) | yes / 71% |

## Result

T_BKT = 0.9001 ± 0.0023 (stat) ± 0.0055 (sys)

sys = half the range 0.8892–0.9002 over the variants with ≥ 1 dof (A-linear, A-quadratic, A-noL8-linear, A-noL8-quadratic, B-linear, B-quadratic).

Distance from 0.8929: +0.0072 = 1.2 σ (stat ⊕ sys); 3.2 σ on stat alone.

Including the zero-dof variants: sys = 0.0119, 0.6 σ.
