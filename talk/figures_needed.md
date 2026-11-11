# Figures for the talk

Every figure listed was opened and checked against the docs. Paths are relative
to the repo root (`xy_bkt/`).

**Title-free versions are coming.** Another session is writing
`paper/make_figures.py`, which regenerates fig16, fig18, fig20, fig21, fig22
(L = 32), fig24 and fig25 into `paper/figures/` with the suptitles removed.
When that lands, use those versions on the slides, because the slide title
should carry the message. The notes below still apply to them (crops, panel
choices, label fixes).

## Per slide

| slide | figure | use | what needs changing for slides |
|---|---|---|---|
| 1 Question | `figures/fig8_samples_L32.png` | optional background, one panel | crop to the T = 1.10 panel |
| 2 BKT | `figures/fig8_samples_L32.png` | all four panels | Has a baked-in suptitle. The panel titles (T, ρ_v, counts) are fine. Arrows are small at slide size: consider a 2×2 layout or showing 3 panels (0.58, 0.88, 1.40). |
| 3 Prior work / trap | `figures/fig6_heat_magnetisation.png` | right panel only (\|m\| vs T) | Crop out the specific-heat panel. The dotted line is the *literature* T_BKT = 0.893, so label it that way on the slide. |
| 4 Monte Carlo | `figures/fig3_helicity_modulus.png` + `figures/stage6/fig25_tbkt_systematics.png` | side by side | **fig25 fixed (2026-11-11):** it now draws the asymmetric bar and its legend reads +0.0023 / −0.0059. The legend is still crowded; consider cropping it on the slide. |
| 5 Setup | none exists | optional schematic: input (cos θ, sin θ) → encoder → μ, σ → z → decoder → reconstruction, with the loss written underneath | New diagram, drawn by hand in the slide tool. No data. |
| 6 No vortices | `figures/fig18_reconstructions_L32.png` | main figure | Seven panels in a 4074×703 strip, so arrows are unreadable when projected. It has a baked-in suptitle. Options: (a) original + PCA + AE + β_KL = 1 only, larger; or (b) two rows. Whatever the layout, the caption must say **six** reconstructions if all are shown. |
| 7 Collapse | `figures/fig16_active_dimensions.png` | panels (b) and (c) | Has a suptitle, and three panels are too many. Panel (c)'s title is a question ("do the sizes collapse?"); replace it with the answer. |
| 8 Linear probe | `figures/fig19_latent_content_L32.png` | main figure | Two-line baked-in title. **Resolved (2026-11-11):** the RS §2.1 table was wrong and is now corrected to |m| 0.24 ± 0.13, T 0.25 ± 0.13 at β_KL = 100, which matches this figure. |m\| and T points sit near 0.24, while RS §2.1's table gives 0.38 ± 0.18 and 0.39 ± 0.18 (ρ_v matches at 0.30). The error bars also look smaller than ±0.18. Either the table or the figure uses a different aggregate. On the slide, quote only the orientation numbers (0.70, 0.84, 0.90) until this is resolved. A simple O(2) cartoon (points on a ring in the (z1, z2) plane, coloured by \|m\|, radius = \|m\|) would explain the Cov = 0 argument better than any data plot. It would be a new figure. It could be drawn by hand or made from cached PCA latents. |
| 9 Nonlinear probes | `figures/stage6/fig22_probes_L32.png` | top two panels (ρ_v, \|m\|) | Four stacked panels plus a two-line suptitle. Crop to the ρ_v and \|m\| rows. Note the y-scales differ (0.15 vs 1.0), so say so out loud or put them on one axis. Do **not** use `fig22_probes_L16_sweep.png` on a slide, because its x-axis labels overlap. |
| 10 Energy/global control | none exists | table on the slide | Optional new chart: paired bars B2 → B3 for AE, β-VAE 1, β-VAE 100 and PCA at L = 16 and 32 (numbers in RS §2.3). A table is fine. |
| 11 Capacity | `figures/fig20_capacity_curve.png` | panel (b) | Has a suptitle phrased as a question. Panel (b) alone carries the "25–30%" message. Consider adding a horizontal line at slope 0.5. |
| 12 Quench | none exists | table on the slide | Optional new bar chart: SSE per site, quench 10 steps (0.252) vs AE (0.446) vs PCA (0.459). Numbers in RS §2c. |
| 13 Width sweep | `figures/fig21_latent_dim_sweep_L16.png` | panel (b) | Has a suptitle. **Panel (b)'s x tick labels overlap** ("3×10¹4×10¹"). Regenerate with ticks at 4, 8, 16, 32, 64. |
| 14 Matching | `figures/stage6/fig24_matched_vortices_L16_ld64.png` | main figure | Long one-line baked-in title. Panel subtitles are dense but readable. The AE panel says "8/10 originals recovered" by reachability, while the one-to-one count is lower, so don't read that 8 out loud as recall. Readable at full slide width. |
| 15 Corrections | none | text only | — |
| 16 Limits | none (optional `figures/fig15_error_vs_temperature.png`) | backup | — |
| 17 Takeaway | none | text only | — |

## Backup slides

| backup | figure | notes |
|---|---|---|
| B1 No transition signature | `figures/fig15_error_vs_temperature.png`; `figures/stage6/fig23_ksg_per_temperature_L32.png` | fig15 has four panels and a nine-entry legend; for a slide, show only the L = 32 panel. fig23: the left (ρ_v) and middle (\|m\|) panels are enough. Both mark the literature T_BKT = 0.893. |
| B2 T_BKT variants | table from RS §0 | — |
| B3 KSG artefact | table from S6 Part C | — |
| B5 β_KL plateau | `figures/fig13_vortex_preservation.png` | Panel (c) shows the correlation plateau. In panel (c) the L = 8 curve stops at β_KL = 1. That is probably undefined correlations when reconstructions have no vortices at all, but it's unconfirmed, so don't explain it unless asked. |
| Prior work / vortex density | `figures/fig5_vortex_density.png` | Use if someone asks how ρ_v changes with T. The dotted line is the literature T_BKT. |

## Summary of what needs regenerating (not done here)

1. **fig25**: asymmetric error bar and legend entry, fewer legend entries.
   (Must fix. The figure contradicts the quoted error.)
2. **fig21 (b)**: fix the overlapping x tick labels. (Must fix for legibility.)
3. **fig18**: a 3–4 panel version, larger, for projection.
4. **fig19**: resolve the β_KL = 100 mismatch with RS §2.1 before showing it.
5. Suptitles removed from all slide figures. `paper/make_figures.py` already
   handles fig16, 18, 20, 21, 22, 24 and 25. fig3, fig6, fig8 and fig19 are
   not in it.
6. Optional new visuals: model schematic (slide 5), O(2) ring cartoon
   (slide 8), quench bar chart (slide 12), B2 → B3 bars (slide 10).
