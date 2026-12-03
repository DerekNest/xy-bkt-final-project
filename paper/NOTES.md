# Paper draft — notes

`main.tex` (REVTeX 4.2, PRE two-column) + `refs.bib` + `figures/`. Built from
`docs/results_summary.md`; every decimal in the text is checked against that
file, `docs/stage_6.md` and `results/stage6/tbkt_systematics.md` (0.80 and
1.50 are temperature-grid endpoints from `config.yaml`).

## Compile

`brew install tectonic`, then from `paper/`:

    tectonic main.tex          # fetches REVTeX on first run, writes main.pdf

Current build: 11 pages (13 figures), no errors, no overfull boxes, no undefined references.
Remaining warnings (all cosmetic):
- one mildly underfull line in the T_BKT paragraph (badness 2573);
- two underfull lines in the Hasenbusch bibliography entry (long title);
- "float is stuck / deferred float stuck during \clearpage": REVTeX pushes
  one float to the end of its queue; the PDF places every float correctly.

Overleaf also works (upload this folder, main file `main.tex`).

## Figures

`make_figures.py` regenerates all fourteen PNGs in `figures/` from the figure
functions in `src/` (nothing in `src/` is changed). It strips the figure-level
suptitle (and the axes title of the single-panel fig25) before saving, so the
text lives in the captions; panel titles "(a) ..." are kept. Everything comes
from cached results, trained models and test data; the full run takes about
25 s.

    .venv/bin/python paper/make_figures.py          # all
    .venv/bin/python paper/make_figures.py fig25    # one

Every PNG in `figures/` is used in `main.tex` (fig3 and fig6 share one float). Figures fig3, fig6, fig8, fig14, fig15, fig19, fig22 and fig23 were added on 2026-11-19 so the paper is mostly graphs.

## Changelog (editorial pass, 2026-11-11)

- Abstract: KL defined; |m| probe range corrected to 0.17–0.38 and tied to the
  autoencoder and β-VAE (0.48 was PCA); the L = 32 residual ΔR² ≤ 0.017 now
  says it is for the autoencoder and β-VAE (PCA's is +0.028).
- Introduction: BKT and PCA defined in the body; Beach et al. qualified to
  "given raw angles"; section roadmap added.
- Sec. II: "Four per-configuration observables" fixed to three; Hamiltonian
  punctuated; Υ and |m| paragraphs lead with their point; the T_BKT paragraph
  now says the combination rule was written into the code before the bootstrap
  but committed with the results (as in `results_summary.md` §0).
- Sec. III: acronyms defined (GELU spelled out, MLP, CI, KSG, dof); "effective
  β" renamed "effective β_KL"; the three pre-registered outcomes stated where
  the rules are introduced; KSG notation I(z; y | T) defined; American spelling
  ("neighboring").
- Sec. IV: |m| range 0.17–0.38 for AE and β-VAE; bit-budget caveat added
  (pair correlations make 6.3 an upper bound, as in `results_summary.md` §2.5);
  objective-indifference paragraph leads with its finding; small wording cuts.
- Captions rewritten to carry what the old figure titles said (seeds, marker
  and color legends, error-bar meaning, fit labels A/B/noL8 for Fig. 1, the
  symmetric error bar on the Fig. 1 diamond vs the asymmetric error in Eq. 3).
- Section titles with math wrapped in `\texorpdfstring` (hyperref warnings).
- Conclusion: "no vortex information is detected" (matches the docs' wording)
  and scoped to the AE and β-VAE at L = 16.

## Changelog (final review, 2026-11-16)

Checked against `results/latent_dim_sweep.json` and `results_summary.md`.

- Capacity: "a 4-dimensional latent is under 1% of what a linear code needs"
  was wrong. 0.8% and 0.2% are fractions of the full dimensionality (4/512,
  4/2048), and the text now says so. Abstract and conclusion now say "half the
  vortex density takes 25-30%", not "vortices need 25-30%".
- Width sweep: "no visible effect at d <= 16" was too strong. Per seed, the
  beta-VAE is 7% below the AE at d = 16 (0.105 vs 0.113, s.d. 0.001) and 17%
  below at d = 32. Also "the autoencoders overtake PCA from 16" holds for the
  AE only: the beta-VAE is below PCA at d = 32 and 64. The PCA-curve
  prediction is now stated with its d = 4 mismatch (0.020 vs 0.029).
- Introduction: "no order parameter" is now "no local order parameter", with
  quasi-long-range order and the helicity-modulus jump named.
- T_BKT: "every variant lies at or below 0.9001" is now the actual range
  (0.8892-0.9002).
- Methods: one sentence tying the loss to the ELBO and the KL term to an
  information bound (used later by the bit budget).
- Quench experiment: lattice size stated (L = 32) and a caveat on what the
  comparison does and does not show.
- Acknowledgments and a data-availability statement filled in; DRAFT removed.
- The same corrections were made in `docs/results_summary.md`, `talk/`.

## Changelog (review fixes, 2026-12-03)

Details in `AI_USE.md` (same date). Claim scope narrowed in the abstract,
Sec. IV B/E and the conclusion; "per site" is now "per spin component";
Tables III, IV and VI have CIs or seed s.d.; Table IV is now one row per
(L, model); Kosterlitz 1974 added. `docs/results_summary.md` still has the
older wording for the per-site label and the 0.187 to 0.016 MI pair.

## Still for Derek

- Read the XY sections of Hu et al. (2017) and Beach et al. (2018) yourself;
  the Discussion describes them from an automated full-text summary plus two
  verbatim quotes from Beach et al.
- Read the whole paper once for voice; you need to be able to explain every
  sentence (course AI rule). Check the acknowledgment wording.
- Fig. 2 (fig18) is seven panels in one row, so its panel headings are small.
