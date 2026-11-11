# Paper draft — notes

`main.tex` (REVTeX 4.2, PRE two-column) + `refs.bib` + `figures/`. Built from
`docs/results_summary.md`; every decimal in the text is checked against that
file, `docs/stage_6.md` and `results/stage6/tbkt_systematics.md` (0.80 and
1.50 are temperature-grid endpoints from `config.yaml`).

## Compile

`brew install tectonic`, then from `paper/`:

    tectonic main.tex          # fetches REVTeX on first run, writes main.pdf

Current build: 8 pages, no errors, no overfull boxes, no undefined references.
Remaining warnings (all cosmetic):
- one mildly underfull line in the T_BKT paragraph (badness 2573);
- two underfull lines in the Hasenbusch bibliography entry (long title);
- "float is stuck / deferred float stuck during \clearpage": REVTeX pushes
  one float to the end of its queue; the PDF places every float correctly.

Overleaf also works (upload this folder, main file `main.tex`).

## Figures

`make_figures.py` regenerates all seven PNGs in `figures/` from the figure
functions in `src/` (nothing in `src/` is changed). It strips the figure-level
suptitle (and the axes title of the single-panel fig25) before saving, so the
text lives in the captions; panel titles "(a) ..." are kept. Everything comes
from cached results, trained models and test data; the full run takes about
25 s.

    .venv/bin/python paper/make_figures.py          # all
    .venv/bin/python paper/make_figures.py fig25    # one

`fig22_probes_L32.png` is regenerated but not used in `main.tex`.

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

## TODO before submission (needs Derek)

- Acknowledgments: thank the course instructor and anyone else (placeholder
  in `main.tex`).
- Data/code availability statement (the repository is private; placeholder
  in `main.tex`).
- Remove "--- DRAFT" from `\date` when final.
- Fig. 2 (fig18) is seven panels in one row, so its panel headings are small
  at full text width. Splitting it into two rows would need a change to
  `src/analyze.py` or a custom layout in `make_figures.py`.
- Read the XY sections of Hu et al. (2017) and Beach et al. (2018) yourself;
  the Discussion describes them from an automated full-text summary plus two
  verbatim quotes from Beach et al.
- Read the whole draft once for voice: it was edited for clarity, and you
  need to be able to explain every sentence (course AI rule).
