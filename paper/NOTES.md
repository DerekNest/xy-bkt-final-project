# Paper draft — notes

`main.tex` (REVTeX 4.2, PRE two-column) + `refs.bib` + `figures/`. Built from
`docs/results_summary.md` at commit a13497f; every decimal in the text was
checked against that file, `docs/stage_6.md` and `results/stage6/`.

**Compile.** LaTeX is not installed on this machine, so the draft has not been
compiled. Upload the `paper/` folder to Overleaf (main file `main.tex`), or
install MacTeX and run `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
Structure was checked mechanically (balanced braces and environments; every
`\ref`, `\cite` and figure file resolves).

**TODO before submission**
- Acknowledgments: instructor and others (placeholder in `main.tex`).
- Data/code availability statement (the repository is private).
- Figures carry their own titles from the analysis code; APS style usually
  puts that text in the caption only. Regenerate without suptitles if wanted.
- Expected length is roughly 7–9 two-column pages. Trim if there is a page
  limit; candidates are the bit-budget paragraph and Fig. 3 (collapse).
- Read the XY sections of Hu et al. (2017) and Beach et al. (2018) yourself;
  the Discussion describes them from an automated full-text summary plus two
  verbatim quotes from Beach et al.
