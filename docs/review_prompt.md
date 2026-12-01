You're doing a final read-only review of my Physics 4080 final project before I present it on Dec 3: an APS-format paper and a 15-minute talk. Don't edit any file or the Google Slides deck. Report what you find, and I'll decide what to change.

**The project.** A β-VAE, a plain autoencoder and PCA are trained on Monte Carlo snapshots of the 2D XY model. The question is whether compressing harder (a larger KL weight β_KL) keeps or throws away the vortices behind the BKT transition. The repo is `~/Projects/4080_FinalProject/xy_bkt`.

**What to read**
- Paper: `paper/main.tex` and `paper/main.pdf` (REVTeX; build with `tectonic paper/main.tex` from `paper/`). Figures are in `paper/figures/`, references in `paper/refs.bib`, and the change log and open items in `paper/NOTES.md`.
- Talk: the Google Slides deck "Physics 4080 talk (Dec 3, WashU shield)", file id `1ecQFcilL5apfaQqKNhWyC3TUiiRuwndFoWEl5wLL7jM`. To look at the slides, export it as a PDF with the Google Drive connector, or read it with the Google Slides connector. Speaker notes are in `talk/speaker_notes.md`, rehearsal in `talk/rehearsal_guide.md` and likely questions in `talk/qa_prep.md`. `talk/build_deck.js` builds a local copy, but the Drive deck is the one I'm presenting.
- Source of truth for every number: `docs/results_summary.md`, `docs/stage_6.md` and `results/` (especially `results/stage6/*.md` and `results/latent_dim_sweep.json`).
- AI-use log: `AI_USE.md`.

**Course rules to check against**
- Undergrad paper: at least 3000 words, APS format. Going over is fine.
- Talk: 15–30 minutes for the class; I'm aiming for about 15.
- Code and data must be reproducible.
- Substantive AI use has to be disclosed, and I have to be able to explain everything I submit.

**What I want from you**
1. **Numbers.** Check every number in the paper, on the slides and in the speaker notes against `docs/results_summary.md` and `results/`. Flag anything that doesn't match or is rounded inconsistently.
2. **Consistency.** Do the paper, the slides and the notes make the same claims in the same words? Flag any claim stated more strongly in one place than the evidence supports. In particular: "absent" vs "weak trace", the scope of the L = 32 residual, the latent-width results, and the 40% vs 46% figures.
3. **Physics.** Is anything about BKT, Mermin–Wagner, the helicity modulus, finite-size scaling or vortices wrong or loosely worded?
4. **The paper as an APS paper.** Does the structure work? Are figures and captions clear? Is the abstract accurate? Are citations complete? Is there anything a physics grader would expect that's missing (for example, error bars, a limitations section, or a reproducibility statement)?
5. **The talk.** Does each slide's title state its point? Does the story flow from slide 1 to slide 16? Is anything overcrowded, unreadable from the back of a room, or likely to run long? Look hard at slide 16 (Takeaway), which I just rebuilt.
6. **What to add or cut.** Name at most five things that would most improve the grade or the talk, ranked, with a sentence on why each matters.
7. **Questions I might get.** List questions a professor might ask that `talk/qa_prep.md` doesn't cover yet.

**How to report.** Give one list per document (paper, slides, notes), most important first. For each item, give the file and line or slide number, what's wrong, and the fix you suggest. Mark each item as an **error** (wrong or contradicts the data), a **weakness** (correct but could mislead or confuse), or a **polish** item. If something checks out, say so briefly; don't pad the list.
