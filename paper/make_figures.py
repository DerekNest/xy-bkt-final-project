"""Regenerate the paper's figures without their baked-in titles.

The analysis code in src/ gives every figure a suptitle (and fig25 a single
axes title) that describes it for the stage reports.  In an APS paper that
text belongs in the caption, so this script calls the same figure functions
but strips the figure-level title just before saving, and writes into
paper/figures/.  Panel titles such as "(a) ..." are kept, because the
captions refer to them.  Nothing under src/ is modified.

    .venv/bin/python paper/make_figures.py            # all figures
    .venv/bin/python paper/make_figures.py fig16 fig25

Every figure reads cached results (results/analysis, results/stage6) or the
trained models and test data already on disk; nothing is retrained.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import config_io, plotting  # noqa: E402

FIGURE_DIR = REPO / "paper" / "figures"
_original_save = plotting.save


def _save_without_title(figure, path, config):
    """Drop the suptitle (and the title of a single-axes figure), then save."""
    if getattr(figure, "_suptitle", None) is not None:
        figure._suptitle.remove()
        figure._suptitle = None
    if len(figure.axes) == 1:
        figure.axes[0].set_title("")
    return _original_save(figure, path, config)


plotting.save = _save_without_title


def fig16(config):
    from src import analyze
    records = analyze.load_cached(config)
    return analyze.figure_active_dimensions(records, config, FIGURE_DIR)


def fig18(config):
    from src import analyze
    records = analyze.load_cached(config)
    return analyze.figure_reconstruction_examples(records, config, FIGURE_DIR, 32)


def fig20(config):
    from src import analyze
    return analyze.figure_capacity_curve(config, FIGURE_DIR)


def fig21(config):
    from src import analyze
    path, _ = analyze.figure_latent_dim_sweep(config, FIGURE_DIR, size=16)
    return path


def fig22(config):
    from src import probes
    summary = json.loads((REPO / "results" / "stage6" / "probes_summary.json").read_text())
    return probes.figure_probes(summary, config, FIGURE_DIR, 32)


def fig24(config):
    from src import vortex_match
    return vortex_match.figure_matched_vortices(config, FIGURE_DIR)


def fig25(config):
    from src import tbkt_systematics
    result = json.loads((REPO / "results" / "stage6" / "tbkt_systematics.json").read_text())
    return tbkt_systematics.figure_extrapolation(result, result["summary"], config, FIGURE_DIR)


FIGURES = {"fig16": fig16, "fig18": fig18, "fig20": fig20, "fig21": fig21,
           "fig22": fig22, "fig24": fig24, "fig25": fig25}


def main(argv: list[str]) -> int:
    config = config_io.load_config(None)
    names = argv or list(FIGURES)
    for name in names:
        started = time.perf_counter()
        path = FIGURES[name](config)
        print(f"{name}: wrote {Path(path).relative_to(REPO)} "
              f"({time.perf_counter() - started:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
