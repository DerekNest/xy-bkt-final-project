"""Shared matplotlib style so that every figure in the report looks like it
came from the same project.

Imported by both ``validate_mc`` (Stage 1) and ``analyze`` (Stage 5).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

# Colour-blind-safe qualitative palette (Wong 2011, Nature Methods).  Lattice
# sizes are always drawn in this order so that L means the same colour in every
# figure of the report.
SIZE_COLORS = {8: "#0072B2", 16: "#D55E00", 24: "#009E73", 32: "#CC79A7"}
SIZE_MARKERS = {8: "o", 16: "s", 24: "^", 32: "D"}
REFERENCE_COLOR = "#444444"


def apply_style(config: dict) -> None:
    """Set the global rcParams from the ``figures`` block of config.yaml."""
    settings = config["figures"]
    matplotlib.rcParams.update({
        "figure.figsize": tuple(settings["figsize"]),
        "figure.dpi": 110,
        "savefig.dpi": settings["dpi"],
        "savefig.bbox": "tight",
        "font.size": settings["font_size"],
        "axes.labelsize": settings["font_size"],
        "axes.titlesize": settings["font_size"] + 1,
        "legend.fontsize": settings["font_size"] - 2,
        "xtick.labelsize": settings["font_size"] - 1,
        "ytick.labelsize": settings["font_size"] - 1,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.markersize": 4.5,
        "lines.linewidth": 1.4,
        "errorbar.capsize": 2.5,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",
    })


def size_style(size: int) -> dict:
    """Consistent colour/marker for one lattice size."""
    return {
        "color": SIZE_COLORS.get(size, "#555555"),
        "marker": SIZE_MARKERS.get(size, "o"),
        "label": f"$L={size}$",
    }


def mark_t_bkt(axis, t_bkt: float, label: bool = True) -> None:
    """Draw the reference T_BKT line used in every Stage 1 figure."""
    axis.axvline(t_bkt, color=REFERENCE_COLOR, linestyle=":", linewidth=1.2,
                 label=rf"$T_{{\rm BKT}}={t_bkt:.3f}$" if label else None)


def save(figure, path: str | Path, config: dict) -> Path:
    """Save a figure to ``path`` in the configured format and close it."""
    path = Path(path).with_suffix("." + config["figures"]["format"])
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path
