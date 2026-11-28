"""Animated GIF for slide 2: one L = 32 XY lattice heated through T_BKT.

  .venv/bin/python talk/make_animation.py

Writes talk/slide_figures/s02_heating.gif and s01_lattice.png (a still at
T = 1.05 for the title slide). The GIF is about 2.8 MB, kept small so the
deck stays under Drive's upload limit).  It's an illustration, not data: local
Metropolis sweeps while the temperature ramps up, so the lattice lags
equilibrium a bit.
Vortices are drawn the same way as fig8 (red circles +1, blue squares -1).
"""
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import observables as ob  # noqa: E402
from src import xy_model as xy  # noqa: E402

L = 32
T_START, T_END, T_BKT = 0.60, 1.40, 0.893
N_FRAMES, HOLD_FRAMES, SWEEPS_PER_FRAME = 64, 8, 60
OUT = Path(__file__).resolve().parent / "slide_figures"


def render(theta, temperature):
    fig = plt.figure(figsize=(5.0, 5.7), dpi=70)
    ax = fig.add_axes([0.06, 0.16, 0.88, 0.77])
    ax.imshow(theta, cmap="hsv", alpha=0.45, vmin=-np.pi, vmax=np.pi, origin="lower",
              interpolation="nearest", extent=(-0.5, L - 0.5, -0.5, L - 0.5))
    rows, cols = np.mgrid[0:L, 0:L]
    ax.quiver(cols, rows, np.cos(theta), np.sin(theta), pivot="mid",
              scale=40, width=0.004, headwidth=3, color="0.15")
    w = ob.vortex_field(theta[None])[0]
    plus, minus = np.argwhere(w > 0), np.argwhere(w < 0)
    ax.scatter(plus[:, 1] + 0.5, plus[:, 0] + 0.5, s=90, facecolors="none",
               edgecolors="#d62728", linewidths=2.0)
    ax.scatter(minus[:, 1] + 0.5, minus[:, 0] + 0.5, s=80, marker="s",
               facecolors="none", edgecolors="#1f5fd6", linewidths=2.0)
    ax.set_xlim(-0.5, L - 0.5); ax.set_ylim(-0.5, L - 0.5)
    ax.set_xticks([]); ax.set_yticks([])
    n_def = int(np.abs(w).sum())
    fig.text(0.06, 0.985, f"T = {temperature:.2f}", fontsize=17, weight="bold",
             va="top")
    fig.text(0.94, 0.985, f"{n_def} defects", fontsize=15, ha="right", va="top")
    # temperature bar with the T_BKT mark
    bar = fig.add_axes([0.08, 0.045, 0.84, 0.045])
    bar.set_xlim(T_START, T_END); bar.set_ylim(0, 1)
    bar.axvspan(T_START, temperature, color="#2E5E8C", alpha=0.85)
    bar.axvline(T_BKT, color="#d62728", lw=2)
    bar.text(T_BKT + 0.01, 0.5, "T_BKT", color="white" if temperature > T_BKT + 0.08 else "#d62728", ha="left", va="center",
             fontsize=11, transform=bar.transData)
    bar.set_yticks([]); bar.set_xticks([0.6, 0.8, 1.0, 1.2, 1.4])
    bar.tick_params(labelsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def still(theta, path):
    """Plain high-res lattice (no text) for the title slide."""
    fig = plt.figure(figsize=(4.0, 4.0), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(theta, cmap="hsv", alpha=0.45, vmin=-np.pi, vmax=np.pi, origin="lower",
              interpolation="nearest", extent=(-0.5, L - 0.5, -0.5, L - 0.5))
    rows, cols = np.mgrid[0:L, 0:L]
    ax.quiver(cols, rows, np.cos(theta), np.sin(theta), pivot="mid",
              scale=40, width=0.004, headwidth=3, color="0.15")
    w = ob.vortex_field(theta[None])[0]
    plus, minus = np.argwhere(w > 0), np.argwhere(w < 0)
    ax.scatter(plus[:, 1] + 0.5, plus[:, 0] + 0.5, s=110, facecolors="none",
               edgecolors="#d62728", linewidths=2.2)
    ax.scatter(minus[:, 1] + 0.5, minus[:, 0] + 0.5, s=95, marker="s",
               facecolors="none", edgecolors="#1f5fd6", linewidths=2.2)
    ax.set_xlim(-0.5, L - 0.5); ax.set_ylim(-0.5, L - 0.5)
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def main():
    xy.seed_numba_rng(7)
    neighbors = xy.make_neighbor_table(L)
    theta = xy.aligned_configuration(L, 0.4).reshape(-1).copy()
    xy.metropolis_run(theta, neighbors, T_START, 400)
    frames = []
    temps = np.linspace(T_START, T_END, N_FRAMES)
    for t in temps:
        xy.metropolis_run(theta, neighbors, float(t), SWEEPS_PER_FRAME)
        frames.append(render(theta.reshape(L, L), float(t)))
        if abs(t - 1.05) < (T_END - T_START) / (2 * (N_FRAMES - 1)):
            still(theta.reshape(L, L), OUT / "s01_lattice.png")
    for _ in range(HOLD_FRAMES):
        xy.metropolis_run(theta, neighbors, T_END, SWEEPS_PER_FRAME)
        frames.append(render(theta.reshape(L, L), T_END))
    pal = [f.quantize(colors=40, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [130] * N_FRAMES + [160] * (HOLD_FRAMES - 1) + [1500]
    pal[0].save(OUT / "s02_heating.gif", save_all=True, append_images=pal[1:],
                duration=durations, loop=0, optimize=True)
    print("frames", len(frames), "size", (OUT / "s02_heating.gif").stat().st_size)


if __name__ == "__main__":
    main()
