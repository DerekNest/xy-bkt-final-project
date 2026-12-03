"""Animated GIF for slide 11: one L = 32 snapshot smoothed for 10 steps.

  .venv/bin/python talk/make_animation_smoothing.py

Writes talk/slide_figures/s11_smoothing.gif. An illustration of the deletion
test: the same relax_to_zero_temperature steps as the analysis, on one
Metropolis snapshot at T = 1.05, with the defect count and the squared error
against the original (per spin component, the units the models train on).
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

L, T, STEPS = 32, 1.05, 10
OUT = Path(__file__).resolve().parent / "slide_figures"


def cost(a, b):
    sq = (np.cos(a) - np.cos(b)) ** 2 + (np.sin(a) - np.sin(b)) ** 2
    return float(sq.sum() / (2 * L * L))


def render(theta, step, n0, err):
    fig = plt.figure(figsize=(5.0, 5.7), dpi=70)
    ax = fig.add_axes([0.06, 0.13, 0.88, 0.77])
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
    n = int(np.abs(w).sum())
    label = "original" if step == 0 else f"smoothing step {step}"
    fig.text(0.06, 0.985, label, fontsize=17, weight="bold", va="top")
    fig.text(0.94, 0.985, f"{n} of {n0} defects", fontsize=15, ha="right", va="top")
    fig.text(0.06, 0.045, f"squared error vs original: {err:.2f}", fontsize=15, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB"), n


def main():
    xy.seed_numba_rng(11)
    neighbors = xy.make_neighbor_table(L)
    theta = xy.aligned_configuration(L, 0.4).reshape(-1).copy()
    xy.metropolis_run(theta, neighbors, T, 3000)
    original = theta.reshape(L, L).copy()
    n0 = int(np.abs(ob.vortex_field(original[None])[0]).sum())
    frames, counts, errs = [], [], []
    for k in range(STEPS + 1):
        relaxed = ob.relax_to_zero_temperature(original[None], k)[0] if k else original
        e = cost(original, relaxed)
        img, n = render(relaxed, k, n0, e)
        frames.append(img); counts.append(n); errs.append(e)
    pal = [f.quantize(colors=40, method=Image.Quantize.MEDIANCUT) for f in frames]
    durations = [2500] + [700] * (STEPS - 1) + [4000]
    pal[0].save(OUT / "s11_smoothing.gif", save_all=True, append_images=pal[1:],
                duration=durations, loop=0, optimize=True)
    print("defects", counts, "err", [round(x, 3) for x in errs],
          "size", (OUT / "s11_smoothing.gif").stat().st_size)
    frames[0].save(OUT / "_s11_first.png"); frames[-1].save(OUT / "_s11_last.png")


if __name__ == "__main__":
    main()
