"""Построение конечнего профиля и GIF-анимации последовательного решения."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from common import RESULTS_DIR

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="sequential")
    args = ap.parse_args()
    path = RESULTS_DIR / f"{args.file}.npz"
    z = np.load(path)
    x, y, times, frames = z["x"], z["y"], z["t"], z["u"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(frames[-1].T, origin="lower",
                   extent=[x[0], x[-1], y[0], y[-1]],
                   aspect="equal", cmap="viridis")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(f"Численное решение, t={times[-1]:.3f}")
    fig.colorbar(im, ax=ax, label="u(x, y, t)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"{args.file}_final.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(frames[0].T, origin="lower",
                   extent=[x[0], x[-1], y[0], y[-1]],
                   aspect="equal", cmap="viridis",
                   vmin=float(frames.min()), vmax=float(frames.max()))
    ax.set_xlabel("x"); ax.set_ylabel("y")
    title = ax.set_title(f"t={times[0]:.3f}")
    fig.colorbar(im, ax=ax, label="u(x, y, t)")
    def update(k):
        im.set_data(frames[k].T)
        title.set_text(f"Эволюция решения: t={times[k]:.3f}")
        return im, title
    animation = FuncAnimation(fig, update, frames=len(frames),
                              interval=100, blit=False)
    animation.save(RESULTS_DIR / f"{args.file}_animation.gif",
                   writer=PillowWriter(fps=10))
    plt.close(fig)
    print("Созданы PNG и GIF в папке results.")

if __name__ == "__main__":
    main()
