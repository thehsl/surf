#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from _plot import save_fig, style_3d_axis
from mpl_toolkits.mplot3d import Axes3D

import surf

COMPONENTS: tuple[tuple[str, str, str], ...] = (
    ("detail", "#de600f", "#339cd1"),
    ("approx", "#169243", "#d5206d"),
)


def plot_wavelets(
    half_width: int,
    out_path: Path,
    elev: float = 20.0,
    azim: float = -65.0,
) -> None:
    fig = plt.figure(figsize=(8.4, 3.2))
    for idx, (comp, c_re, c_im) in enumerate(COMPONENTS, start=1):
        kernel = surf.haar_kernel(half_width, component=comp)
        r = len(kernel) // 2
        t = np.arange(-r, r + 1, dtype=float)
        re = np.real(kernel)
        im = np.imag(kernel)
        lim = max(float(np.max(np.abs(re))), float(np.max(np.abs(im))), 1e-6) * 1.25

        ax = cast(Axes3D, fig.add_subplot(1, 2, idx, projection="3d"))
        style_3d_axis(ax)
        ax.plot(
            [t[0], t[-1]], [0.0, 0.0], [0.0, 0.0], color="#000000", lw=0.7, alpha=0.4
        )
        ax.plot(t, re, im, color="#1f2937", lw=1.8)
        ax.plot(t, re, np.full_like(t, -lim), color=c_re, lw=1.1, alpha=0.75)
        ax.plot(t, np.full_like(t, lim), im, color=c_im, lw=1.1, alpha=0.75)
        ax.set_xlim(t[0] - 0.5, t[-1] + 0.5)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((2.2, 1.0, 1.0))
        ax.set_xlabel("t", labelpad=3)
        ax.set_ylabel("Re", labelpad=3)
        ax.set_zlabel("Im", labelpad=3)
        ax.tick_params(labelsize=7.5)
        ax.view_init(elev=elev, azim=azim)

    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--half-width", type=int, default=8)
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure1/haar_wavelets.svg")
    )
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--azim", type=float, default=-65.0)
    args = p.parse_args()
    plot_wavelets(args.half_width, args.out, elev=args.elev, azim=args.azim)


if __name__ == "__main__":
    main()
