#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import haar
import matplotlib.pyplot as plt
import numpy as np
from _plot import save_fig, style_3d_axis
from mpl_toolkits.mplot3d import Axes3D


def plot_wavelet(
    size: int,
    out_path: Path,
    elev: float = 20.0,
    azim: float = -65.0,
) -> None:
    kernel = haar.wavelet_kernel(size)
    half = size // 2
    t = np.arange(-half, size - half, dtype=float)
    re = np.real(kernel)
    im = np.imag(kernel)
    lim = max(float(np.max(np.abs(re))), float(np.max(np.abs(im))), 1e-6) * 1.25

    fig = plt.figure(figsize=(4.2, 3.2))
    ax = cast(Axes3D, fig.add_subplot(111, projection="3d"))
    style_3d_axis(ax)
    ax.plot([t[0], t[-1]], [0.0, 0.0], [0.0, 0.0], color="#000000", lw=0.7, alpha=0.4)
    ax.plot(t, re, im, color="#1f2937", lw=1.8)
    ax.plot(t, re, np.full_like(t, -lim), color="#de600f", lw=1.1, alpha=0.75)
    ax.plot(t, np.full_like(t, lim), im, color="#339cd1", lw=1.1, alpha=0.75)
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
    p.add_argument("-w", "--size", type=int, default=16)
    p.add_argument("-o", "--out", type=Path, default=Path("plots/figure1/wavelet.svg"))
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--azim", type=float, default=-65.0)
    args = p.parse_args()
    plot_wavelet(args.size, args.out, elev=args.elev, azim=args.azim)


if __name__ == "__main__":
    main()
