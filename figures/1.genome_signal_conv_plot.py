#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import cast

import haar
import matplotlib.pyplot as plt
import numpy as np
from _plot import draw_genome_ribbon, save_fig
from mpl_toolkits.mplot3d import Axes3D

WAVELET_COLOR = "#1f2937"


def build_step_curve(
    x_center: float, kernel: np.ndarray, half_span: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = len(kernel) // 2
    xs, ys, zs = [-half_span], [0.0], [0.0]
    for u in range(-radius, radius + 1):
        kv = kernel[radius - u]
        x0 = max(-half_span, x_center + u - 0.5)
        x1 = min(half_span, x_center + u + 0.5)
        if x1 <= x0:
            continue
        xs.extend([x0, x0, x1])
        ys.extend([ys[-1], float(kv.real), float(kv.real)])
        zs.extend([zs[-1], float(kv.imag), float(kv.imag)])
    xs.extend([xs[-1], half_span])
    ys.extend([0.0, 0.0])
    zs.extend([0.0, 0.0])
    return np.array(xs), np.array(ys), np.array(zs)


def plot_genome_signal_conv(
    seq: str,
    out_path: Path,
    half_width: int = 2,
    component: str = "detail",
    center_idx: int | None = None,
    elev: float = 20.0,
    azim: float = -65.0,
) -> None:
    res = haar.haar_convolve(seq, half_width, component=component, mapping=0)
    clean, sig, kernel, energy = res.seq, res.signal, res.kernel, res.energy
    n = len(clean)
    x = np.arange(n, dtype=float) - (n - 1) / 2.0
    half_span = n / 2.0
    c_idx = n // 2 if center_idx is None else max(0, min(n - 1, center_idx))

    fig = plt.figure(figsize=(6.8, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.18)
    ax3d = cast(Axes3D, fig.add_subplot(gs[0], projection="3d"))
    draw_genome_ribbon(ax3d, clean, sig, x, half_span)

    x_center = float(x[c_idx])
    radius = len(kernel) // 2
    sx, sy, sz = build_step_curve(x_center, kernel, half_span)
    ax3d.plot(sx, sy, sz, color=WAVELET_COLOR, lw=2.0, zorder=10)

    taps = [
        (
            float(x[i]),
            float(kernel[radius - (i - c_idx)].real),
            float(kernel[radius - (i - c_idx)].imag),
        )
        for i in range(n)
        if -radius <= i - c_idx <= radius
    ]
    if taps:
        tx, ty, tz = zip(*taps, strict=True)
        ax3d.plot(
            tx,
            ty,
            tz,
            color=WAVELET_COLOR,
            linestyle="none",
            marker="o",
            markersize=3.2,
            zorder=11,
        )
    kc = kernel[radius]
    ax3d.plot(
        [x_center],
        [float(kc.real)],
        [float(kc.imag)],
        color=WAVELET_COLOR,
        linestyle="none",
        marker="o",
        markersize=5.8,
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=12,
    )
    ax3d.set_xlim(-half_span, half_span)
    ax3d.set_ylim(-1.15, 1.15)
    ax3d.set_zlim(-1.15, 1.15)
    ax3d.set_box_aspect((2.6, 1.0, 1.0))
    ax3d.set_xticks([])
    ax3d.set_yticks([-1, 0, 1])
    ax3d.set_zticks([-1, 0, 1])
    ax3d.set_ylabel("Re", labelpad=4)
    ax3d.set_zlabel("Im", labelpad=4)
    ax3d.view_init(elev=elev, azim=azim)

    ax2d = fig.add_subplot(gs[1])
    ax2d.plot(x, energy, color=WAVELET_COLOR, lw=1.6)
    ax2d.fill_between(x, 0.0, energy, color=WAVELET_COLOR, alpha=0.14)
    ax2d.scatter([x_center], [energy[c_idx]], color="#d5206d", s=34, zorder=5)
    ax2d.axvline(x_center, color="#d5206d", lw=0.9, linestyle="--", alpha=0.7)
    ax2d.set_xlim(-half_span, half_span)
    ax2d.set_ylim(0.0, max(float(np.max(energy)) * 1.15, 0.25))
    ax2d.set_xticks(x)
    ax2d.set_xticklabels(list(clean), fontsize=8)
    ax2d.set_ylabel("Energy", fontsize=9)
    ax2d.spines["top"].set_visible(False)
    ax2d.spines["right"].set_visible(False)
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="ACGTACCGGTTAGCTA")
    p.add_argument("--half-width", type=int, default=2)
    p.add_argument("--component", choices=("detail", "approx"), default="detail")
    p.add_argument("--center", type=int, default=None)
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure1/genome_signal_conv.svg")
    )
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--azim", type=float, default=-65.0)
    args = p.parse_args()
    plot_genome_signal_conv(
        args.seq,
        args.out,
        half_width=args.half_width,
        component=args.component,
        center_idx=args.center,
        elev=args.elev,
        azim=args.azim,
    )


if __name__ == "__main__":
    main()
