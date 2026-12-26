#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import save_fig
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BASE_COLORS: dict[str, str] = {
    "A": "#d5206d",
    "C": "#339cd1",
    "G": "#d3600f",
    "T": "#169243",
    "N": "#787d87",
}


def draw_genome_ribbon(
    ax: Axes3D,
    seq: str,
    sig: np.ndarray,
    x: np.ndarray,
    half_span: float,
    alpha_fill: float = 0.22,
) -> None:
    ax.set_facecolor("white")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane = cast(Any, axis).pane
        pane.fill = False
        pane.set_edgecolor("none")
    ax.plot(
        [-half_span, half_span], [0.0, 0.0], [0.0, 0.0], color="#000", lw=0.8, alpha=0.5
    )
    start = 0
    while start < len(seq):
        end = start + 1
        while end < len(seq) and seq[end] == seq[start]:
            end += 1
        color = BASE_COLORS.get(seq[start], BASE_COLORS["N"])
        val = sig[start]
        x0, x1 = float(x[start] - 0.5), float(x[end - 1] + 0.5)
        quad = [
            [
                (x0, 0.0, 0.0),
                (x1, 0.0, 0.0),
                (x1, float(val.real), float(val.imag)),
                (x0, float(val.real), float(val.imag)),
            ]
        ]
        ax.add_collection3d(
            Poly3DCollection(quad, facecolor=color, edgecolor="none", alpha=alpha_fill)
        )
        ax.plot(
            [x0, x1],
            [val.real, val.real],
            [val.imag, val.imag],
            color=color,
            lw=2.2,
            solid_capstyle="butt",
        )
        for xb in (x0, x1):
            ax.plot(
                [xb, xb],
                [0.0, val.real],
                [0.0, val.imag],
                color=color,
                lw=1.0,
                alpha=0.70,
            )
        for idx in range(start + 1, end):
            xb = float(x[idx] - 0.5)
            ax.plot(
                [xb, xb],
                [0.0, val.real],
                [0.0, val.imag],
                color=color,
                lw=0.7,
                ls=":",
                alpha=0.50,
            )
        start = end


def plot_genome_signal(
    seq: str,
    out_path: Path,
    mapping: wavelet_signal.ComplexMapping = "MK",
    elev: float = 20.0,
    azim: float = -65.0,
) -> None:
    clean, sig = wavelet_signal.map_signal(seq, mapping=mapping)
    n = len(clean)
    x = np.arange(n, dtype=float) - (n - 1) / 2.0
    half_span = n / 2.0
    fig = plt.figure(figsize=(6.4, 3.0))
    ax = fig.add_subplot(111, projection="3d")
    draw_genome_ribbon(ax, clean, sig, x, half_span)
    ax.set_xlim(-half_span, half_span)
    ax.set_ylim(-1.15, 1.15)
    ax.set_zlim(-1.15, 1.15)
    ax.set_box_aspect((2.6, 1.0, 1.0))
    ax.set_xticks([])
    ax.set_yticks([-1, 0, 1])
    ax.zaxis.set_ticks([-1, 0, 1])
    ax.set_ylabel("Re", labelpad=4)
    ax.set_zlabel("Im", labelpad=4)
    ax.view_init(elev=elev, azim=azim)
    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="ACGTACCGGTTAGCTA")
    p.add_argument("-o", "--out", type=Path, default=Path("plots/genome_signal.svg"))
    p.add_argument("--mapping", choices=("MK", "WS", "RY"), default="MK")
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--azim", type=float, default=-65.0)
    args = p.parse_args()
    plot_genome_signal(
        args.seq, args.out, mapping=args.mapping, elev=args.elev, azim=args.azim
    )


if __name__ == "__main__":
    main()
