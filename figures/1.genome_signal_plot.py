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


def plot_genome_signal(
    seq: str,
    out_path: Path,
    mapping: haar.ComplexMapping = "MK",
    elev: float = 20.0,
    azim: float = -65.0,
) -> None:
    clean, sig = haar.map_signal(seq, mapping=mapping)
    n = len(clean)
    x = np.arange(n, dtype=float) - (n - 1) / 2.0
    half_span = n / 2.0

    fig = plt.figure(figsize=(6.4, 3.0))
    ax = cast(Axes3D, fig.add_subplot(111, projection="3d"))
    draw_genome_ribbon(ax, clean, sig, x, half_span, alpha_fill=0.22)
    ax.set_xlim(-half_span, half_span)
    ax.set_ylim(-1.15, 1.15)
    ax.set_zlim(-1.15, 1.15)
    ax.set_box_aspect((2.6, 1.0, 1.0))
    ax.set_xticks([])
    ax.set_yticks([-1, 0, 1])
    ax.set_zticks([-1, 0, 1])
    ax.set_ylabel("Re", labelpad=4)
    ax.set_zlabel("Im", labelpad=4)
    ax.view_init(elev=elev, azim=azim)
    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seq", default="ACGTACCGGTTAGCTA")
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure1/genome_signal.svg")
    )
    p.add_argument("--mapping", choices=("MK", "WS", "RY"), default="MK")
    p.add_argument("--elev", type=float, default=20.0)
    p.add_argument("--azim", type=float, default=-65.0)
    args = p.parse_args()
    plot_genome_signal(
        args.seq, args.out, mapping=args.mapping, elev=args.elev, azim=args.azim
    )


if __name__ == "__main__":
    main()
