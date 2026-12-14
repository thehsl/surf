#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
import numpy as np
from haar import (
    build_haar_dwt_approx,
    build_haar_dwt_detail,
)
from mpl_toolkits.mplot3d import Axes3D


def build_step_curve(
    t_disc: np.ndarray, kernel: np.ndarray, half_span: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[float] = [-half_span]
    ys: list[float] = [0.0]
    zs: list[float] = [0.0]
    for k, kv in zip(t_disc, kernel, strict=True):
        x0 = float(k) - 0.5
        x1 = float(k) + 0.5
        re = float(kv.real)
        im = float(kv.imag)
        xs.extend([x0, x0, x1])
        ys.extend([ys[-1], re, re])
        zs.extend([zs[-1], im, im])
    xs.extend([xs[-1], half_span])
    ys.extend([0.0, 0.0])
    zs.extend([0.0, 0.0])
    return np.array(xs), np.array(ys), np.array(zs)


def plot_wavelets(
    half_widths: Sequence[float],
    output: Path,
    dpi: int,
    component: str = "detail",
) -> None:
    n = len(half_widths)
    fig = plt.figure(figsize=(10, 5.2 * n), facecolor="white")

    entries = []
    max_half_span = 0.0
    max_amp = 0.0
    for hw_raw in half_widths:
        hw = max(1, round(hw_raw))
        kernel = (
            build_haar_dwt_approx(hw)
            if component == "approx"
            else build_haar_dwt_detail(hw)
        )
        radius = len(kernel) // 2
        t_disc = np.arange(-radius, radius + 1, dtype=np.float64)
        half_span = max(4.0 * hw, 12.0)
        max_half_span = max(max_half_span, half_span)
        entries.append((hw, kernel, t_disc))

    for hw, kernel, t_disc in entries:
        in_view = np.abs(t_disc) <= max_half_span
        k_d = kernel[in_view]
        max_amp = max(
            max_amp,
            float(np.max(np.abs(k_d.real))),
            float(np.max(np.abs(k_d.imag))),
        )
    max_amp *= 1.05

    for idx, (hw, kernel, t_disc) in enumerate(entries, start=1):
        ax = fig.add_subplot(n, 1, idx, projection="3d")
        assert isinstance(ax, Axes3D)
        ax.set_facecolor("white")
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane = cast(Any, axis).pane
            pane.fill = False
            pane.set_edgecolor("none")

        in_view = np.abs(t_disc) <= max_half_span
        t_d = t_disc[in_view]
        k_d = kernel[in_view]
        sx, sy, sz = build_step_curve(t_d, k_d, max_half_span)

        ax.plot(
            [-max_half_span, max_half_span],
            [0.0, 0.0],
            [0.0, 0.0],
            color="#000000",
            lw=0.8,
            alpha=0.5,
        )
        ax.plot(
            sx,
            sy,
            sz,
            color="#339cd1",
            lw=1.8,
            label="1-bp piecewise φ(t)"
            if component == "approx"
            else "1-bp piecewise ψ(t)",
        )
        ax.plot(
            t_d,
            k_d.real,
            k_d.imag,
            color="#de600f",
            linestyle="none",
            marker="o",
            markersize=4.5,
            label="Discrete 1-bp kernel[d]",
        )

        ax.set_xlim(-max_half_span, max_half_span)
        ax.set_ylim(-max_amp, max_amp)
        ax.set_zlim(-max_amp, max_amp)
        ax.set_xlabel("Displacement (bp)")
        ax.set_ylabel("Re")
        ax.set_zlabel("Im")
        ax.set_box_aspect((2.4, 1.0, 1.0))
        ax.view_init(elev=22, azim=-73)
        ax.legend(loc="upper right", fontsize=8, frameon=False)

    fig.tight_layout()
    out_svg = output.with_suffix(".svg")
    out_png = output.with_suffix(".png")
    fig.savefig(out_svg, format="svg", facecolor="white")
    fig.savefig(out_png, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_svg}")
    print(f"wrote {out_png}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--periods",
        nargs="+",
        type=float,
        default=[2.0, 4.0],
    )
    parser.add_argument(
        "--component",
        choices=("detail", "approx"),
        default="detail",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("wavelet_p4_p8-haar-dwt.svg"),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plot_wavelets(
        args.periods,
        args.output,
        args.dpi,
        component=args.component,
    )


if __name__ == "__main__":
    main()
