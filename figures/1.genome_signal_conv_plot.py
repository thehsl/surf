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
    LUT,
    build_haar_dwt_approx,
    build_haar_dwt_detail,
)
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

DEFAULT_SEQUENCE = "CGAATGCTAGATCTACGTTGGGACGCTAGTCATAC"
DEFAULT_PERIOD = 2.0
DEFAULT_POSITIONS: tuple[int, int] = (12, 24)

MAPPING_0 = np.array(
    [1.0j, -1.0j, -1.0, 1.0, 0.0j],
    dtype=np.complex128,
)

BASE_COLORS: dict[str, str] = {
    "A": "#d5206d",
    "C": "#339cd1",
    "G": "#d3600f",
    "T": "#169243",
    "N": "#787d87",
}

WAVELET_COLOR = "#1f2937"


def encode_sequence(seq: str) -> tuple[str, np.ndarray]:
    clean = seq.strip().upper()
    if not clean:
        raise ValueError("Sequence must be non-empty")
    invalid = set(clean) - set("ACGTN")
    if invalid:
        raise ValueError(f"Unsupported nucleotide characters: {sorted(invalid)}")
    codes = LUT[np.frombuffer(clean.encode("ascii"), np.uint8)]
    return clean, codes


def build_step_curve(
    x_center: float, kernel: np.ndarray, half_span: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radius = len(kernel) // 2
    xs: list[float] = [-half_span]
    ys: list[float] = [0.0]
    zs: list[float] = [0.0]
    for u in range(-radius, radius + 1):
        kv = kernel[radius - u]
        x0 = max(-half_span, x_center + u - 0.5)
        x1 = min(half_span, x_center + u + 0.5)
        if x1 <= x0:
            continue
        re = float(kv.real)
        im = float(kv.imag)
        xs.extend([x0, x0, x1])
        ys.extend([ys[-1], re, re])
        zs.extend([zs[-1], im, im])
    xs.extend([xs[-1], half_span])
    ys.extend([0.0, 0.0])
    zs.extend([0.0, 0.0])
    return np.array(xs), np.array(ys), np.array(zs)


def compute_convolution_energy(
    sig: np.ndarray, kernel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    radius = len(kernel) // 2
    conv = np.convolve(sig, kernel, mode="full")[radius : radius + len(sig)]
    re = np.real(conv)
    im = np.imag(conv)
    energy = (re * re + im * im).astype(np.float64)
    return conv, energy


def draw_genome_signal(
    ax: Axes3D,
    seq: str,
    sig: np.ndarray,
    x: np.ndarray,
    half_span: float,
) -> None:
    n = len(seq)
    ax.set_facecolor("white")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane = cast(Any, axis).pane
        pane.fill = False
        pane.set_edgecolor("none")

    ax.plot(
        [-half_span, half_span],
        [0.0, 0.0],
        [0.0, 0.0],
        color="#000000",
        lw=0.8,
        alpha=0.5,
    )

    runs: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = start + 1
        while end < n and seq[end] == seq[start]:
            end += 1
        runs.append((start, end))
        start = end

    for r_start, r_end in runs:
        base = seq[r_start]
        val = sig[r_start]
        color = BASE_COLORS.get(base, BASE_COLORS["N"])
        x0 = x[r_start] - 0.5
        x1 = x[r_end - 1] + 0.5

        quad = [
            [
                (x0, 0.0, 0.0),
                (x1, 0.0, 0.0),
                (x1, val.real, val.imag),
                (x0, val.real, val.imag),
            ]
        ]
        poly = Poly3DCollection(
            quad,
            facecolor=color,
            edgecolor="none",
            alpha=0.20,
        )
        ax.add_collection3d(poly)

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

        for idx in range(r_start + 1, r_end):
            xb = x[idx] - 0.5
            ax.plot(
                [xb, xb],
                [0.0, val.real],
                [0.0, val.imag],
                color=color,
                lw=0.7,
                linestyle=":",
                alpha=0.50,
            )


def draw_wavelet_overlay(
    ax: Axes3D,
    x: np.ndarray,
    half_span: float,
    center_idx: int,
    kernel: np.ndarray,
) -> None:
    x_center = float(x[center_idx])
    radius = len(kernel) // 2

    tap_x: list[float] = []
    tap_re: list[float] = []
    tap_im: list[float] = []
    for idx in range(len(x)):
        u = idx - center_idx
        if -radius <= u <= radius:
            kv = kernel[radius - u]
            tap_x.append(float(x[idx]))
            tap_re.append(float(kv.real))
            tap_im.append(float(kv.imag))

    sx, sy, sz = build_step_curve(x_center, kernel, half_span)
    ax.plot(
        sx,
        sy,
        sz,
        color=WAVELET_COLOR,
        lw=2.0,
        zorder=10,
    )
    ax.plot(
        tap_x,
        tap_re,
        tap_im,
        color=WAVELET_COLOR,
        linestyle="none",
        marker="o",
        markersize=3.2,
        zorder=11,
    )

    k_center = kernel[radius]
    ax.plot(
        [x_center],
        [float(k_center.real)],
        [float(k_center.imag)],
        color=WAVELET_COLOR,
        linestyle="none",
        marker="o",
        markersize=5.8,
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=12,
    )

    ax.set_xlim(-half_span, half_span)
    ax.set_ylim(-1.15, 1.15)
    ax.set_zlim(-1.15, 1.15)
    ax.set_xticks(x)
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.zaxis.set_ticks([-1.0, 0.0, 1.0])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.zaxis.set_ticklabels([])
    ax.set_box_aspect((2.4, 1.0, 1.0))
    ax.view_init(elev=22, azim=-73)


def plot_genome_signal_conv(
    sequence: str,
    period: float,
    positions: Sequence[int],
    output: Path,
    dpi: int,
    component: str = "detail",
) -> None:
    seq, codes = encode_sequence(sequence)
    n = len(seq)
    if len(positions) != 2:
        raise ValueError("Exactly 2 snapshot positions are required")
    indices = [pos - 1 for pos in positions]
    for pos, idx in zip(positions, indices, strict=True):
        if idx < 0 or idx >= n:
            raise ValueError(
                f"Position {pos} out of range for sequence of length {n} (1..{n})"
            )

    sig = MAPPING_0[codes]
    hw = max(1, round(period))
    kernel = (
        build_haar_dwt_approx(hw)[::-1]
        if component == "approx"
        else build_haar_dwt_detail(hw)[::-1]
    )
    conv, energy = compute_convolution_energy(sig, kernel)

    x = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    half_span = n / 2.0 + 0.5

    fig = plt.figure(figsize=(10, 5.2 * len(indices)), facecolor="white")

    for snapshot, (pos, center_idx) in enumerate(
        zip(positions, indices, strict=True), start=1
    ):
        ax3d = fig.add_subplot(len(indices), 1, snapshot, projection="3d")
        assert isinstance(ax3d, Axes3D)
        draw_genome_signal(ax3d, seq, sig, x, half_span)
        draw_wavelet_overlay(ax3d, x, half_span, center_idx, kernel)
        w = conv[center_idx]
        e = float(energy[center_idx])
        print(
            f"snapshot {snapshot} (pos {pos}, {seq[center_idx]}): "
            f"W = {w.real:+.6f}{w.imag:+.6f}j, |W|^2 = {e:.6f}"
        )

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
        "--sequence",
        type=str,
        default=DEFAULT_SEQUENCE,
    )
    parser.add_argument(
        "--period",
        type=float,
        default=DEFAULT_PERIOD,
    )
    parser.add_argument(
        "--component",
        choices=("detail", "approx"),
        default="detail",
    )
    parser.add_argument(
        "--positions",
        nargs=2,
        type=int,
        default=list(DEFAULT_POSITIONS),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("genome_signal_conv-haar-dwt.svg"),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plot_genome_signal_conv(
        args.sequence,
        args.period,
        args.positions,
        args.output,
        args.dpi,
        component=args.component,
    )


if __name__ == "__main__":
    main()
