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
from haar import LUT
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

DEFAULT_SEQUENCE = "CGAATGCTAGATCTACGTTGGGACGCTAGTCATAC"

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


def encode_sequence(seq: str) -> tuple[str, np.ndarray]:
    clean = seq.strip().upper()
    if not clean:
        raise ValueError("Sequence must be non-empty")
    invalid = set(clean) - set("ACGTN")
    if invalid:
        raise ValueError(f"Unsupported nucleotide characters: {sorted(invalid)}")
    codes = LUT[np.frombuffer(clean.encode("ascii"), np.uint8)]
    return clean, codes


def plot_genome_signal(
    sequence: str,
    output: Path,
    dpi: int,
) -> None:
    seq, codes = encode_sequence(sequence)
    sig = MAPPING_0[codes]
    n = len(seq)
    x = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    half_span = n / 2.0 + 0.5

    fig = plt.figure(figsize=(10, 5.2), facecolor="white")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    assert isinstance(ax, Axes3D)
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
            alpha=0.24,
        )
        ax.add_collection3d(poly)

        ax.plot(
            [x0, x1],
            [val.real, val.real],
            [val.imag, val.imag],
            color=color,
            lw=2.4,
            solid_capstyle="butt",
        )

        for xb in (x0, x1):
            ax.plot(
                [xb, xb],
                [0.0, val.real],
                [0.0, val.imag],
                color=color,
                lw=1.1,
                alpha=0.75,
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
                alpha=0.55,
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
        "-o",
        "--output",
        type=Path,
        default=Path("genome_signal.svg"),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plot_genome_signal(args.sequence, args.output, args.dpi)


if __name__ == "__main__":
    main()
