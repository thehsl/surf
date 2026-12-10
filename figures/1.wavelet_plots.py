#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
import numpy as np
from cwt import MORLET_LIMIT, W0, build_haar_kernel, build_kernel
from mpl_toolkits.mplot3d import Axes3D


def continuous_morlet(t: np.ndarray, period: float, w0: float = W0) -> np.ndarray:
    dilation = period * w0 / (2.0 * math.pi)
    u = t / dilation
    squared = w0 * w0
    norm_squared = -math.expm1(-squared) + 2.0 * math.exp(-0.75 * squared) * math.expm1(
        -0.25 * squared
    )
    norm = 1.0 / math.sqrt(math.sqrt(math.pi) * norm_squared)
    correction = math.exp(-0.5 * squared)
    psi = norm * np.exp(-0.5 * u * u) * (np.exp(-1j * w0 * u) - correction)
    return np.where(np.abs(u) <= MORLET_LIMIT, psi / math.sqrt(dilation), 0.0 + 0.0j)


def continuous_haar(t: np.ndarray, half_width: int, kernel: np.ndarray) -> np.ndarray:
    h = float(half_width)
    re = np.where((t > -h) & (t < 0.0), 1.0, np.where((t > 0.0) & (t < h), -1.0, 0.0))
    eps = 0.25
    im = (1.0 / (2.0 * math.pi)) * np.log(
        ((t - h) ** 2 + eps * eps) * ((t + h) ** 2 + eps * eps) / ((t * t + eps * eps) ** 2)
    )
    psi = re + 1j * im
    norm_scale = float(np.max(np.abs(kernel.real))) / max(float(np.max(np.abs(re))), 1e-12)
    return psi * norm_scale


def plot_wavelets(
    periods: Sequence[float],
    w0: float,
    output: Path,
    dpi: int,
    wavelet: str = "morlet",
) -> None:
    n = len(periods)
    fig = plt.figure(figsize=(10, 5.2 * n), facecolor="white")

    entries = []
    max_half_span = 0.0
    max_amp = 0.0
    for period in periods:
        if wavelet == "haar":
            hw = int(round(period))
            kernel = build_haar_kernel(hw)
            radius = len(kernel) // 2
            t_disc = np.arange(-radius, radius + 1, dtype=np.float64)
            half_span = min(radius + 0.5, max(2.5 * hw, 12.0))
            max_half_span = max(max_half_span, half_span)
            entries.append((period, kernel, t_disc, float(hw)))
        else:
            kernel = build_kernel(period, w0)
            radius = len(kernel) // 2
            t_disc = np.arange(-radius, radius + 1, dtype=np.float64)
            dilation = period * w0 / (2.0 * math.pi)
            half_span = min(radius + 0.5, 4.5 * dilation)
            max_half_span = max(max_half_span, half_span)
            entries.append((period, kernel, t_disc, dilation))

    for _idx, (period, kernel, t_disc, scale) in enumerate(entries, start=1):
        t_cont = np.linspace(-max_half_span, max_half_span, 2000)
        psi_cont = (
            continuous_haar(t_cont, int(scale), kernel)
            if wavelet == "haar"
            else continuous_morlet(t_cont, period, w0)
        )
        in_view = np.abs(t_disc) <= max_half_span
        k_d = kernel[in_view]
        max_amp = max(
            max_amp,
            float(np.max(np.abs(psi_cont.real))),
            float(np.max(np.abs(psi_cont.imag))),
            float(np.max(np.abs(k_d.real))),
            float(np.max(np.abs(k_d.imag))),
        )
    max_amp *= 1.05

    for idx, (period, kernel, t_disc, scale) in enumerate(entries, start=1):
        ax = fig.add_subplot(n, 1, idx, projection="3d")
        assert isinstance(ax, Axes3D)
        ax.set_facecolor("white")
        ax.grid(False)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane = cast(Any, axis).pane
            pane.fill = False
            pane.set_edgecolor("none")

        t_cont = np.linspace(-max_half_span, max_half_span, 2000)
        psi_cont = (
            continuous_haar(t_cont, int(scale), kernel)
            if wavelet == "haar"
            else continuous_morlet(t_cont, period, w0)
        )

        in_view = np.abs(t_disc) <= max_half_span
        t_d = t_disc[in_view]
        k_d = kernel[in_view]

        ax.plot(
            [-max_half_span, max_half_span],
            [0.0, 0.0],
            [0.0, 0.0],
            color="#000000",
            lw=0.8,
            alpha=0.5,
        )
        ax.plot(
            t_cont,
            psi_cont.real,
            psi_cont.imag,
            color="#339cd1",
            lw=1.6,
            label="Continuous ψ(t)",
        )
        ax.plot(
            t_d,
            k_d.real,
            k_d.imag,
            color="#de600f",
            lw=1.2,
            marker="o",
            markersize=4,
            label="Discrete kernel[d]",
        )

        ax.set_xlim(-max_half_span, max_half_span)
        ax.set_ylim(-max_amp, max_amp)
        ax.set_zlim(-max_amp, max_amp)
        ax.set_xlabel("Displacement (bp)")
        ax.set_ylabel("Re")
        ax.set_zlabel("Im")
        ax.set_box_aspect((2.4, 1.0, 1.0))
        ax.view_init(elev=22, azim=-73)
        if wavelet == "haar":
            ax.set_title(
                f"Complex Haar Wavelet (half_width = {int(scale)} bp, taps = {len(kernel)})"
            )
        else:
            ax.set_title(
                f"Morlet Wavelet (period = {period:g} bp, w0 = {w0:g}, "
                f"dilation = {scale:.3f}, taps = {len(kernel)})"
            )
        ax.legend(loc="upper right", fontsize=8, frameon=False)

    fig.tight_layout()
    out_path = output.with_suffix(".svg") if output.suffix == "" else output
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--periods",
        nargs="+",
        type=float,
        default=[4.0, 8.0],
    )
    parser.add_argument(
        "--w0",
        type=float,
        default=W0,
    )
    parser.add_argument(
        "--wavelet",
        choices=("morlet", "haar"),
        default="morlet",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("wavelet_p4_p8.svg"),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plot_wavelets(args.periods, args.w0, args.output, args.dpi, wavelet=args.wavelet)


if __name__ == "__main__":
    main()
