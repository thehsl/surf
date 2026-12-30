#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _plot import SPECIES_5, save_fig, style_axis

_SPECIES_COLORS: dict[str, str] = {code: color for _, code, _, _, color in SPECIES_5}

SURF_TRAIN_WALL_SEC: tuple[tuple[str, float | None, str], ...] = (
    ("At", 40 * 60 + 21.34, _SPECIES_COLORS["At"]),
    ("Os", 1 * 3600 + 6 * 60 + 44.0, _SPECIES_COLORS["Os"]),
    ("Ce", 32 * 60 + 29.23, _SPECIES_COLORS["Ce"]),
    ("Dm", 41 * 60 + 38.98, _SPECIES_COLORS["Dm"]),
    ("Hs", 16 * 3600 + 27 * 60 + 26.0, _SPECIES_COLORS["Hs"]),
)


def plot_training_time(
    out_path: Path,
    train_times: Sequence[tuple[str, float | None, str]] = SURF_TRAIN_WALL_SEC,
) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    x = np.arange(len(train_times))
    hours = [0.0 if sec is None else sec / 3600.0 for _, sec, _ in train_times]
    colors = [color for _, _, color in train_times]
    for xi, (sec, h, color) in enumerate(
        zip((s for _, s, _ in train_times), hours, colors, strict=True)
    ):
        if sec is None:
            continue
        ax.bar(
            xi,
            h,
            width=0.56,
            color=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
        )
    max_h = max(hours) if any(h > 0.0 for h in hours) else 1.0
    ax.set_xticks(x, [label for label, _, _ in train_times])
    ax.set_xlim(-0.6, len(train_times) - 0.4)
    ax.set(
        ylim=(0.0, max_h * 1.12),
        xlabel="Species",
        ylabel="Training wall time (h)",
    )
    ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/training_time.svg"))
    args = p.parse_args()
    plot_training_time(args.out)


if __name__ == "__main__":
    main()
