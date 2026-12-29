#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _benchmark import MODEL_STYLES, SURF_COLOR
from _plot import SPECIES_5, save_fig, style_axis

_SPECIES_COLORS: dict[str, str] = {code: color for _, code, _, _, color in SPECIES_5}

SURF_TRAIN_WALL_SEC: tuple[tuple[str, float, str], ...] = (
    ("At", 21 * 60 + 29.39, _SPECIES_COLORS["At"]),
    ("Os", 50 * 60 + 58.12, _SPECIES_COLORS["Os"]),
    ("Hs", 4 * 3600 + 27 * 60 + 18.0, _SPECIES_COLORS["Hs"]),
)

MODEL_PARAMS: tuple[tuple[str, int, str], ...] = (
    ("Surf", 4_258, SURF_COLOR),
    ("SMsplice*", 1_189_122, MODEL_STYLES["smsplice"][0]),
    ("SpliceAI 1", 5 * 698_787, MODEL_STYLES["spliceai1"][0]),
    ("OpenSpliceAI", 5 * 698_787, MODEL_STYLES["openspliceai"][0]),
    ("SpliceAI 2", 2 * 13_239_080, MODEL_STYLES["spliceai2"][0]),
    ("AlphaGenome", 450_000_000, MODEL_STYLES["alphagenome1"][0]),
)


def format_duration(seconds: float) -> str:
    if seconds >= 3600.0:
        return f"{seconds / 3600.0:.2f} h"
    return f"{seconds / 60.0:.1f} min"


def format_params(count: int) -> str:
    if count >= 1_000_000:
        val = count / 1_000_000.0
        return f"{val:.0f}M" if val >= 100 else (f"{val:.1f}M" if val >= 10 else f"{val:.2f}M")
    if count >= 1_000:
        return f"{count / 1_000.0:.2f}K"
    return str(count)


def plot_efficiency_benchmark(
    out_path: Path,
    train_times: Sequence[tuple[str, float, str]] = SURF_TRAIN_WALL_SEC,
    model_params: Sequence[tuple[str, int, str]] = MODEL_PARAMS,
) -> None:
    fig, (ax_tr, ax_pm) = plt.subplots(
        1,
        2,
        figsize=(7.6, 3.3),
        gridspec_kw={"width_ratios": [0.95, 1.55]},
    )

    x = np.arange(len(train_times))
    hours = [sec / 3600.0 for _, sec, _ in train_times]
    tr_colors = [color for _, _, color in train_times]
    bars_tr = ax_tr.bar(
        x,
        hours,
        width=0.56,
        color=tr_colors,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    max_h = max(hours) if hours else 1.0
    for bar, (_, sec, _) in zip(bars_tr, train_times, strict=True):
        h = bar.get_height()
        ax_tr.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_h * 0.03,
            format_duration(sec),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#222222",
        )
    ax_tr.set_xticks(x, [label for label, _, _ in train_times])
    ax_tr.set(
        ylim=(0.0, max_h * 1.18),
        xlabel="Species",
        ylabel="Training wall time (h)",
    )
    ax_tr.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax_tr.set_axisbelow(True)
    style_axis(ax_tr)

    y = np.arange(len(model_params))
    counts = [count for _, count, _ in model_params]
    pm_colors = [color for _, _, color in model_params]
    bars_pm = ax_pm.barh(
        y,
        counts,
        height=0.58,
        color=pm_colors,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    ax_pm.set_xscale("log")
    max_p = max(counts) if counts else 10
    ax_pm.set_xlim(1e3, max_p * 12.0)
    for bar, (_, count, _) in zip(bars_pm, model_params, strict=True):
        w = bar.get_width()
        ax_pm.text(
            w * 1.25,
            bar.get_y() + bar.get_height() / 2.0,
            format_params(count),
            ha="left",
            va="center",
            fontsize=7.5,
            color="#222222",
        )
    ax_pm.set_yticks(y, [label for label, _, _ in model_params])
    ax_pm.invert_yaxis()
    ax_pm.set(xlabel="Total parameters (log)")
    ax_pm.grid(axis="x", which="major", color="#e6e6e6", lw=0.6, zorder=0)
    ax_pm.set_axisbelow(True)
    style_axis(ax_pm)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/benchmark_efficiency.svg")
    )
    args = p.parse_args()
    plot_efficiency_benchmark(args.out)


if __name__ == "__main__":
    main()
