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
    ("At", 41 * 60 + 37.48, _SPECIES_COLORS["At"]),
    ("Os", 2 * 3600 + 55 * 60 + 55.0, _SPECIES_COLORS["Os"]),
    ("Hs", 4 * 3600 + 27 * 60 + 18.0, _SPECIES_COLORS["Hs"]),
)

MODEL_PARAMS: tuple[tuple[str, int, str], ...] = (
    ("Surf", 12_019, SURF_COLOR),
    ("SMsplice", 1_189_122, MODEL_STYLES["smsplice"][0]),
    ("SpliceAI 1", 5 * 698_787, MODEL_STYLES["spliceai1"][0]),
    ("OpenSpliceAI", 5 * 698_787, MODEL_STYLES["openspliceai"][0]),
    ("SpliceAI 2", 2 * 13_239_080, MODEL_STYLES["spliceai2"][0]),
    ("AlphaGenome 1", 450_000_000, MODEL_STYLES["alphagenome1"][0]),
)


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
    ax_tr.bar(
        x,
        hours,
        width=0.56,
        color=tr_colors,
        edgecolor="white",
        linewidth=0.7,
        zorder=3,
    )
    max_h = max(hours) if hours else 1.0
    ax_tr.set_xticks(x, [label for label, _, _ in train_times])
    ax_tr.set(
        ylim=(0.0, max_h * 1.12),
        xlabel="Species",
        ylabel="Training wall time (h)",
    )
    ax_tr.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax_tr.set_axisbelow(True)
    style_axis(ax_tr)

    y = np.arange(len(model_params))
    counts = [count for _, count, _ in model_params]
    pm_colors = [color for _, _, color in model_params]
    ax_pm.barh(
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
    ax_pm.set_xlim(1e3, max_p * 3.0)
    ax_pm.set_yticks(y, [label for label, _, _ in model_params])
    ax_pm.invert_yaxis()
    ax_pm.set(xlabel="Total parameters")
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
