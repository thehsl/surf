#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from _benchmark import (
    DEFAULT_BENCHMARK_CSV,
    MODEL_STYLES,
    draw_iso_f1,
    load_benchmark_csv,
    parse_float,
    parse_wall_seconds,
)
from _plot import save_fig, style_axis
from matplotlib.lines import Line2D

PANELS: tuple[
    tuple[
        str,
        str,
        tuple[tuple[str, str], ...],
        tuple[float, float],
        tuple[float, float],
        int,
    ],
    ...,
] = (
    (
        "arabidopsis",
        "Arabidopsis",
        (
            ("surf_chr5_self", "Surf (chr5)"),
            ("surf_no5_pred5", "Surf (no5)"),
            ("surf_all_pred5", "Surf (all)"),
            ("openspliceai", "OpenSpliceAI"),
            ("smsplice", "SMsplice"),
        ),
        (0.55, 1.02),
        (0.65, 0.93),
        3,
    ),
    (
        "rice",
        "Rice",
        (
            ("surf_chr12_self", "Surf (chr12)"),
            ("surf_no12_pred12", "Surf (no12)"),
            ("surf_all_pred12", "Surf (all)"),
            ("surf_at_zeroshot", "Surf (At→Os)"),
            ("openspliceai", "OpenSpliceAI"),
            ("smsplice", "SMsplice"),
        ),
        (0.25, 1.02),
        (0.35, 0.82),
        3,
    ),
    (
        "human",
        "Human",
        (
            ("surf_chr21_self", "Surf (chr21)"),
            ("surf_no21_pred21", "Surf (no21)"),
            ("surf_all_pred21", "Surf (all)"),
            ("alphagenome1", "AlphaG 1"),
            ("alphagenome2", "AlphaG 2"),
            ("spliceai1", "SpliceAI 1"),
            ("spliceai2", "SpliceAI 2"),
            ("smsplice", "SMsplice"),
        ),
        (0.0, 1.02),
        (0.0, 0.85),
        4,
    ),
)


def plot_all_benchmarks(
    out_path: Path,
    csv_path: Path = DEFAULT_BENCHMARK_CSV,
) -> None:
    table = load_benchmark_csv(csv_path)
    fig, axes = plt.subplots(
        2,
        len(PANELS),
        figsize=(13.6, 7.0),
        gridspec_kw={"hspace": 0.54, "wspace": 0.30},
    )

    for col, (task, title, models, pr_lim, f1_lim, ncol) in enumerate(PANELS):
        ax_pr, ax_rt = axes[0, col], axes[1, col]
        draw_iso_f1(ax_pr, xlim=pr_lim, ylim=pr_lim)
        secs: list[float] = []
        handles: list[Line2D] = []

        for key, label in models:
            color, marker = MODEL_STYLES.get(key, ("#555555", "o"))
            is_surf = key.startswith("surf_")
            size = 66 if is_surf else 50
            z = 4 if is_surf else 3
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=marker,
                    color="none",
                    mfc=color,
                    mec="#222222",
                    mew=0.8,
                    ms=6.2,
                    label=label,
                )
            )
            row = table.get((task, key, "wg"))
            p, r = parse_float(row, "precision"), parse_float(row, "recall")
            if p is not None and r is not None:
                ax_pr.scatter(
                    r,
                    p,
                    s=size,
                    marker=marker,
                    color=color,
                    edgecolors="#222222",
                    lw=0.8,
                    zorder=z,
                )
            f1, sec = parse_float(row, "f1"), parse_wall_seconds(row)
            if f1 is not None and sec is not None and sec > 0.0:
                secs.append(sec)
                ax_rt.scatter(
                    sec,
                    f1,
                    s=size,
                    marker=marker,
                    color=color,
                    edgecolors="#222222",
                    lw=0.8,
                    zorder=z,
                )

        ax_pr.set_title(title, fontsize=10.0, pad=8.0)
        ax_pr.set(
            xlim=pr_lim, ylim=pr_lim, xlabel="Recall (WG)", ylabel="Precision (WG)"
        )
        style_axis(ax_pr)
        nrows = (len(handles) + ncol - 1) // ncol
        ordered = [
            handles[r * ncol + c]
            for c in range(ncol)
            for r in range(nrows)
            if r * ncol + c < len(handles)
        ]
        ax_pr.legend(
            handles=ordered,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=ncol,
            frameon=False,
            fontsize=7.6,
            columnspacing=0.9,
            handletextpad=0.35,
        )

        ax_rt.set_xscale("log")
        if secs:
            ax_rt.set_xlim(min(secs) * 0.5, max(secs) * 2.0)
        ax_rt.set(ylim=f1_lim, xlabel="Inference wall time (s, log)", ylabel="F1 (WG)")
        ax_rt.grid(True, which="major", color="#e6e6e6", lw=0.6, zorder=0)
        ax_rt.set_axisbelow(True)
        style_axis(ax_rt)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.08)
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=DEFAULT_BENCHMARK_CSV)
    p.add_argument("-o", "--out", type=Path, default=Path("plots/benchmark_all.svg"))
    args = p.parse_args()
    plot_all_benchmarks(args.out, csv_path=args.csv)


if __name__ == "__main__":
    main()
