#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import surf

plt.rcParams["svg.fonttype"] = "none"

PLOT_NAMES: tuple[str, ...] = (
    "exons",
    "introns",
    "exons-mutated",
    "introns-mutated",
    "introns-shuffled",
    "control",
    "control-aggt",
    "control-aggt-p1",
    "single-exons",
    "first-exons",
    "last-exons",
    "first-last-exons",
    "control-no-repeat",
    "control-aggt-no-repeat",
    "control-aggt-p1-no-repeat",
    "control-gtag",
    "control-gtag-no-repeat",
    "introns-non-rep",
    "regions",
)
COMPONENTS: tuple[str, ...] = (
    "detail-energy",
    "approx-energy",
    "detail-phase",
    "approx-phase",
)
COMPONENT_STYLES: dict[str, tuple[str, float, float]] = {
    "detail-energy": ("viridis", 0.0, 1.0),
    "approx-energy": ("viridis", 0.0, 2.0),
    "detail-phase": ("twilight", -math.pi, math.pi),
    "approx-phase": ("twilight", -math.pi, math.pi),
}
PERIODS: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


def render_abs(
    item: dict,
    widths: Sequence[float],
    radius: int,
    dpi: int,
    out_root: Path,
) -> None:
    data = np.asarray(item["data"])
    boundary = str(item["boundary"])
    component = str(item["component"])
    interval_count = int(item["interval_count"])
    extent = (-radius - 0.5, radius + 0.5, 0, interval_count)
    col_width = 5.2 if len(widths) == 1 else 4.1
    fig, axes = plt.subplots(
        1,
        len(widths),
        figsize=(col_width * len(widths), 4.8),
        layout="constrained",
        squeeze=False,
    )
    cmap, vmin, vmax = COMPONENT_STYLES[component]
    for s_idx in range(len(widths)):
        ax = axes[0, s_idx]
        im = ax.imshow(
            data[:, s_idx],
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        cbar = fig.colorbar(im, ax=ax, pad=0.01)
        if component.endswith("phase"):
            cbar.set_ticks([-math.pi, 0.0, math.pi], labels=["-π", "0", "+π"])
        ax.set(
            xlabel=f"Position from {boundary} boundary (bp)",
            ylabel="Interval rank" if s_idx == 0 else "",
            ylim=extent[2:],
            xlim=extent[:2],
        )
        ax.set_xticks(
            (-radius, 0, radius), (f"-{radius}", "0", f"+{radius}"), fontsize=8
        )
    out_dir = out_root / str(item["rel_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{boundary}.png", dpi=dpi)
    plt.close(fig)


def render_roi(item: dict, widths: Sequence[float], dpi: int, out_root: Path) -> None:
    panel = np.asarray(item["panel"])
    component = str(item["component"])
    name = str(item["contig"])
    start, end = int(item["start"]), int(item["end"])
    strand = str(item["strand"])
    up, down = int(item["upstream_flank"]), int(item["downstream_flank"])
    body_end, view_span = int(item["body_end"]), int(item["view_span"])
    matching_exons: list[list[tuple[int, int]]] = item["matching_exons"]

    if matching_exons:
        fig, (ax, gene_ax) = plt.subplots(
            2,
            1,
            figsize=(13, 4.8),
            sharex=True,
            gridspec_kw={"height_ratios": [5, 1]},
            layout="constrained",
        )
    else:
        fig, ax = plt.subplots(figsize=(13, 4), layout="constrained")
        gene_ax = None

    cmap, vmin, vmax = COMPONENT_STYLES[component]
    im = ax.imshow(
        panel,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        extent=(0, view_span, -0.5, len(widths) - 0.5),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    if component.endswith("phase"):
        cbar.set_ticks([-math.pi, 0.0, math.pi], labels=["-π", "0", "+π"])
    ax.set_yticks(range(len(widths)), [f"{w:g} bp" for w in widths])

    if gene_ax is not None:
        for r_idx, spans in enumerate(matching_exons):
            gene_ax.plot(
                (spans[0][0], spans[-1][1]), (r_idx, r_idx), color="#163a4d", lw=1.2
            )
            for x0, x1 in spans:
                gene_ax.add_patch(
                    Rectangle(
                        (x0, r_idx - 0.3),
                        x1 - x0,
                        0.6,
                        facecolor="#245b78",
                        edgecolor="#163a4d",
                        lw=0.8,
                    )
                )
        gene_ax.set_yticks([])
        gene_ax.set_ylim(-0.6, len(matching_exons) - 0.4)
        gene_ax.set_xlim(0, view_span)
        for side in ("top", "left", "right"):
            gene_ax.spines[side].set_visible(False)

    bottom = gene_ax if gene_ax is not None else ax
    left_lbl, right_lbl = (
        (("start", start), ("end", end))
        if strand == "+"
        else (("end", end), ("start", start))
    )
    ticks: list[tuple[int, str, Literal["left", "right"]]] = []
    if up:
        ticks.append((0, f"5' flank\n{up} bp", "left"))
    ticks.extend(
        (
            (up, f"{left_lbl[0]}\n{left_lbl[1]:,}", "right"),
            (body_end, f"{right_lbl[0]}\n{right_lbl[1]:,}", "left"),
        )
    )
    if down:
        ticks.append((view_span, f"3' flank\n{down} bp", "right"))
    bottom.set_xticks([pos for pos, _, _ in ticks], [lbl for _, lbl, _ in ticks])
    for lbl, (_, _, align) in zip(bottom.get_xticklabels(), ticks, strict=True):
        lbl.set_horizontalalignment(align)
    bottom.tick_params(axis="x", labelsize=8, pad=6)

    out_dir = out_root / str(item["rel_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sname = "plus" if strand == "+" else "minus"
    fig.savefig(out_dir / f"{name}_{start:06d}_{end:06d}_{sname}.png", dpi=dpi)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("fasta", type=Path)
    p.add_argument(
        "-P", "--plots", nargs="+", choices=("all", *PLOT_NAMES), required=True
    )
    p.add_argument(
        "-r", "--region", dest="regions", nargs="+", action="extend", default=[]
    )
    p.add_argument("-g", "--gff", type=Path, default=None)
    p.add_argument("--representative-models", type=Path, default=None)
    p.add_argument("-o", "--out", type=Path, default=Path("plots"))
    p.add_argument("-n", "--rows", type=int, default=1500)
    p.add_argument("--radius", type=int, default=300)
    p.add_argument("-s", "--seed", type=int, default=42)
    p.add_argument("-f", "--flank", type=int, default=10)
    p.add_argument("--pixels", type=int, default=1600)
    p.add_argument(
        "--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS)
    )
    p.add_argument("--periods", nargs="+", type=float, default=list(PERIODS))
    p.add_argument("--dpi", type=int, default=330)
    p.add_argument("--mapping", choices=("0", "1", "2"), default="0")
    args = p.parse_args(argv)

    selected = (
        [
            name
            for name in PLOT_NAMES
            if (name != "regions" or args.regions)
            and (name != "introns-non-rep" or args.representative_models)
        ]
        if "all" in args.plots
        else [name for name in PLOT_NAMES if name in args.plots]
    )
    abs_items, roi_items = surf.stacked_plots(
        str(args.fasta),
        selected,
        list(args.components),
        list(args.periods),
        gff=str(args.gff) if args.gff else None,
        representative_models=str(args.representative_models)
        if args.representative_models
        else None,
        regions=list(args.regions),
        mapping=int(args.mapping),
        rows=args.rows,
        radius=args.radius,
        seed=args.seed,
        flank=args.flank,
        pixels=args.pixels,
    )
    for item in abs_items:
        render_abs(item, args.periods, args.radius, args.dpi, args.out)
    for item in roi_items:
        render_roi(item, args.periods, args.dpi, args.out)


if __name__ == "__main__":
    main()
