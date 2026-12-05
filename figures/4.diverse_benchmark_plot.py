#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["svg.fonttype"] = "none"

BEFORE_COLOR = "#339cd1"
AFTER_COLOR = "#de600f"
GRID_COLOR = "#888888"


def parse_float(val: str) -> float:
    return float(val.strip().lstrip("+"))


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    annevo = [row for row in rows if row["tool"] == "ANNEVO"]
    helixer = [row for row in rows if row["tool"] == "Helixer"]
    other = [row for row in rows if row["tool"] not in ("ANNEVO", "Helixer")]
    return annevo + helixer + other


def build_figure(
    rows: list[dict[str, str]],
    level: str,
    output_svg: Path,
    output_png: Path | None,
) -> None:
    n = len(rows)
    bar_h = 0.36
    gap = 0.6

    y_list: list[float] = []
    sep_ys: list[float] = []
    pos = 0.0
    for idx, row in enumerate(rows):
        if idx > 0 and row["tool"] != rows[idx - 1]["tool"]:
            sep_ys.append(pos - 0.5 + gap / 2.0)
            pos += gap
        y_list.append(pos)
        pos += 1.0
    y = np.array(y_list, dtype=float)

    labels = [f"{row['species']} ({row['tool']})" for row in rows]
    seed_prec = np.array([parse_float(row[f"seed_{level}_prec"]) for row in rows])
    pol_prec = np.array([parse_float(row[f"polished_{level}_prec"]) for row in rows])
    seed_f1 = np.array([parse_float(row[f"seed_{level}_f1"]) for row in rows])
    pol_f1 = np.array([parse_float(row[f"polished_{level}_f1"]) for row in rows])

    prec_hi = max(90.0, math.ceil(float(max(seed_prec.max(), pol_prec.max())) / 10.0) * 10.0)
    f1_hi = max(90.0, math.ceil(float(max(seed_f1.max(), pol_f1.max())) / 10.0) * 10.0)

    fig, (ax_prec, ax_f1) = plt.subplots(
        1,
        2,
        figsize=(12.5, max(7.0, 0.40 * n + 1.2)),
        sharey=True,
        dpi=180,
        facecolor="white",
    )

    for ax, before, after, title, x_lo, x_hi in (
        (ax_prec, seed_prec, pol_prec, "Precision (%)", 20.0, prec_hi),
        (ax_f1, seed_f1, pol_f1, "F1 (%)", 10.0, f1_hi),
    ):
        ax.set_facecolor("white")
        ax.barh(
            y - bar_h / 2.0,
            before - x_lo,
            left=x_lo,
            height=bar_h,
            color=BEFORE_COLOR,
            label="before",
            zorder=3,
        )
        ax.barh(
            y + bar_h / 2.0,
            after - x_lo,
            left=x_lo,
            height=bar_h,
            color=AFTER_COLOR,
            label="surfboard",
            zorder=3,
        )
        for sep_y in sep_ys:
            ax.axhline(sep_y, color=GRID_COLOR, alpha=0.45, linewidth=0.8, linestyle="--", zorder=2)
        ax.set_xlim(x_lo, x_hi)
        ax.set_xticks(np.arange(x_lo, x_hi + 0.1, 10.0))
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#000000", pad=8)
        ax.grid(axis="x", color=GRID_COLOR, alpha=0.2, linewidth=0.6, zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#000000")
        ax.spines["bottom"].set_color("#000000")

    ax_prec.set_yticks(y)
    ax_prec.set_yticklabels(labels, fontsize=9.0, color="#000000")
    ax_prec.invert_yaxis()
    ax_f1.tick_params(axis="y", length=0)

    handles, legend_labels = ax_prec.get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.625, 0.99),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    fig.subplots_adjust(left=0.28, right=0.97, top=0.90, bottom=0.06, wspace=0.14)
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg", facecolor="white", bbox_inches="tight")
    if output_png is not None:
        fig.savefig(output_png, format="png", dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("261205-surfboard-diverse-performance.csv"),
    )
    parser.add_argument(
        "--level",
        choices=("base", "exon", "intron", "intron_chain", "transcript", "locus"),
        default="locus",
    )
    parser.add_argument(
        "--output-svg",
        type=Path,
        default=Path("surfboard_diverse_benchmark.svg"),
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    rows = load_rows(args.csv)
    build_figure(rows, args.level, args.output_svg, args.output_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
