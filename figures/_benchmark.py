from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _plot import save_fig, style_axis
from matplotlib.lines import Line2D

DEFAULT_BENCHMARK_CSV = Path("figure3-splice_benchmark_results.csv")
SURF_COLOR = "#de600f"

MODEL_STYLES: dict[str, tuple[str, str]] = {
    "surf_chr21_self": ("#f0944d", "s"),
    "surf_no21_pred21": ("#a63d04", "^"),
    "surf_all_pred21": (SURF_COLOR, "D"),
    "surf_chr5_self": ("#f0944d", "s"),
    "surf_no5_pred5": ("#a63d04", "^"),
    "surf_all_pred5": (SURF_COLOR, "D"),
    "surf_chr12_self": ("#f0944d", "s"),
    "surf_no12_pred12": ("#a63d04", "^"),
    "surf_all_pred12": (SURF_COLOR, "D"),
    "surf_at_zeroshot": ("#f7c58a", "v"),
    "openspliceai": ("#339cd1", "o"),
    "alphagenome1": ("#7b4ea3", "o"),
    "alphagenome2": ("#d5206d", "o"),
    "spliceai1": ("#339cd1", "o"),
    "spliceai2": ("#169243", "o"),
    "smsplice": ("#787d87", "o"),
}

BenchmarkTable = dict[tuple[str, str, str], dict[str, str]]


def load_benchmark_csv(csv_path: Path = DEFAULT_BENCHMARK_CSV) -> BenchmarkTable:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return {
            (r["task"].strip(), r["model"].strip(), r["mode"].strip()): {
                k: v.strip() for k, v in r.items()
            }
            for r in csv.DictReader(handle)
        }


def parse_float(row: dict[str, str] | None, field: str) -> float | None:
    raw = (row or {}).get(field, "").strip()
    return None if not raw or raw.upper() in ("NA", "NAN") else float(raw)


def parse_wall_seconds(row: dict[str, str] | None) -> float | None:
    raw = (row or {}).get("wall_time", "").strip()
    if not raw or raw.upper() in ("NA", "NAN"):
        return None
    parts = [float(x) for x in raw.split(":")]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return parts[0]


def draw_iso_f1(
    ax: plt.Axes,
    xlim: tuple[float, float] = (0.0, 1.02),
    ylim: tuple[float, float] = (0.0, 1.02),
) -> None:
    r = np.linspace(max(0.01, xlim[0]), min(1.0, xlim[1]), 300)
    for f1 in (0.2, 0.4, 0.6, 0.8):
        denom = 2.0 * r - f1
        mask = denom > 0.0
        p = np.where(mask, (f1 * r) / np.where(mask, denom, 1.0), np.nan)
        valid = mask & (p >= ylim[0]) & (p <= ylim[1])
        if np.any(valid):
            ax.plot(r[valid], p[valid], color="#dcdcdc", lw=0.75, ls="--", zorder=0)


def plot_pr_and_runtime(
    out_path: Path,
    task: str,
    models: Sequence[tuple[str, str]],
    csv_path: Path = DEFAULT_BENCHMARK_CSV,
    pr_lim: tuple[float, float] = (0.0, 1.02),
    f1_lim: tuple[float, float] = (0.0, 1.02),
    legend_cols: int | None = None,
) -> None:
    table = load_benchmark_csv(csv_path)
    ncol = legend_cols or len(models)
    multi_row = len(models) > ncol
    fig, (ax_pr, ax_rt) = plt.subplots(1, 2, figsize=(7.6, 3.5 if multi_row else 3.4))

    draw_iso_f1(ax_pr, xlim=pr_lim, ylim=pr_lim)
    secs: list[float] = []
    handles: list[Line2D] = []
    for key, label in models:
        color, marker = MODEL_STYLES.get(key, ("#555555", "o"))
        is_surf = key.startswith("surf_")
        size = 64 if is_surf else 50
        z = 4 if is_surf else 3
        handles.append(
            Line2D(
                [0],
                [0],
                marker=marker,
                color="none",
                mfc=color,
                mec="white",
                mew=0.6,
                ms=6.5,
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
                edgecolors="white",
                lw=0.7,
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
                edgecolors="white",
                lw=0.7,
                zorder=z,
            )

    ax_pr.set(xlim=pr_lim, ylim=pr_lim, xlabel="Recall (WG)", ylabel="Precision (WG)")
    style_axis(ax_pr)

    ax_rt.set_xscale("log")
    if secs:
        ax_rt.set_xlim(min(secs) * 0.5, max(secs) * 2.0)
    ax_rt.set(ylim=f1_lim, xlabel="Inference wall time (s, log)", ylabel="F1 (WG)")
    ax_rt.grid(True, which="major", color="#e6e6e6", lw=0.6, zorder=0)
    ax_rt.set_axisbelow(True)
    style_axis(ax_rt)

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03 if multi_row else 1.02),
        ncol=ncol,
        frameon=False,
        fontsize=8.0,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87 if multi_row else 0.91))
    save_fig(fig, out_path)
