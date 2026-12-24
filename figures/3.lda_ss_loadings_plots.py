#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import haar
import matplotlib.pyplot as plt
import numpy as np
from _plot import SPECIES_4, save_fig
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

KERNEL_NAMES: tuple[str, ...] = ("approx", "detail")
KERNEL_LABELS: dict[str, str] = {"approx": "Approx", "detail": "Detail"}


def compute_loading_rows(
    datasets: Sequence[tuple[str, str, str, str, str]],
    fit_samples: int = 2000,
    seed: int = 0,
) -> list[dict[str, str | float]]:
    specs = haar.ortho_haar_specs()
    scales = np.asarray(specs.scales, dtype=np.int64)
    kernels = np.asarray(specs.kernels, dtype=object)
    half_widths = specs.half_widths
    rows: list[dict[str, str | float]] = []

    for key, code, fasta, gff, _color in datasets:
        split = haar.load_ss_4class(
            fasta, gff, fit_samples=fit_samples, eval_samples=0, seed=seed
        )
        x_fit, y_fit = split.x_fit, split.y_fit
        x_fit_s = StandardScaler().fit_transform(x_fit)
        lda = LinearDiscriminantAnalysis(n_components=2)
        z_fit = np.asarray(lda.fit_transform(x_fit_s, y_fit))
        evr = lda.explained_variance_ratio_
        print(
            f"{key:<12} n={len(x_fit):,}  EVR=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)"
        )

        for ld_idx in range(2):
            z_col = z_fit[:, ld_idx]
            z_norm = (z_col - float(np.mean(z_col))) / max(float(np.std(z_col)), 1e-12)
            corr = (x_fit_s.T @ z_norm) / float(len(z_col))
            w2 = corr**2
            w2 /= float(np.sum(w2))
            ld_label = f"LD{ld_idx + 1}"
            for h in half_widths:
                rows.append(
                    {
                        "species": key,
                        "code": code,
                        "pc": ld_label,
                        "group": "scale",
                        "category": str(h),
                        "weight": float(w2[scales == h].sum()),
                        "evr": float(evr[ld_idx]),
                    }
                )
            for kname in KERNEL_NAMES:
                rows.append(
                    {
                        "species": key,
                        "code": code,
                        "pc": ld_label,
                        "group": "kernel",
                        "category": kname,
                        "weight": float(w2[kernels == kname].sum()),
                        "evr": float(evr[ld_idx]),
                    }
                )
    return rows


def plot_loadings(
    rows: Sequence[dict[str, str | float]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    out_path: Path,
) -> None:
    half_widths = haar.ortho_haar_specs().half_widths
    lookup = {
        (str(r["species"]), str(r["pc"]), str(r["group"]), str(r["category"])): float(
            r["weight"]
        )
        for r in rows
    }
    scale_cats = [str(h) for h in half_widths]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.6, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    bar_w = 0.8 / max(1, len(datasets))

    for row_idx, pc in enumerate(("LD1", "LD2")):
        for col_idx, (grp, cats, xlabels) in enumerate(
            (
                ("scale", scale_cats, [str(h) for h in half_widths]),
                (
                    "kernel",
                    list(KERNEL_NAMES),
                    [KERNEL_LABELS[k] for k in KERNEL_NAMES],
                ),
            )
        ):
            ax = axes[row_idx, col_idx]
            xs = np.arange(len(cats), dtype=float)
            for sp_idx, (key, code, _f, _g, color) in enumerate(datasets):
                offset = (sp_idx - (len(datasets) - 1) / 2.0) * bar_w
                vals = [lookup.get((key, pc, grp, c), 0.0) * 100.0 for c in cats]
                ax.bar(
                    xs + offset,
                    vals,
                    width=bar_w * 0.92,
                    color=color,
                    alpha=0.88,
                    label=code if row_idx == 0 and col_idx == 0 else None,
                )
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels, fontsize=8.5)
            ax.set_ylabel(f"{pc} weight (%)" if col_idx == 0 else "", fontsize=8.5)
            ax.set_xlabel(
                "Haar half-width (bp)" if row_idx == 1 and col_idx == 0 else "",
                fontsize=8.5,
            )
            ax.tick_params(labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(datasets),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure3/lda_ss_loadings.svg")
    )
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rows = compute_loading_rows(SPECIES_4, fit_samples=args.fit_samples, seed=args.seed)
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "species",
                    "code",
                    "pc",
                    "group",
                    "category",
                    "weight",
                    "evr",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
    plot_loadings(rows, SPECIES_4, args.out)


if __name__ == "__main__":
    main()
