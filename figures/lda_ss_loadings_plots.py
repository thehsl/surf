#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import SPECIES_4, add_wavelet_args, config_from_args, save_fig, style_axis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

PHASE_AXES: tuple[str, str] = ("Re", "Im")


def compute_loading_rows(
    datasets: Sequence[tuple[str, str, str, str, str]],
    cfg: wavelet_signal.WaveletConfig,
    fit_samples: int = 2000,
    seed: int = 0,
) -> list[dict[str, str | float]]:
    scale_labels = [str(w) for w in cfg.scales]
    scale_idx, _, axis_idx = cfg.component_layout()
    rows: list[dict[str, str | float]] = []
    for key, code, fasta, gff, _ in datasets:
        split = wavelet_signal.load_ss_3class(
            fasta, gff, fit_samples=fit_samples, eval_samples=0, seed=seed, cfg=cfg
        )
        xf = StandardScaler().fit_transform(split.x_fit)
        lda = LinearDiscriminantAnalysis(n_components=2)
        zf = np.asarray(lda.fit_transform(xf, split.y_fit))
        evr = lda.explained_variance_ratio_
        print(
            f"{key:<12} n={len(xf):,}  EVR=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)"
        )
        for ld_idx in range(2):
            zc = zf[:, ld_idx]
            zn = (zc - float(np.mean(zc))) / max(float(np.std(zc)), 1e-12)
            w2 = ((xf.T @ zn) / float(len(zc))) ** 2
            w2 /= max(float(np.sum(w2)), 1e-12)
            for grp, idx_arr, cats in (
                ("scale", scale_idx, scale_labels),
                ("axis", axis_idx, list(PHASE_AXES)),
            ):
                for ci, cat in enumerate(cats):
                    rows.append(
                        {
                            "species": key,
                            "code": code,
                            "pc": f"LD{ld_idx + 1}",
                            "group": grp,
                            "category": cat,
                            "weight": float(w2[idx_arr == ci].sum()),
                            "evr": float(evr[ld_idx]),
                        }
                    )
    return rows


def plot_loadings(
    rows: Sequence[dict[str, str | float]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    cfg: wavelet_signal.WaveletConfig,
    out_path: Path,
) -> None:
    lookup = {
        (str(r["species"]), str(r["pc"]), str(r["group"]), str(r["category"])): float(
            r["weight"]
        )
        for r in rows
    }
    fig, axes = plt.subplots(
        2, 2, figsize=(7.6, 5.2), gridspec_kw={"width_ratios": [2.2, 1.0]}
    )
    bar_w = 0.8 / max(1, len(datasets))
    groups = (("scale", [str(w) for w in cfg.scales]), ("axis", list(PHASE_AXES)))
    for r_idx, pc in enumerate(("LD1", "LD2")):
        for c_idx, (grp, cats) in enumerate(groups):
            ax = axes[r_idx, c_idx]
            xs = np.arange(len(cats), dtype=float)
            for sp_idx, (key, code, _f, _g, color) in enumerate(datasets):
                off = (sp_idx - (len(datasets) - 1) / 2.0) * bar_w
                vals = [lookup.get((key, pc, grp, c), 0.0) * 100.0 for c in cats]
                ax.bar(
                    xs + off,
                    vals,
                    width=bar_w * 0.92,
                    color=color,
                    alpha=0.88,
                    label=code if r_idx == 0 and c_idx == 0 else None,
                )
            ax.set_xticks(xs, cats, fontsize=8.0)
            ax.set_ylabel(f"{pc} weight (%)" if c_idx == 0 else "", fontsize=8.5)
            ax.set_xlabel(
                "Scale (bp)" if r_idx == 1 and c_idx == 0 else "", fontsize=8.5
            )
            style_axis(ax)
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
    p.add_argument("-o", "--out", type=Path, default=Path("plots/lda_ss_loadings.svg"))
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args()
    cfg = config_from_args(args)
    rows = compute_loading_rows(
        SPECIES_4, cfg, fit_samples=args.fit_samples, seed=args.seed
    )
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0].keys()) if rows else []
            )
            writer.writeheader()
            writer.writerows(rows)
    plot_loadings(rows, SPECIES_4, cfg, args.out)


if __name__ == "__main__":
    main()
