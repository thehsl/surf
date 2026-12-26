#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import SPECIES_4, add_wavelet_args, config_from_args, save_fig, style_axis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

CLASS_STYLES: tuple[tuple[int, str, str, float, float, int], ...] = (
    (2, "non-SS", "#b0b0b0", 7.0, 0.35, 1),
    (0, "5'SS", "#de600f", 11.0, 0.65, 2),
    (1, "3'SS", "#169243", 11.0, 0.65, 3),
)


def plot_3class_lda(
    datasets: Sequence[tuple[str, str, str, str, str]],
    out_path: Path,
    fit_samples: int = 2000,
    eval_samples: int = 2000,
    seed: int = 0,
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
) -> None:
    fig, axes = plt.subplots(
        1, len(datasets), figsize=(2.45 * len(datasets) + 0.2, 2.75), squeeze=False
    )
    for ax, (key, _code, fasta, gff, _color) in zip(axes[0], datasets, strict=True):
        split = wavelet_signal.load_ss_3class(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            cfg=cfg,
        )
        scaler = StandardScaler()
        xf = scaler.fit_transform(split.x_fit)
        xe = scaler.transform(split.x_eval) if len(split.x_eval) else xf
        y_plot = split.y_eval if len(split.y_eval) else split.y_fit
        lda = LinearDiscriminantAnalysis(n_components=2).fit(xf, split.y_fit)
        z = np.asarray(lda.transform(xe))
        evr = lda.explained_variance_ratio_
        print(f"{key:<12} n={len(z):,}  EVR=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)")
        for cls_id, label, color, size, alpha, zord in CLASS_STYLES:
            mask = y_plot == cls_id
            if np.any(mask):
                ax.scatter(
                    z[mask, 0],
                    z[mask, 1],
                    c=color,
                    s=size,
                    alpha=alpha,
                    edgecolors="none",
                    rasterized=True,
                    zorder=zord,
                    label=label,
                )
        ax.set_xlabel(f"LD1 ({evr[0] * 100:.1f}%)", fontsize=8.5)
        ax.set_ylabel(f"LD2 ({evr[1] * 100:.1f}%)", fontsize=8.5)
        style_axis(ax, labelsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=8.5,
        markerscale=1.4,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/lda_ss.svg"))
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args()
    plot_3class_lda(
        SPECIES_4[:3],
        args.out,
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
        cfg=config_from_args(args),
    )


if __name__ == "__main__":
    main()
