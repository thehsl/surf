#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import (
    SITE_KEYS,
    SPECIES_4,
    add_wavelet_args,
    config_from_args,
    save_fig,
    style_axis,
)
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def ablation_column_groups(
    cfg: wavelet_signal.WaveletConfig,
) -> tuple[tuple[str, list[int]], ...]:
    _, _, part_idx = cfg.component_layout()
    re_cols = [i for i, p in enumerate(part_idx) if int(p) == 0]
    im_cols = [i for i, p in enumerate(part_idx) if int(p) == 1]
    return (("-Re", im_cols), ("-Im", re_cols), ("+", list(range(len(part_idx)))))


def fit_eval_logreg(
    split: wavelet_signal.SplitData,
    cols: Sequence[int],
    seed: int = 0,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    scaler = StandardScaler()
    xf_s = scaler.fit_transform(split.x_fit[:, cols])
    xe_s = scaler.transform(split.x_eval[:, cols]) if len(split.x_eval) else xf_s
    y_target = split.y_eval if len(split.y_eval) else split.y_fit
    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    clf.fit(xf_s, split.y_fit)
    return y_target, np.asarray(clf.predict_proba(xe_s)[:, 1], dtype=np.float64)


def plot_ablation(
    out_path: Path,
    datasets: Sequence[tuple[str, str, str, str, str]] = SPECIES_4,
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    groups = ablation_column_groups(cfg)
    scores: dict[tuple[str, str, str], float] = {}
    for key, _code, fasta, gff, _color in datasets:
        data = wavelet_signal.load_ss_binary(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            cfg=cfg,
        )
        for split, site_key in zip((data.donor, data.acceptor), SITE_KEYS, strict=True):
            for grp_name, cols in groups:
                if not cols:
                    scores[(key, site_key, grp_name)] = 0.5
                    continue
                y_target, probs = fit_eval_logreg(split, cols, seed=seed)
                auc = float(roc_auc_score(y_target, probs))
                scores[(key, site_key, grp_name)] = auc
                print(f"{key:<12} {site_key} {grp_name:<8} AUC={auc:.4f}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    xs = np.arange(len(groups), dtype=float)
    bar_w = 0.8 / max(1, len(datasets))
    for ax, site_key in zip(axes, SITE_KEYS, strict=True):
        for sp_idx, (key, code, _f, _g, color) in enumerate(datasets):
            off = (sp_idx - (len(datasets) - 1) / 2.0) * bar_w
            ax.bar(
                xs + off,
                [scores[(key, site_key, g)] for g, _ in groups],
                width=bar_w * 0.9,
                color=color,
                alpha=0.88,
                label=code if site_key == SITE_KEYS[0] else None,
            )
        ax.set_xticks(xs, [g for g, _ in groups], fontsize=9)
        ax.set_ylim(0.5, 1.0)
        style_axis(ax)
    axes[0].set_ylabel("AUROC", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(datasets),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/ablation_ss.svg"))
    p.add_argument("--fit-samples", type=int, default=5000)
    p.add_argument("--eval-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args()
    plot_ablation(
        args.out,
        cfg=config_from_args(args),
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
