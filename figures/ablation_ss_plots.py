#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import SPECIES_4, add_wavelet_args, save_fig, spec_from_args
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SITE_KEYS: tuple[str, str] = ("5'SS", "3'SS")


def ablation_column_groups(
    spec: wavelet_signal.WaveletSpec,
) -> tuple[tuple[str, list[int]], ...]:
    _, _, part_idx = spec.component_layout()
    re_cols = [i for i, p in enumerate(part_idx) if int(p) == 0]
    im_cols = [i for i, p in enumerate(part_idx) if int(p) == 1]
    all_cols = list(range(len(part_idx)))
    return (
        ("-Re", im_cols),
        ("-Im", re_cols),
        ("+", all_cols),
    )


def plot_ablation(
    out_path: Path,
    datasets: Sequence[tuple[str, str, str, str, str]] = SPECIES_4,
    spec: wavelet_signal.WaveletSpec = wavelet_signal.DEFAULT_WAVELET_SPEC,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    ablation_groups = ablation_column_groups(spec)
    scores: dict[tuple[str, str, str], float] = {}
    for key, _code, fasta, gff, _color in datasets:
        data = wavelet_signal.load_ss_binary(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            spec=spec,
        )
        for split, site_key in zip((data.donor, data.acceptor), SITE_KEYS, strict=True):
            x_fit, y_fit, x_eval, y_eval = (
                split.x_fit,
                split.y_fit,
                split.x_eval,
                split.y_eval,
            )
            y_target = y_eval if len(y_eval) else y_fit
            for grp_name, cols in ablation_groups:
                if not cols:
                    scores[(key, site_key, grp_name)] = 0.5
                    continue
                scaler = StandardScaler()
                xf = scaler.fit_transform(x_fit[:, cols])
                xe = scaler.transform(x_eval[:, cols]) if len(x_eval) else xf
                clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
                clf.fit(xf, y_fit)
                auc = float(roc_auc_score(y_target, clf.predict_proba(xe)[:, 1]))
                scores[(key, site_key, grp_name)] = auc
                print(f"{key:<12} {site_key} {grp_name:<8} AUC={auc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    xs = np.arange(len(ablation_groups), dtype=float)
    bar_w = 0.8 / max(1, len(datasets))

    for ax, site_key in zip(axes, SITE_KEYS, strict=True):
        for sp_idx, (key, code, _f, _g, color) in enumerate(datasets):
            off = (sp_idx - (len(datasets) - 1) / 2.0) * bar_w
            vals = [scores[(key, site_key, g)] for g, _ in ablation_groups]
            ax.bar(
                xs + off,
                vals,
                width=bar_w * 0.9,
                color=color,
                alpha=0.88,
                label=code if site_key == SITE_KEYS[0] else None,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([g for g, _ in ablation_groups], fontsize=9)
        ax.set_ylim(0.5, 1.0)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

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
        spec=spec_from_args(args),
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
