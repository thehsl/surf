#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import haar
import matplotlib.pyplot as plt
import numpy as np
from _plot import SPECIES_4, save_fig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

N_HAAR = 7
N_KERNELS = 2 * N_HAAR


def _without_kernels(drop_idxs: set[int]) -> list[int]:
    return [
        c
        for ki in range(N_KERNELS)
        if ki not in drop_idxs
        for c in range(ki * 6, (ki + 1) * 6)
    ]


ABLATION_GROUPS: tuple[tuple[str, list[int]], ...] = (
    ("-Detail", _without_kernels({2 * i for i in range(N_HAAR)})),
    ("-Approx", _without_kernels({2 * i + 1 for i in range(N_HAAR)})),
    ("+", _without_kernels(set())),
)

SITE_KEYS: tuple[str, str] = ("GT", "AG")


def plot_ablation(
    out_path: Path,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    scores: dict[tuple[str, str, str], float] = {}
    for key, _code, fasta, gff, _color in SPECIES_4:
        data = haar.load_ss_binary_dwt(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            paired_offsets=[0],
        )
        for split, site_key in zip((data.donor, data.acceptor), SITE_KEYS, strict=True):
            x_fit, y_fit, x_eval, y_eval = (
                split.x_fit,
                split.y_fit,
                split.x_eval,
                split.y_eval,
            )
            y_target = y_eval if len(y_eval) else y_fit
            for grp_name, cols in ABLATION_GROUPS:
                scaler = StandardScaler()
                xf = scaler.fit_transform(x_fit[:, cols])
                xe = scaler.transform(x_eval[:, cols]) if len(x_eval) else xf
                clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
                clf.fit(xf, y_fit)
                auc = float(roc_auc_score(y_target, clf.predict_proba(xe)[:, 1]))
                scores[(key, site_key, grp_name)] = auc
                print(f"{key:<12} {site_key} {grp_name:<8} AUC={auc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    xs = np.arange(len(ABLATION_GROUPS), dtype=float)
    bar_w = 0.8 / len(SPECIES_4)

    for ax, site_key in zip(axes, SITE_KEYS, strict=True):
        for sp_idx, (key, code, _f, _g, color) in enumerate(SPECIES_4):
            off = (sp_idx - (len(SPECIES_4) - 1) / 2.0) * bar_w
            vals = [scores[(key, site_key, g)] for g, _ in ABLATION_GROUPS]
            ax.bar(
                xs + off,
                vals,
                width=bar_w * 0.9,
                color=color,
                alpha=0.88,
                label=code if site_key == "GT" else None,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([g for g, _ in ABLATION_GROUPS], fontsize=9)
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
        ncol=len(SPECIES_4),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure3/ablation_ss.svg")
    )
    p.add_argument("--fit-samples", type=int, default=5000)
    p.add_argument("--eval-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    plot_ablation(
        args.out,
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
