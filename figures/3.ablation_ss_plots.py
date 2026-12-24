#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import haar
import matplotlib.pyplot as plt
import numpy as np
from _plot import SPECIES_4, save_fig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SITE_KEYS: tuple[str, str] = ("GT", "AG")


def plot_ablation(
    out_path: Path,
    sizes: Sequence[int] = haar.DEFAULT_WAVELET_SIZES,
    mapping: haar.ComplexMapping | None = None,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    dim = len(sizes) * (2 if mapping is not None else 6)
    ablation_groups: tuple[tuple[str, list[int]], ...] = (
        ("-Re", [c for c in range(dim) if c % 2 == 1]),
        ("-Im", [c for c in range(dim) if c % 2 == 0]),
        ("+", list(range(dim))),
    )
    scores: dict[tuple[str, str, str], float] = {}
    for key, _code, fasta, gff, _color in SPECIES_4:
        data = haar.load_ss_binary(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            sizes=sizes,
            mapping=mapping,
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
    bar_w = 0.8 / len(SPECIES_4)

    for ax, site_key in zip(axes, SITE_KEYS, strict=True):
        for sp_idx, (key, code, _f, _g, color) in enumerate(SPECIES_4):
            off = (sp_idx - (len(SPECIES_4) - 1) / 2.0) * bar_w
            vals = [scores[(key, site_key, g)] for g, _ in ablation_groups]
            ax.bar(
                xs + off,
                vals,
                width=bar_w * 0.9,
                color=color,
                alpha=0.88,
                label=code if site_key == "GT" else None,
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
    p.add_argument(
        "-w", "--sizes", default=",".join(map(str, haar.DEFAULT_WAVELET_SIZES))
    )
    p.add_argument(
        "-m", "--mapping", choices=("ortho", "MK", "WS", "RY"), default="ortho"
    )
    args = p.parse_args()
    plot_ablation(
        args.out,
        sizes=haar.parse_sizes(args.sizes),
        mapping=haar.normalize_mapping(args.mapping),
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
