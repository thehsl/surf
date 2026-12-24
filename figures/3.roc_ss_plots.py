#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import haar
import matplotlib.pyplot as plt
from _plot import SPECIES_4, save_fig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

SITE_KEYS: tuple[str, str] = ("GT", "AG")


def plot_roc(
    out_path: Path,
    sizes: Sequence[int] = haar.DEFAULT_WAVELET_SIZES,
    mapping: haar.ComplexMapping | None = None,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#888888", lw=0.9, ls="--", zorder=1)

    for key, code, fasta, gff, color in SPECIES_4:
        data = haar.load_ss_binary(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            sizes=sizes,
            mapping=mapping,
        )
        for ax, split, site_key in zip(
            axes, (data.donor, data.acceptor), SITE_KEYS, strict=True
        ):
            x_fit, y_fit, x_eval, y_eval = (
                split.x_fit,
                split.y_fit,
                split.x_eval,
                split.y_eval,
            )
            scaler = StandardScaler()
            x_fit_s = scaler.fit_transform(x_fit)
            x_eval_s = scaler.transform(x_eval) if len(x_eval) else x_fit_s
            y_target = y_eval if len(y_eval) else y_fit
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            clf.fit(x_fit_s, y_fit)
            probs = clf.predict_proba(x_eval_s)[:, 1]
            auc = float(roc_auc_score(y_target, probs))
            fpr, tpr, _ = roc_curve(y_target, probs)
            print(f"{key:<12} {site_key}  AUC={auc:.4f}  n_eval={len(y_target):,}")
            ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{code} ({auc:.3f})")

    for idx, ax in enumerate(axes):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("False positive rate", fontsize=9)
        if idx == 0:
            ax.set_ylabel("True positive rate", fontsize=9)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/figure3/roc_ss.svg"))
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
    plot_roc(
        args.out,
        sizes=haar.parse_sizes(args.sizes),
        mapping=haar.normalize_mapping(args.mapping),
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
