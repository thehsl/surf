#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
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
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

HIDDEN = 16
EPOCHS = 12
MIN_STEPS = 200
BATCH = 8192
LR_MAX = 3e-3
LR_MIN = 1e-4
WD = 1e-2
EPS = 1e-12
GELU_C = 0.797_884_560_802_865_4
GELU_K = 0.044_715


def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
    pos = x >= 0.0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def gelu(z: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.5 * z * (1.0 + np.tanh(GELU_C * (z + GELU_K * z * z * z)))


def gelu_grad(z: NDArray[np.float64]) -> NDArray[np.float64]:
    z2 = z * z
    t = np.tanh(GELU_C * (z + GELU_K * z * z2))
    return 0.5 * (1.0 + t + z * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_K * z2))


def fit_eval_mlp(
    split: wavelet_signal.SplitData,
    seed: int = 42,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    xf = split.x_fit.astype(np.float64)
    n, dim = xf.shape
    mean = xf.mean(axis=0)
    sd = xf.std(axis=0)
    inv_sd = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > EPS)
    xf_s = (xf - mean) * inv_sd
    xe_s = (
        (split.x_eval.astype(np.float64) - mean) * inv_sd if len(split.x_eval) else xf_s
    )
    y_target = split.y_eval if len(split.y_eval) else split.y_fit
    y = split.y_fit.astype(np.float64)[:, None]

    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((dim, HIDDEN)) * math.sqrt(2.0 / max(dim, 1))
    b1 = np.zeros(HIDDEN, dtype=np.float64)
    w2 = rng.standard_normal((HIDDEN, 1)) * math.sqrt(1.0 / HIDDEN)
    p_pos = float(y.mean()) if n else 0.0
    b2_val = (
        -30.0
        if p_pos <= 0.0
        else (
            30.0
            if p_pos >= 1.0
            else max(-30.0, min(30.0, math.log(p_pos / (1.0 - p_pos))))
        )
    )
    b2 = np.array([b2_val], dtype=np.float64)

    params = [w1, b1, w2, b2]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    spe = max(1, math.ceil(n / BATCH))
    epochs = max(EPOCHS, math.ceil(MIN_STEPS / spe))
    total_steps = epochs * spe
    step = 0

    if 0.0 < p_pos < 1.0:
        for _ in range(epochs):
            perm = rng.permutation(n)
            for i in range(0, n, BATCH):
                idx = perm[i : i + BATCH]
                xb, yb = xf_s[idx], y[idx]
                pre = xb @ w1 + b1
                act = gelu(pre)
                d_out = (sigmoid(act @ w2 + b2) - yb) / float(len(idx))
                dw2 = act.T @ d_out
                db2 = d_out.sum(axis=0)
                d_h = (d_out @ w2.T) * gelu_grad(pre)
                dw1 = xb.T @ d_h
                db1 = d_h.sum(axis=0)

                lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (
                    1.0 + math.cos(math.pi * step / max(total_steps, 1))
                )
                step += 1
                bc1, bc2 = 1.0 - 0.9**step, 1.0 - 0.999**step
                for k, (p, g) in enumerate(
                    zip(params, (dw1, db1, dw2, db2), strict=True)
                ):
                    m1[k] = 0.9 * m1[k] + 0.1 * g
                    m2[k] = 0.999 * m2[k] + 0.001 * g * g
                    decay = WD if k % 2 == 0 else 0.0
                    p *= 1.0 - lr * decay
                    p -= lr * (m1[k] / bc1) / (np.sqrt(m2[k] / bc2) + 1e-8)

    probs = sigmoid(gelu(xe_s @ w1 + b1) @ w2 + b2)[:, 0]
    return y_target, probs


def plot_roc(
    out_path: Path,
    datasets: Sequence[tuple[str, str, str, str, str]] = SPECIES_4,
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    for ax in axes:
        ax.plot([0.0, 1.0], [0.0, 1.0], color="#888888", lw=0.9, ls="--", zorder=1)
    for key, code, fasta, gff, color in datasets:
        data = wavelet_signal.load_ss_binary(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            cfg=cfg,
        )
        for ax, split, site_key in zip(
            axes, (data.donor, data.acceptor), SITE_KEYS, strict=True
        ):
            y_target, probs = fit_eval_mlp(split, seed=seed)
            auc = float(roc_auc_score(y_target, probs))
            ap = float(average_precision_score(y_target, probs))
            fpr, tpr, _ = roc_curve(y_target, probs)
            print(
                f"{key:<12} {site_key}  AUROC={auc:.4f}  PR-AUC={ap:.4f}  n_eval={len(y_target):,}"
            )
            ax.plot(fpr, tpr, color=color, lw=1.6, label=f"{code} ({auc:.3f})")
    for idx, ax in enumerate(axes):
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("False positive rate", fontsize=9)
        if idx == 0:
            ax.set_ylabel("True positive rate", fontsize=9)
        ax.legend(loc="lower right", frameon=False, fontsize=8)
        style_axis(ax)
    fig.tight_layout()
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/roc_ss.svg"))
    p.add_argument("--fit-samples", type=int, default=5000)
    p.add_argument("--eval-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args()
    plot_roc(
        args.out,
        cfg=config_from_args(args),
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
