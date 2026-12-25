from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

plt.rcParams["svg.fonttype"] = "none"

BASE_COLORS: dict[str, str] = {
    "A": "#d5206d",
    "C": "#339cd1",
    "G": "#d3600f",
    "T": "#169243",
    "N": "#787d87",
}

SPECIES_4: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "arabidopsis",
        "At",
        "data/whole_genome/arabidopsis.fasta",
        "data/whole_genome/arabidopsis.gff3",
        "#de600f",
    ),
    (
        "rice",
        "Os",
        "data/whole_genome/rice.fasta",
        "data/whole_genome/rice.gff3",
        "#169243",
    ),
    (
        "fly",
        "Dm",
        "data/whole_genome/fly.fasta",
        "data/whole_genome/fly.gff3",
        "#339cd1",
    ),
    (
        "human",
        "Hs",
        "data/whole_genome/human.fasta",
        "data/whole_genome/human.gff3",
        "#d5206d",
    ),
)

CLASS_STYLES: tuple[tuple[int, str, str, str, float, float, int], ...] = (
    (2, "non-SS", "#b0b0b0", "o", 7.0, 0.35, 1),
    (0, "5'SS", "#de600f", "o", 11.0, 0.65, 2),
    (1, "3'SS", "#169243", "o", 11.0, 0.65, 3),
)


def add_wavelet_args(
    parser: argparse.ArgumentParser,
    default_scales: Sequence[int] = wavelet_signal.DEFAULT_SCALES,
    default_cycles: Sequence[int] = wavelet_signal.DEFAULT_CYCLES,
) -> None:
    parser.add_argument(
        "--scales",
        default=",".join(str(w) for w in default_scales),
    )
    parser.add_argument(
        "--cycles",
        default=",".join(str(m) for m in default_cycles),
    )
    parser.add_argument(
        "-m", "--mapping", choices=("ortho", "MK", "WS", "RY"), default="ortho"
    )


def spec_from_args(args: argparse.Namespace) -> wavelet_signal.WaveletSpec:
    spec = wavelet_signal.WaveletSpec(
        scales=wavelet_signal.parse_scales(args.scales),
        cycles=wavelet_signal.parse_cycles(args.cycles),
        mapping=wavelet_signal.normalize_mapping(args.mapping),
    )
    spec.validate()
    return spec


def save_fig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    if out_path.suffix.lower() != ".png":
        fig.savefig(out_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def style_3d_axis(ax: Axes3D) -> None:
    ax.set_facecolor("white")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane = cast(Any, axis).pane
        pane.fill = False
        pane.set_edgecolor("none")


def draw_genome_ribbon(
    ax: Axes3D,
    seq: str,
    sig: np.ndarray,
    x: np.ndarray,
    half_span: float,
    alpha_fill: float = 0.20,
) -> None:
    style_3d_axis(ax)
    ax.plot(
        [-half_span, half_span],
        [0.0, 0.0],
        [0.0, 0.0],
        color="#000000",
        lw=0.8,
        alpha=0.5,
    )
    n = len(seq)
    start = 0
    while start < n:
        end = start + 1
        while end < n and seq[end] == seq[start]:
            end += 1
        color = BASE_COLORS.get(seq[start], BASE_COLORS["N"])
        val = sig[start]
        x0 = float(x[start] - 0.5)
        x1 = float(x[end - 1] + 0.5)
        quad = [
            [
                (x0, 0.0, 0.0),
                (x1, 0.0, 0.0),
                (x1, float(val.real), float(val.imag)),
                (x0, float(val.real), float(val.imag)),
            ]
        ]
        ax.add_collection3d(
            Poly3DCollection(quad, facecolor=color, edgecolor="none", alpha=alpha_fill)
        )
        ax.plot(
            [x0, x1],
            [val.real, val.real],
            [val.imag, val.imag],
            color=color,
            lw=2.2,
            solid_capstyle="butt",
        )
        for xb in (x0, x1):
            ax.plot(
                [xb, xb],
                [0.0, val.real],
                [0.0, val.imag],
                color=color,
                lw=1.0,
                alpha=0.70,
            )
        for idx in range(start + 1, end):
            xb = float(x[idx] - 0.5)
            ax.plot(
                [xb, xb],
                [0.0, val.real],
                [0.0, val.imag],
                color=color,
                lw=0.7,
                linestyle=":",
                alpha=0.50,
            )
        start = end


def plot_3class_lda(
    datasets: Sequence[tuple[str, str, str, str, str]],
    out_path: Path,
    fit_samples: int = 2000,
    eval_samples: int = 2000,
    seed: int = 0,
    spec: wavelet_signal.WaveletSpec = wavelet_signal.DEFAULT_WAVELET_SPEC,
    shuffle_introns: bool = False,
) -> None:
    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(2.45 * len(datasets) + 0.2, 2.75),
        squeeze=False,
    )
    for ax, (key, _code, fasta, gff, _color) in zip(axes[0], datasets, strict=True):
        split = wavelet_signal.load_ss_3class(
            fasta,
            gff,
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=seed,
            spec=spec,
            shuffle_introns=shuffle_introns,
        )
        x_fit, y_fit, x_eval, y_eval = (
            split.x_fit,
            split.y_fit,
            split.x_eval,
            split.y_eval,
        )
        scaler = StandardScaler()
        x_fit_s = scaler.fit_transform(x_fit)
        x_eval_s = scaler.transform(x_eval) if len(x_eval) else x_fit_s
        y_plot = y_eval if len(y_eval) else y_fit
        lda = LinearDiscriminantAnalysis(n_components=2)
        lda.fit(x_fit_s, y_fit)
        z = np.asarray(lda.transform(x_eval_s))
        evr = lda.explained_variance_ratio_
        print(f"{key:<12} n={len(z):,}  EVR=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)")
        for cls_id, label, color, marker, size, alpha, zord in CLASS_STYLES:
            mask = y_plot == cls_id
            if np.any(mask):
                ax.scatter(
                    z[mask, 0],
                    z[mask, 1],
                    c=color,
                    s=size,
                    alpha=alpha,
                    marker=marker,
                    edgecolors="none",
                    rasterized=True,
                    zorder=zord,
                    label=label,
                )
        ax.set_xlabel(f"LD1 ({evr[0] * 100:.1f}%)", fontsize=8.5)
        ax.set_ylabel(f"LD2 ({evr[1] * 100:.1f}%)", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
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
