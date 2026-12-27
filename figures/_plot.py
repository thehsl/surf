from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import wavelet_signal

plt.rcParams["svg.fonttype"] = "none"

SITE_KEYS: tuple[str, str] = ("5'SS", "3'SS")

SPECIES_5: tuple[tuple[str, str, str, str, str], ...] = (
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
        "celegans",
        "Ce",
        "data/whole_genome/celegans.fasta",
        "data/whole_genome/celegans.gff3",
        "#7b4ea3",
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


def add_wavelet_args(
    parser: argparse.ArgumentParser,
    default_scales: Sequence[int] = wavelet_signal.DEFAULT_SCALES,
    default_cycles: Sequence[int] = wavelet_signal.DEFAULT_CYCLES,
) -> None:
    parser.add_argument("--scales", default=",".join(str(w) for w in default_scales))
    parser.add_argument("--cycles", default=",".join(str(m) for m in default_cycles))


def config_from_args(args: argparse.Namespace) -> wavelet_signal.WaveletConfig:
    cfg = wavelet_signal.WaveletConfig(
        scales=wavelet_signal.parse_ints(args.scales),
        cycles=wavelet_signal.parse_ints(args.cycles),
    )
    cfg.validate()
    return cfg


def style_axis(ax: plt.Axes, labelsize: float = 8.0) -> None:
    ax.tick_params(labelsize=labelsize)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    if out_path.suffix.lower() != ".png":
        fig.savefig(out_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
