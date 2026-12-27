#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypeAlias

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from _plot import (
    SITE_KEYS,
    SPECIES_5,
    add_wavelet_args,
    config_from_args,
    save_fig,
    style_axis,
)
from numpy.typing import NDArray

Component: TypeAlias = Literal["re", "im"]
COMPONENTS: tuple[Component, ...] = ("re", "im")
EPS = 1e-12


def component_columns(
    cfg: wavelet_signal.WaveletConfig, component: Component
) -> list[int]:
    _, _, part_idx = cfg.component_layout()
    target = 0 if component == "re" else 1
    return [i for i, p in enumerate(part_idx) if int(p) == target]


def standardize_rows(mat: NDArray[np.float32]) -> NDArray[np.float32]:
    if mat.size == 0:
        return mat.astype(np.float32, copy=True)
    arr = mat.astype(np.float64, copy=False)
    mean, sd = arr.mean(axis=1, keepdims=True), arr.std(axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float64)
    np.divide(arr - mean, sd, out=out, where=sd > EPS)
    return out.astype(np.float32)


def sample_splice_sites(
    plus_sites: Sequence[wavelet_signal.Site],
    minus_sites: Sequence[wavelet_signal.Site],
    n_sites: int,
    rng: np.random.Generator,
) -> list[wavelet_signal.Site]:
    pool = [*plus_sites, *minus_sites]
    if n_sites <= 0 or not pool:
        return []
    return [
        pool[int(i)]
        for i in rng.choice(len(pool), size=min(n_sites, len(pool)), replace=False)
    ]


def extract_species_barcodes(
    fasta: wavelet_signal.PathInput,
    gff: wavelet_signal.PathInput,
    cfg: wavelet_signal.WaveletConfig,
    n_sites: int = 500,
    seed: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    genome = wavelet_signal.read_fasta(fasta)
    names = sorted(genome)
    pd, pa, md, ma = wavelet_signal.read_splice_sites(gff, names, genome)
    rng = np.random.default_rng(seed)
    mats = []
    for lbl, (p_s, m_s) in enumerate(((pd, md), (pa, ma))):
        sites = sample_splice_sites(p_s, m_s, n_sites, rng)
        x, _ = wavelet_signal.extract_site_requests(
            names, genome, [(*s, lbl) for s in sites], cfg
        )
        if len(x):
            x = x[rng.permutation(len(x))]
        mats.append(x.T.astype(np.float32))
    return mats[0], mats[1]


def render_barcode_figure(
    matrices: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    cols: Sequence[int],
    out_path: Path,
) -> None:
    scaled_pairs = [
        (standardize_rows(d_mat[cols]), standardize_rows(a_mat[cols]))
        for d_mat, a_mat in matrices
    ]
    vlim = max(
        (float(np.max(np.abs(a))) for pair in scaled_pairs for a in pair if a.size),
        default=1.0,
    )
    vlim = vlim if vlim > 0.0 else 1.0
    n_rows = len(datasets)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(7.6, max(2.2, 1.35 * n_rows)),
        squeeze=False,
        layout="constrained",
    )
    last_im = None
    for r_idx, ((_, code, _, _, _), pair) in enumerate(
        zip(datasets, scaled_pairs, strict=True)
    ):
        for c_idx, (mat, site_key) in enumerate(zip(pair, SITE_KEYS, strict=True)):
            ax = axes[r_idx, c_idx]
            last_im = ax.imshow(
                mat,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap="RdBu_r",
                vmin=-vlim,
                vmax=vlim,
            )
            ax.set_ylabel(code, fontsize=9) if c_idx == 0 else ax.set_yticks([])
            if r_idx == n_rows - 1:
                ax.set_xlabel(f"{site_key} site index", fontsize=8.5)
            style_axis(ax, labelsize=7.5)
    if last_im is not None:
        fig.colorbar(last_im, ax=axes, pad=0.015, shrink=0.85).ax.tick_params(
            labelsize=7.5
        )
    save_fig(fig, out_path)


def plot_barcodes(
    out_dir: Path,
    datasets: Sequence[tuple[str, str, str, str, str]] = SPECIES_5,
    cfg: wavelet_signal.WaveletConfig = wavelet_signal.DEFAULT_WAVELET_CONFIG,
    n_sites: int = 500,
    seed: int = 0,
    components: Sequence[Component] = COMPONENTS,
) -> list[Path]:
    matrices = [
        extract_species_barcodes(fasta, gff, cfg, n_sites=n_sites, seed=seed)
        for _, _, fasta, gff, _ in datasets
    ]
    for (key, _, _, _, _), (d_mat, a_mat) in zip(datasets, matrices, strict=True):
        print(
            f"{key:<12} features={d_mat.shape[0]}  5'SS={d_mat.shape[1]}  3'SS={a_mat.shape[1]}"
        )
    written: list[Path] = []
    for comp in components:
        out_path = out_dir / f"barcodes_{comp}.svg"
        render_barcode_figure(
            matrices, datasets, component_columns(cfg, comp), out_path
        )
        written.append(out_path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out-dir", type=Path, default=Path("plots"))
    p.add_argument("-n", "--sites", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS)
    )
    add_wavelet_args(p)
    args = p.parse_args(argv)
    plot_barcodes(
        args.out_dir,
        datasets=SPECIES_5,
        cfg=config_from_args(args),
        n_sites=args.sites,
        seed=args.seed,
        components=args.components,
    )


if __name__ == "__main__":
    main()
