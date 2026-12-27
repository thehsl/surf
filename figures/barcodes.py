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
    cfg: wavelet_signal.WaveletConfig,
    component: Component,
) -> list[int]:
    _, _, part_idx = cfg.component_layout()
    target = 0 if component == "re" else 1
    return [i for i, p in enumerate(part_idx) if int(p) == target]


def standardize_rows(mat: NDArray[np.float32]) -> NDArray[np.float32]:
    if mat.size == 0:
        return mat.astype(np.float32, copy=True)
    arr = mat.astype(np.float64, copy=False)
    mean = arr.mean(axis=1, keepdims=True)
    sd = arr.std(axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float64)
    np.divide(arr - mean, sd, out=out, where=sd > EPS)
    return out.astype(np.float32)


def sample_splice_sites(
    plus_sites: Sequence[wavelet_signal.Site],
    minus_sites: Sequence[wavelet_signal.Site],
    n_sites: int,
    rng: np.random.Generator,
) -> list[wavelet_signal.Site]:
    pool = list(plus_sites) + list(minus_sites)
    if n_sites <= 0 or not pool:
        return []
    k = min(n_sites, len(pool))
    idxs = rng.choice(len(pool), size=k, replace=False)
    return [pool[int(i)] for i in idxs]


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
    donor_sites = sample_splice_sites(pd, md, n_sites, rng)
    acceptor_sites = sample_splice_sites(pa, ma, n_sites, rng)
    d_x, _ = wavelet_signal.extract_site_requests(
        names, genome, [(*s, 0) for s in donor_sites], cfg
    )
    a_x, _ = wavelet_signal.extract_site_requests(
        names, genome, [(*s, 1) for s in acceptor_sites], cfg
    )
    if len(d_x):
        d_x = d_x[rng.permutation(len(d_x))]
    if len(a_x):
        a_x = a_x[rng.permutation(len(a_x))]
    return d_x.T.astype(np.float32), a_x.T.astype(np.float32)


def render_barcode_figure(
    matrices: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    cols: Sequence[int],
    out_path: Path,
) -> None:
    n_rows = len(datasets)
    scaled_pairs: list[tuple[NDArray[np.float32], NDArray[np.float32]]] = []
    vlim = 0.0
    for d_mat, a_mat in matrices:
        d_sub = standardize_rows(d_mat[cols])
        a_sub = standardize_rows(a_mat[cols])
        for arr in (d_sub, a_sub):
            if arr.size:
                vlim = max(vlim, float(np.max(np.abs(arr))))
        scaled_pairs.append((d_sub, a_sub))
    if vlim <= 0.0:
        vlim = 1.0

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
            if c_idx == 0:
                ax.set_ylabel(code, fontsize=9)
            else:
                ax.set_yticks([])
            if r_idx == n_rows - 1:
                ax.set_xlabel(f"{site_key} site index", fontsize=8.5)
            style_axis(ax, labelsize=7.5)
    if last_im is not None:
        cb = fig.colorbar(last_im, ax=axes, pad=0.015, shrink=0.85)
        cb.ax.tick_params(labelsize=7.5)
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
