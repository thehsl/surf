#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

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


def minmax_columns(mat: NDArray[np.float32]) -> NDArray[np.float32]:
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {mat.shape}")
    if mat.size == 0:
        return mat.astype(np.float32, copy=True)
    x = mat.astype(np.float32, copy=False)
    col_min = np.min(x, axis=0, keepdims=True)
    span = np.max(x, axis=0, keepdims=True) - col_min
    out = np.zeros_like(x)
    np.divide(x - col_min, span, out=out, where=span > 0.0)
    return out


def sample_splice_sites(
    plus_sites: Sequence[wavelet_signal.Site],
    minus_sites: Sequence[wavelet_signal.Site],
    n_sites: int | None,
    rng: np.random.Generator,
) -> list[wavelet_signal.Site]:
    pool = [*plus_sites, *minus_sites]
    if not pool:
        return []
    if n_sites is None:
        return pool
    if n_sites <= 0:
        return []
    return [
        pool[int(i)]
        for i in rng.choice(len(pool), size=min(n_sites, len(pool)), replace=False)
    ]


def read_sites_with_intron_len(
    gff: wavelet_signal.PathInput,
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
) -> tuple[dict[wavelet_signal.Site, int], dict[wavelet_signal.Site, int]]:
    lens = [len(genome[n]) for n in names]
    _, txs, _ = wavelet_signal.read_gff_exons(
        gff, {n: i for i, n in enumerate(names)}, lens
    )
    donors: dict[wavelet_signal.Site, int] = {}
    acceptors: dict[wavelet_signal.Site, int] = {}
    for (cid, _, strand), spans in txs.items():
        n = lens[cid]
        for (_, a_end), (b_start, _) in pairwise(spans):
            if b_start < a_end + 3 or b_start - 1 > n:
                continue
            ilen = b_start - a_end - 1
            if strand == 0:
                d_s, a_s = (cid, 0, a_end), (cid, 0, b_start - 3)
            else:
                d_s, a_s = (cid, 1, n - (b_start - 1)), (cid, 1, n - a_end - 2)
            donors[d_s] = min(ilen, donors.get(d_s, ilen))
            acceptors[a_s] = min(ilen, acceptors.get(a_s, ilen))
    return donors, acceptors


def extract_species_barcodes(
    fasta: wavelet_signal.PathInput,
    gff: wavelet_signal.PathInput,
    cfg: wavelet_signal.WaveletConfig,
    n_sites: int | None = None,
    seed: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    genome = wavelet_signal.read_fasta(fasta)
    names = sorted(genome)
    donors, acceptors = read_sites_with_intron_len(gff, names, genome)
    rng = np.random.default_rng(seed)
    chunk_size = cfg.max_window()
    mats = []
    for site_lens in (donors, acceptors):
        plus = [s for s in site_lens if s[1] == 0]
        minus = [s for s in site_lens if s[1] == 1]
        sampled = sample_splice_sites(plus, minus, n_sites, rng)
        sampled.sort(key=lambda s: (site_lens[s], s))
        if not sampled:
            mats.append(np.empty((cfg.dim(), 0), dtype=np.float32))
            continue
        mat = np.empty((cfg.dim(), len(sampled)), dtype=np.float32)
        by_cs: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for col_idx, s in enumerate(sampled):
            by_cs.setdefault((s[0], s[1]), []).append((col_idx, s[2]))
        for (cid, strand), items in by_cs.items():
            tx = (
                genome[names[cid]]
                if strand == 0
                else wavelet_signal.revcomp(genome[names[cid]])
            )
            for start in range(0, len(items), chunk_size):
                batch = items[start : start + chunk_size]
                feats = wavelet_signal.wavelet_features(
                    tx, [pos for _, pos in batch], cfg=cfg
                )
                cols = np.fromiter((c for c, _ in batch), dtype=np.int64)
                mat[:, cols] = feats.T
            del tx
        mats.append(minmax_columns(mat))
        del mat
    del genome
    gc.collect()
    return mats[0], mats[1]


def render_barcode_figure(
    matrices: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    out_path: Path,
) -> None:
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
        zip(datasets, matrices, strict=True)
    ):
        for c_idx, (mat, site_key) in enumerate(zip(pair, SITE_KEYS, strict=True)):
            ax = axes[r_idx, c_idx]
            last_im = ax.imshow(
                mat,
                aspect="auto",
                origin="lower",
                interpolation="nearest",
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
            )
            ax.set_ylabel(code, fontsize=9) if c_idx == 0 else ax.set_yticks([])
            if r_idx == n_rows - 1:
                ax.set_xlabel(site_key, fontsize=8.5)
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
    n_sites: int | None = None,
    seed: int = 0,
) -> Path:
    matrices = [
        extract_species_barcodes(fasta, gff, cfg, n_sites=n_sites, seed=seed)
        for _, _, fasta, gff, _ in datasets
    ]
    for (key, _, _, _, _), (d_mat, a_mat) in zip(datasets, matrices, strict=True):
        print(
            f"{key:<12} features={d_mat.shape[0]}  5'SS={d_mat.shape[1]}  3'SS={a_mat.shape[1]}"
        )
    out_path = out_dir / "barcodes.svg"
    render_barcode_figure(matrices, datasets, out_path)
    return out_path


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out-dir", type=Path, default=Path("plots"))
    p.add_argument("-n", "--sites", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args(argv)
    plot_barcodes(
        args.out_dir,
        datasets=SPECIES_5,
        cfg=config_from_args(args),
        n_sites=args.sites,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
