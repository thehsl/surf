#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from itertools import pairwise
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


def component_columns(
    cfg: wavelet_signal.WaveletConfig, component: Component
) -> list[int]:
    _, _, part_idx = cfg.component_layout()
    target = 0 if component == "re" else 1
    return [i for i, p in enumerate(part_idx) if int(p) == target]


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
    n_sites: int = 500,
    seed: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    genome = wavelet_signal.read_fasta(fasta)
    names = sorted(genome)
    donors, acceptors = read_sites_with_intron_len(gff, names, genome)
    rng = np.random.default_rng(seed)
    mats = []
    for lbl, site_lens in enumerate((donors, acceptors)):
        plus = [s for s in site_lens if s[1] == 0]
        minus = [s for s in site_lens if s[1] == 1]
        sampled = sample_splice_sites(plus, minus, n_sites, rng)
        sampled.sort(key=lambda s: (site_lens[s], s))
        if not sampled:
            mats.append(np.empty((cfg.dim(), 0), dtype=np.float32))
            continue
        x_map: dict[wavelet_signal.Site, NDArray[np.float32]] = {}
        by_cs: dict[tuple[int, int], list[wavelet_signal.Site]] = {}
        for s in sampled:
            by_cs.setdefault((s[0], s[1]), []).append(s)
        for (cid, strand), items in by_cs.items():
            tx = (
                genome[names[cid]]
                if strand == 0
                else wavelet_signal.revcomp(genome[names[cid]])
            )
            feats = wavelet_signal.wavelet_features(tx, [s[2] for s in items], cfg=cfg)
            for s, row in zip(items, feats, strict=True):
                x_map[s] = row
        x = np.vstack([x_map[s] for s in sampled])
        mats.append(x.T.astype(np.float32))
    return mats[0], mats[1]


def render_barcode_figure(
    matrices: Sequence[tuple[NDArray[np.float32], NDArray[np.float32]]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    cols: Sequence[int],
    out_path: Path,
) -> None:
    pairs = [(d_mat[cols], a_mat[cols]) for d_mat, a_mat in matrices]
    all_vals = [np.abs(a).ravel() for pair in pairs for a in pair if a.size]
    vlim = float(np.percentile(np.concatenate(all_vals), 99)) if all_vals else 1.0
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
        zip(datasets, pairs, strict=True)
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
