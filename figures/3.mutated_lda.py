#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from haar import (
    COMPLEMENT,
    HAAR_HALF_WIDTHS,
    LUT,
    MAPPINGS,
    _motif_mask,
    build_haar_dwt_approx,
    build_haar_dwt_detail,
    open_text,
    read_fasta,
)
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

plt.rcParams["svg.fonttype"] = "none"

SEED = 0
MAX_SAMPLES = 100
FIT_SAMPLES = 5000
INDEP_MAPS = (0, 2, 4)
BATCH_SIZE = 50_000
SINGLE_FEAT_DIM = 2 * len(HAAR_HALF_WIDTHS) * 6
FEAT_DIM = 2 * SINGLE_FEAT_DIM

DATASETS: tuple[tuple[str, str, str, str], ...] = (
    (
        "arabidopsis",
        "A. thaliana",
        "data/whole_genome/arabidopsis.fasta",
        "data/whole_genome/arabidopsis.gff3",
    ),
    (
        "human",
        "H. sapiens",
        "data/whole_genome/human.fasta",
        "data/whole_genome/human.gff3",
    ),
)

SITE_SPECS: tuple[tuple[str, str, int, int, int], ...] = (
    ("GT", "GT", 0, 2, 0),
    ("AG", "AG", 1, 3, 1),
)

CLASS_STYLES: tuple[tuple[int, str, str, str, int, float, float], ...] = (
    (0, "donor neg", "#d5206d", "o", 1, 1.0, 56.0),
    (1, "acceptor neg", "#169243", "o", 1, 1.0, 56.0),
    (2, "donor", "#de600f", "^", 3, 1.0, 96.0),
    (3, "acceptor", "#339cd1", "D", 3, 1.0, 96.0),
)


def read_cds_transcripts(
    path: str | Path,
) -> dict[str, list[tuple[str, list[tuple[int, int]]]]]:
    transcripts: dict[str, dict[str, object]] = defaultdict(
        lambda: {"seqid": "", "strand": "", "cds": []}
    )
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 9 or fields[2] != "CDS":
                continue
            seqid, _, _, a, b, _, strand, _, attributes = fields
            a_i, b_i = int(a), int(b)
            if a_i > b_i:
                continue
            for piece in attributes.split(";"):
                if piece.startswith("Parent="):
                    for parent in piece[7:].split(","):
                        if parent:
                            entry = transcripts[unquote(parent)]
                            entry["seqid"] = seqid
                            entry["strand"] = strand
                            cds_list = entry["cds"]
                            assert isinstance(cds_list, list)
                            cds_list.append((a_i - 1, b_i))
    by_contig: dict[str, list[tuple[str, list[tuple[int, int]]]]] = defaultdict(list)
    for entry in transcripts.values():
        cds_list = entry["cds"]
        assert isinstance(cds_list, list)
        if cds_list:
            by_contig[str(entry["seqid"])].append(
                (str(entry["strand"]), sorted(cds_list))
            )
    return by_contig


def build_tx_masks(
    transcripts: list[tuple[str, list[tuple[int, int]]]],
    length: int,
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    pos_masks = {
        name: (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
        for name, _, _, _, _ in SITE_SPECS
    }
    gene_masks = (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
    intron_masks = (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
    protected_masks = (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))

    for strand, spans in transcripts:
        if strand not in ("+", "-"):
            continue
        if strand == "+":
            s_idx = 0
            tx_spans = spans
        else:
            s_idx = 1
            tx_spans = sorted((length - b, length - a) for a, b in spans)
        g_lo = max(0, tx_spans[0][0])
        g_hi = min(length, tx_spans[-1][1])
        if g_hi > g_lo:
            gene_masks[s_idx][g_lo:g_hi] = True
        for lo, hi in tx_spans:
            c_lo = max(0, lo)
            c_hi = min(length, hi)
            if c_hi > c_lo:
                protected_masks[s_idx][c_lo:c_hi] = True
        for (_, left), (right, _) in pairwise(tx_spans):
            if left >= right:
                continue
            if 0 <= left < length:
                pos_masks["GT"][s_idx][left] = True
                protected_masks[s_idx][left : min(length, left + 2)] = True
            if 0 <= right - 1 < length:
                pos_masks["AG"][s_idx][right - 1] = True
                protected_masks[s_idx][max(0, right - 2) : min(length, right)] = True
            i_lo = max(0, left + 2)
            i_hi = min(length, right - 2)
            if i_hi > i_lo:
                intron_masks[s_idx][i_lo:i_hi] = True

    return pos_masks, gene_masks, intron_masks, protected_masks


def shuffle_intron_interiors(
    seq: np.ndarray,
    intron_mask: np.ndarray,
    protected_mask: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    mut = seq.copy()
    mutable = intron_mask & ~protected_mask
    if not mutable.any():
        return mut
    padded = np.concatenate(([False], mutable, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    for lo, hi in zip(starts, ends, strict=True):
        span = int(hi - lo)
        if span > 1:
            mut[lo:hi] = mut[lo:hi][rng.permutation(span)]
    return mut


def extract_features(
    seq: np.ndarray,
    positions: np.ndarray,
    pair_offsets: tuple[int, int] = (0, 1),
) -> np.ndarray:
    d = FEAT_DIM
    if len(positions) == 0:
        return np.empty((0, d), dtype=np.float32)

    kernels = [
        k
        for h in HAAR_HALF_WIDTHS
        for k in (build_haar_dwt_detail(h), build_haar_dwt_approx(h))
    ]
    radii = [len(k) // 2 for k in kernels]
    maps3 = MAPPINGS[:, INDEP_MAPS]

    pad = max(radii) + max(abs(pair_offsets[0]), abs(pair_offsets[1])) + 1
    padded = np.pad(seq, pad, mode="constant", constant_values=4)
    n = len(positions)
    out = np.empty((n, d), dtype=np.float32)

    for p_idx, p_off in enumerate(pair_offsets):
        col_off = p_idx * SINGLE_FEAT_DIM
        mask_rel = (pair_offsets[0] - p_off, pair_offsets[1] - p_off)
        for ki, (k, r) in enumerate(zip(kernels, radii, strict=True)):
            off = np.arange(-r, r + 1, dtype=np.int64)
            is_dinuc = (off == mask_rel[0]) | (off == mask_rel[1])
            base = col_off + ki * 6
            for start in range(0, n, BATCH_SIZE):
                end = min(n, start + BATCH_SIZE)
                c = positions[start:end] + p_off + pad
                win = padded[c[:, None] + off[None, :]].copy()
                win[:, is_dinuc] = 4
                resp = np.tensordot(maps3[win], k, axes=([1], [0]))
                out[start:end, base : base + 3] = resp.real.astype(np.float32)
                out[start:end, base + 3 : base + 6] = resp.imag.astype(np.float32)

    return out


def split_fit_eval(
    n: int,
    rng: np.random.Generator,
    fit_samples: int,
    eval_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    perm = rng.permutation(n)
    if n >= fit_samples + eval_samples:
        return perm[:fit_samples], perm[fit_samples : fit_samples + eval_samples]
    n_fit = min(fit_samples, max(1, n * fit_samples // (fit_samples + eval_samples)))
    n_eval = min(eval_samples, n - n_fit)
    return perm[:n_fit], perm[n_fit : n_fit + n_eval]


def load_shuffled_4class_dataset(
    fasta: Path,
    gff: Path,
    max_samples: int = MAX_SAMPLES,
    fit_samples: int = FIT_SAMPLES,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    codes = read_fasta(fasta)
    tx_by_contig = read_cds_transcripts(gff)
    motif_tables = {
        name: (
            LUT[np.frombuffer(motif.encode("ascii"), dtype=np.uint8)][None, :],
            np.array([len(motif)], dtype=np.int64),
            center_offset,
        )
        for name, motif, center_offset, _pos_id, _neg_id in SITE_SPECS
    }

    strand_seqs: dict[tuple[str, int], np.ndarray] = {}
    pos_items: dict[str, list[tuple[str, int, np.ndarray]]] = {
        n: [] for n, *_ in SITE_SPECS
    }
    neg_items: dict[str, list[tuple[str, int, np.ndarray]]] = {
        n: [] for n, *_ in SITE_SPECS
    }
    mut_rng = np.random.default_rng(seed + 101)

    for contig, seq_fwd in codes.items():
        txs = tx_by_contig.get(contig)
        if not txs:
            continue
        seq_rev = COMPLEMENT[seq_fwd[::-1]]
        raw_seqs = (seq_fwd, seq_rev)
        pos_masks, gene_masks, intron_masks, protected_masks = build_tx_masks(
            txs, len(seq_fwd)
        )
        tx_seqs: list[np.ndarray] = []
        for s_idx, raw_tx in enumerate(raw_seqs):
            tx = shuffle_intron_interiors(
                raw_tx, intron_masks[s_idx], protected_masks[s_idx], mut_rng
            )
            tx_seqs.append(tx)
            strand_seqs[(contig, s_idx)] = tx

        for name, (table, lengths, center_offset) in motif_tables.items():
            for s_idx, tx in enumerate(tx_seqs):
                centers = (
                    np.flatnonzero(_motif_mask(tx, table, lengths)) + center_offset
                )
                is_pos = pos_masks[name][s_idx][centers]
                is_neg = gene_masks[s_idx][centers] & ~is_pos
                if is_pos.any():
                    pos_items[name].append((contig, s_idx, centers[is_pos]))
                if is_neg.any():
                    neg_items[name].append((contig, s_idx, centers[is_neg]))

    rng = np.random.default_rng(seed)
    x_fit_parts: list[np.ndarray] = []
    y_fit_parts: list[np.ndarray] = []
    x_eval_parts: list[np.ndarray] = []
    y_eval_parts: list[np.ndarray] = []

    def append_class(
        items: list[tuple[str, int, np.ndarray]],
        cls_id: int,
        pair_offsets: tuple[int, int],
    ) -> None:
        total = sum(len(c) for _, _, c in items)
        if total == 0:
            return
        fit_idx, eval_idx = split_fit_eval(total, rng, fit_samples, max_samples)
        c_names = np.concatenate(
            [np.full(len(c), ct, dtype=object) for ct, _, c in items]
        )
        s_ids = np.concatenate([np.full(len(c), s, dtype=np.int8) for _, s, c in items])
        coords = np.concatenate([c for _, _, c in items])

        def gather(idxs: np.ndarray) -> np.ndarray:
            sel_ct = c_names[idxs]
            sel_s = s_ids[idxs]
            sel_c = coords[idxs]
            parts: list[np.ndarray] = []
            for contig in dict.fromkeys(sel_ct):
                m_ct = sel_ct == contig
                for s_idx in (0, 1):
                    m = m_ct & (sel_s == s_idx)
                    if m.any():
                        parts.append(
                            extract_features(
                                strand_seqs[(contig, s_idx)], sel_c[m], pair_offsets
                            )
                        )
            return (
                np.concatenate(parts, axis=0)
                if parts
                else np.empty((0, FEAT_DIM), dtype=np.float32)
            )

        xf = gather(fit_idx)
        xe = gather(eval_idx)
        if len(xf):
            x_fit_parts.append(xf)
            y_fit_parts.append(np.full(len(xf), cls_id, dtype=np.int8))
        if len(xe):
            x_eval_parts.append(xe)
            y_eval_parts.append(np.full(len(xe), cls_id, dtype=np.int8))

    for name, _motif, _off, pos_cls_id, neg_cls_id in SITE_SPECS:
        pair_offsets = (0, 1) if name == "GT" else (-1, 0)
        append_class(pos_items[name], pos_cls_id, pair_offsets)
        append_class(neg_items[name], neg_cls_id, pair_offsets)

    return (
        np.concatenate(x_fit_parts, axis=0),
        np.concatenate(y_fit_parts),
        np.concatenate(x_eval_parts, axis=0),
        np.concatenate(y_eval_parts),
    )


def plot_species(
    datasets: Sequence[tuple[str, str, str, str]],
    output: Path,
    max_samples: int = MAX_SAMPLES,
    fit_samples: int = FIT_SAMPLES,
) -> None:
    n_sp = len(datasets)
    fig, axes = plt.subplots(
        1,
        n_sp,
        figsize=(3.8 * n_sp, 4.1),
        facecolor="white",
        dpi=220,
        squeeze=False,
    )

    for col, (key, _disp, fasta, gff) in enumerate(datasets):
        x_fit, y_fit, x_eval, y_eval = load_shuffled_4class_dataset(
            Path(fasta),
            Path(gff),
            max_samples=max_samples,
            fit_samples=fit_samples,
            seed=SEED,
        )
        scaler = StandardScaler()
        x_fit_s = scaler.fit_transform(x_fit)
        x_eval_s = scaler.transform(x_eval)

        lda = LinearDiscriminantAnalysis(n_components=2)
        lda.fit(x_fit_s, y_fit)
        emb = np.asarray(lda.transform(x_eval_s))
        if emb[y_eval == 2, 0].mean() > emb[y_eval == 3, 0].mean():
            emb[:, 0] = -emb[:, 0]
        if emb[y_eval == 2, 1].mean() < emb[y_eval == 0, 1].mean():
            emb[:, 1] = -emb[:, 1]
        evr = lda.explained_variance_ratio_
        n_pos = int((y_eval >= 2).sum())
        n_neg = int((y_eval < 2).sum())
        print(
            f"{key}: fit={len(y_fit):,}, eval={len(y_eval):,} "
            f"(pos={n_pos:,}, neg={n_neg:,}), "
            f"evr=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)"
        )

        ax = axes[0, col]
        ax.set_facecolor("white")
        for cls_id, _label, color, marker, zo, _alpha, pt_s in CLASS_STYLES:
            sel = y_eval == cls_id
            if sel.any():
                ax.scatter(
                    emb[sel, 0],
                    emb[sel, 1],
                    facecolors=to_rgba(color, 0.24),
                    marker=marker,
                    s=pt_s * 0.65,
                    edgecolors=to_rgba(color, 0.9),
                    linewidths=1.1,
                    zorder=zo,
                )
        ax.set_xlabel(f"LD1 ({evr[0] * 100:.1f}%)", fontsize=9)
        ax.set_ylabel(f"LD2 ({evr[1] * 100:.1f}%)", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            markersize=9,
            markerfacecolor=to_rgba(color, 0.24),
            markeredgecolor=to_rgba(color, 0.9),
            markeredgewidth=1.3,
            label=label,
        )
        for _cls, label, color, marker, _zo, _a, _s in CLASS_STYLES
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(CLASS_STYLES),
        frameon=False,
        fontsize=12,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.tight_layout(pad=0.8, rect=(0.0, 0.08, 1.0, 1.0))
    out_svg = output.with_suffix(".svg")
    out_png = output.with_suffix(".png")
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_svg}")
    print(f"wrote {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("mutated_lda"))
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--fit-samples", type=int, default=FIT_SAMPLES)
    args = parser.parse_args()

    plot_species(
        DATASETS,
        args.output,
        max_samples=args.max_samples,
        fit_samples=args.fit_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
