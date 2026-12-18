#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

plt.rcParams["svg.fonttype"] = "none"
import numpy as np
from haar import (
    COMPLEMENT,
    HAAR_HALF_WIDTHS,
    LUT,
    MAPPINGS,
    _motif_mask,
    open_text,
)
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from numba import njit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

SEED = 0
MAX_SAMPLES = 100
FIT_SAMPLES = 5000
INDEP_MAPS = (0, 2, 4)
EXTRA_HALF_WIDTH = 8192
ALL_HALF_WIDTHS: tuple[int, ...] = (*HAAR_HALF_WIDTHS, EXTRA_HALF_WIDTH)
BASE_FEAT_DIM = 2 * len(HAAR_HALF_WIDTHS) * 6
EXT_FEAT_DIM = 2 * len(ALL_HALF_WIDTHS) * 6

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


def iter_fasta(path: str | Path) -> Iterator[tuple[str, np.ndarray]]:
    name: str | None = None
    bases = bytearray()
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, LUT[np.frombuffer(bases, np.uint8)]
                    bases = bytearray()
                header = line[1:].split(maxsplit=1)
                if not header:
                    raise ValueError(f"{path}:{line_number}: missing FASTA ID")
                name = header[0]
            elif line:
                if name is None:
                    raise ValueError(f"{path}:{line_number}: expected a FASTA header")
                bases.extend("".join(line.split()).encode("ascii", errors="replace"))
    if name is not None and bases:
        yield name, LUT[np.frombuffer(bases, np.uint8)]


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
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    pos_masks = {
        name: (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
        for name, _, _, _, _ in SITE_SPECS
    }
    gene_masks = (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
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
        for (_, left), (right, _) in pairwise(tx_spans):
            if left >= right:
                continue
            if 0 <= left < length:
                pos_masks["GT"][s_idx][left] = True
            if 0 <= right - 1 < length:
                pos_masks["AG"][s_idx][right - 1] = True
    return pos_masks, gene_masks


@njit
def _count_interval(
    seq: np.ndarray,
    lo: int,
    hi: int,
    m0: int,
    m1: int,
    counts: np.ndarray,
) -> None:
    n = seq.shape[0]
    counts[0] = 0.0
    counts[1] = 0.0
    counts[2] = 0.0
    counts[3] = 0.0
    a = max(lo, 0)
    b = min(hi, n)
    for pos in range(a, b):
        if pos == m0 or pos == m1:
            continue
        code = seq[pos]
        if code < 4:
            counts[code] += 1.0


@njit
def _extract_single_base_features(
    seq: np.ndarray,
    positions: np.ndarray,
    half_widths: np.ndarray,
    mask_off0: int,
    mask_off1: int,
    maps_re: np.ndarray,
    maps_im: np.ndarray,
) -> np.ndarray:
    n = positions.shape[0]
    n_scales = half_widths.shape[0]
    out = np.empty((n, n_scales * 12), dtype=np.float32)
    rl = np.empty(4, dtype=np.float64)
    rr = np.empty(4, dtype=np.float64)
    il = np.empty(4, dtype=np.float64)
    ir = np.empty(4, dtype=np.float64)

    for i in range(n):
        c = positions[i]
        m0 = c + mask_off0
        m1 = c + mask_off1
        for si in range(n_scales):
            h = half_widths[si]
            q = max(h // 2, 1)
            val = 1.0 / math.sqrt(4.0 * h)
            _count_interval(seq, c - h, c, m0, m1, rl)
            _count_interval(seq, c, c + h, m0, m1, rr)
            _count_interval(seq, c - h + q, c + q, m0, m1, il)
            _count_interval(seq, c + q, c + h + q, m0, m1, ir)
            base = si * 12
            for mi in range(3):
                det_re = 0.0
                det_im = 0.0
                app_re = 0.0
                app_im = 0.0
                for b in range(4):
                    dr = val * (rl[b] - rr[b])
                    di = val * (il[b] - ir[b])
                    ar = val * (rl[b] + rr[b])
                    ai = val * (il[b] + ir[b])
                    mr = maps_re[b, mi]
                    mim = maps_im[b, mi]
                    det_re += mr * dr - mim * di
                    det_im += mr * di + mim * dr
                    app_re += mr * ar - mim * ai
                    app_im += mr * ai + mim * ar
                out[i, base + mi] = det_re
                out[i, base + 3 + mi] = det_im
                out[i, base + 6 + mi] = app_re
                out[i, base + 9 + mi] = app_im
    return out


def extract_features(
    seq: np.ndarray,
    positions: np.ndarray,
    mask_offsets: tuple[int, int] = (0, 1),
    half_widths: Sequence[int] = ALL_HALF_WIDTHS,
) -> np.ndarray:
    d = len(half_widths) * 12
    if len(positions) == 0:
        return np.empty((0, d), dtype=np.float32)
    maps3 = MAPPINGS[:4, INDEP_MAPS]
    return _extract_single_base_features(
        seq,
        np.asarray(positions, dtype=np.int64),
        np.asarray(half_widths, dtype=np.int64),
        mask_offsets[0],
        mask_offsets[1],
        np.ascontiguousarray(maps3.real, dtype=np.float64),
        np.ascontiguousarray(maps3.imag, dtype=np.float64),
    )


class Reservoir:
    def __init__(self, capacity: int, feat_dim: int) -> None:
        self.capacity = capacity
        self.keys = np.empty(0, dtype=np.float64)
        self.feats = np.empty((0, feat_dim), dtype=np.float32)

    def update(
        self,
        tx: np.ndarray,
        centers: np.ndarray,
        mask_offsets: tuple[int, int],
        rng: np.random.Generator,
    ) -> None:
        m = len(centers)
        if m == 0:
            return
        if len(self.keys) == self.capacity:
            threshold = float(self.keys[-1])
            n_pick = int(rng.binomial(m, threshold))
            if n_pick == 0:
                return
            pick_idx = rng.choice(m, size=n_pick, replace=False)
            pick_keys = rng.uniform(0.0, threshold, size=n_pick)
        else:
            u = rng.random(m)
            if m > self.capacity:
                pick_idx = np.argpartition(u, self.capacity)[: self.capacity]
            else:
                pick_idx = np.arange(m, dtype=np.int64)
            pick_keys = u[pick_idx]

        new_feats = extract_features(tx, centers[pick_idx], mask_offsets)
        all_keys = np.concatenate((self.keys, pick_keys))
        all_feats = np.concatenate((self.feats, new_feats), axis=0)
        order = np.argsort(all_keys)[: self.capacity]
        self.keys = all_keys[order]
        self.feats = all_feats[order]


def load_4class_dataset(
    fasta: Path,
    gff: Path,
    max_samples: int = MAX_SAMPLES,
    fit_samples: int = FIT_SAMPLES,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tx_by_contig = read_cds_transcripts(gff)
    motif_tables = {
        name: (
            LUT[np.frombuffer(motif.encode("ascii"), dtype=np.uint8)][None, :],
            np.array([len(motif)], dtype=np.int64),
            center_offset,
            pos_id,
            neg_id,
            (0, 1) if name == "GT" else (-1, 0),
        )
        for name, motif, center_offset, pos_id, neg_id in SITE_SPECS
    }

    cap = fit_samples + max_samples
    reservoirs = {cls_id: Reservoir(cap, EXT_FEAT_DIM) for cls_id in range(4)}
    rng = np.random.default_rng(seed)

    for contig, seq_fwd in iter_fasta(fasta):
        txs = tx_by_contig.get(contig)
        if not txs:
            continue
        seq_rev = COMPLEMENT[seq_fwd[::-1]]
        tx_seqs = (seq_fwd, seq_rev)
        pos_masks, gene_masks = build_tx_masks(txs, len(seq_fwd))
        for name, (
            table,
            lengths,
            center_offset,
            pos_id,
            neg_id,
            mask_offsets,
        ) in motif_tables.items():
            for s_idx, tx in enumerate(tx_seqs):
                centers = (
                    np.flatnonzero(_motif_mask(tx, table, lengths)) + center_offset
                )
                is_pos = pos_masks[name][s_idx][centers]
                is_neg = gene_masks[s_idx][centers] & ~is_pos
                if is_pos.any():
                    reservoirs[pos_id].update(tx, centers[is_pos], mask_offsets, rng)
                if is_neg.any():
                    reservoirs[neg_id].update(tx, centers[is_neg], mask_offsets, rng)

    x_fit_parts: list[np.ndarray] = []
    y_fit_parts: list[np.ndarray] = []
    x_eval_parts: list[np.ndarray] = []
    y_eval_parts: list[np.ndarray] = []

    for cls_id in (2, 0, 3, 1):
        feats = reservoirs[cls_id].feats
        n = len(feats)
        if n == 0:
            continue
        perm = rng.permutation(n)
        if n >= fit_samples + max_samples:
            n_fit, n_eval = fit_samples, max_samples
        else:
            n_fit = min(
                fit_samples, max(1, n * fit_samples // (fit_samples + max_samples))
            )
            n_eval = min(max_samples, n - n_fit)
        xf = feats[perm[:n_fit]]
        xe = feats[perm[n_fit : n_fit + n_eval]]
        if len(xf):
            x_fit_parts.append(xf)
            y_fit_parts.append(np.full(len(xf), cls_id, dtype=np.int8))
        if len(xe):
            x_eval_parts.append(xe)
            y_eval_parts.append(np.full(len(xe), cls_id, dtype=np.int8))

    return (
        np.concatenate(x_fit_parts, axis=0),
        np.concatenate(y_fit_parts),
        np.concatenate(x_eval_parts, axis=0),
        np.concatenate(y_eval_parts),
    )


def save_lda_figure(
    species_data: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_dims: int,
    output: Path,
) -> None:
    n_sp = len(species_data)
    fig, axes = plt.subplots(
        1, n_sp, figsize=(3.8 * n_sp, 4.1), facecolor="white", dpi=220, squeeze=False
    )

    for col, (key, x_fit_all, y_fit, x_eval_all, y_eval) in enumerate(species_data):
        x_fit = x_fit_all[:, :n_dims]
        x_eval = x_eval_all[:, :n_dims]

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
            f"[{n_dims}D] {key}: fit={len(y_fit):,}, eval={len(y_eval):,} "
            f"(pos={n_pos:,}, neg={n_neg:,}), "
            f"evr=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)",
            flush=True,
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
    print(f"wrote {out_svg}", flush=True)
    print(f"wrote {out_png}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-72", type=Path, default=Path("lda_ss_72d"))
    parser.add_argument("--output-84", type=Path, default=Path("lda_ss_84d"))
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--fit-samples", type=int, default=FIT_SAMPLES)
    args = parser.parse_args()

    species_data: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for key, _disp, fasta, gff in DATASETS:
        x_fit, y_fit, x_eval, y_eval = load_4class_dataset(
            Path(fasta),
            Path(gff),
            max_samples=args.max_samples,
            fit_samples=args.fit_samples,
            seed=SEED,
        )
        species_data.append((key, x_fit, y_fit, x_eval, y_eval))

    save_lda_figure(species_data, BASE_FEAT_DIM, args.output_72)
    save_lda_figure(species_data, EXT_FEAT_DIM, args.output_84)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
