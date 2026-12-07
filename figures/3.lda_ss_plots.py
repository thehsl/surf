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
from cwt import LUT, MAPPINGS, W0, _motif_mask, build_kernel, open_text, read_fasta
from matplotlib.lines import Line2D
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 0
MAX_SAMPLES = 1000
INDEP_MAPS = (0, 2, 4)
BATCH_SIZE = 50_000

DATASETS: tuple[tuple[str, str, str, str], ...] = (
    ("arabidopsis", "A. thaliana", "data/truth.arabidopsis.chr5.fasta", "data/truth.arabidopsis.chr5.gff3"),
    ("rice", "O. sativa", "data/truth.rice.chr5.fasta", "data/truth.rice.chr5.gff3"),
    ("celegans", "C. elegans", "data/truth.elegans.chrI.fasta", "data/truth.elegans.chrI.gff3"),
    ("human", "H. sapiens", "data/truth.human.chr21.fasta", "data/truth.human.chr21.gff3"),
    ("mouse", "M. musculus", "data/truth.mouse.chr19.fasta", "data/truth.mouse.chr19.gff3"),
)

# (name, motif, strand, center_offset, cls_id)
SITE_SPECS: tuple[tuple[str, str, int, int, int], ...] = (
    ("GT", "GT", 0, 0, 1),
    ("AC", "AC", 1, 1, 2),
    ("AG", "AG", 0, 1, 3),
    ("CT", "CT", 1, 0, 4),
)

CLASS_STYLES: tuple[tuple[int, str, str, str, int, float, float], ...] = (
    (0, "negative", "#b8bec8", "o", 1, 0.20, 3.5),
    (1, "donor (+)", "#de600f", "^", 3, 0.55, 6.0),
    (2, "donor (-)", "#d5206d", "v", 3, 0.55, 6.0),
    (3, "acceptor (+)", "#339cd1", "s", 3, 0.55, 6.0),
    (4, "acceptor (-)", "#169243", "D", 3, 0.55, 6.0),
)


def read_cds_transcripts(path: str | Path) -> list[tuple[str, str, list[tuple[int, int]]]]:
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
            for piece in attributes.split(";"):
                if piece.startswith("Parent="):
                    for parent in piece[7:].split(","):
                        if parent:
                            entry = transcripts[unquote(parent)]
                            entry["seqid"] = seqid
                            entry["strand"] = strand
                            cds_list = entry["cds"]
                            assert isinstance(cds_list, list)
                            cds_list.append((int(a) - 1, int(b)))
    out: list[tuple[str, str, list[tuple[int, int]]]] = []
    for entry in transcripts.values():
        cds_list = entry["cds"]
        assert isinstance(cds_list, list)
        if cds_list:
            out.append((str(entry["seqid"]), str(entry["strand"]), sorted(cds_list)))
    return out


def build_masks(
    transcripts: list[tuple[str, str, list[tuple[int, int]]]],
    contig: str,
    length: int,
) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    pos_masks = {name: np.zeros(length, dtype=bool) for name, _, _, _, _ in SITE_SPECS}
    gene_masks = (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
    for seqid, strand, spans in transcripts:
        if seqid != contig or strand not in ("+", "-"):
            continue
        s_idx = 0 if strand == "+" else 1
        g_lo = max(0, spans[0][0])
        g_hi = min(length, spans[-1][1])
        if g_hi > g_lo:
            gene_masks[s_idx][g_lo:g_hi] = True
        for (_, left), (right, _) in pairwise(spans):
            if left >= right:
                continue
            if strand == "+":
                if 0 <= left < length:
                    pos_masks["GT"][left] = True
                if 0 <= right - 1 < length:
                    pos_masks["AG"][right - 1] = True
            else:
                if 0 <= right - 1 < length:
                    pos_masks["AC"][right - 1] = True
                if 0 <= left < length:
                    pos_masks["CT"][left] = True
    return pos_masks, gene_masks


def extract_sym30_forward(seq: np.ndarray, positions: np.ndarray) -> np.ndarray:
    k2, k3 = build_kernel(2.0, W0), build_kernel(3.0, W0)
    r2, r3 = len(k2) // 2, len(k3) // 2
    k2_rev, k3_rev = k2[::-1], k3[::-1]
    off2 = np.arange(-r2, r2 + 1, dtype=np.int64)
    off3 = np.arange(-r3, r3 + 1, dtype=np.int64)
    maps3 = MAPPINGS[:, INDEP_MAPS]

    pad = r3 + 1
    padded = np.pad(seq, pad, mode="constant", constant_values=4)
    n = len(positions)
    out = np.empty((n, 30), dtype=np.float32)

    for start in range(0, n, BATCH_SIZE):
        end = min(n, start + BATCH_SIZE)
        pos_b = positions[start:end]

        def eval_3maps(k_rev: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c = pos_b + pad
            win = padded[c[:, None] + off[None, :]]
            resp = np.tensordot(maps3[win], k_rev, axes=([1], [0]))
            return resp.real.astype(np.float32), resp.imag.astype(np.float32)

        re2, im2 = eval_3maps(k2_rev, off2)
        re3, im3 = eval_3maps(k3_rev, off3)
        e2 = re2 * re2 + im2 * im2
        e3 = re3 * re3 + im3 * im3
        inv_a2 = np.where(e2 > 1e-12, 1.0 / np.sqrt(np.maximum(e2, 1e-12)), 0.0).astype(np.float32)
        inv_a3 = np.where(e3 > 1e-12, 1.0 / np.sqrt(np.maximum(e3, 1e-12)), 0.0).astype(np.float32)

        out[start:end, 0:3] = re2
        out[start:end, 3:6] = im2
        out[start:end, 6:9] = re3
        out[start:end, 9:12] = im3
        out[start:end, 12:15] = e2
        out[start:end, 15:18] = e3
        out[start:end, 18:21] = re2 * inv_a2
        out[start:end, 21:24] = im2 * inv_a2
        out[start:end, 24:27] = re3 * inv_a3
        out[start:end, 27:30] = im3 * inv_a3

    return out


def load_5class_dataset(
    fasta: Path,
    gff: Path,
    max_samples: int = MAX_SAMPLES,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    codes = read_fasta(fasta)
    contig = next(iter(codes))
    seq = codes[contig]
    pos_masks, gene_masks = build_masks(read_cds_transcripts(gff), contig, len(seq))

    rng = np.random.default_rng(seed)
    coord_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []

    for name, motif, strand, center_offset, cls_id in SITE_SPECS:
        motif_bytes = motif.encode("ascii")
        table = LUT[np.frombuffer(motif_bytes, dtype=np.uint8)][None, :]
        lengths = np.array([len(motif_bytes)], dtype=np.int64)
        centers = np.flatnonzero(_motif_mask(seq, table, lengths)) + center_offset

        is_pos = pos_masks[name][centers]
        is_neg = gene_masks[strand][centers] & ~is_pos

        pos_c = centers[is_pos]
        neg_c = centers[is_neg]
        if len(pos_c) > max_samples:
            pos_c = rng.choice(pos_c, size=max_samples, replace=False)
        if len(neg_c) > max_samples:
            neg_c = rng.choice(neg_c, size=max_samples, replace=False)
        if len(pos_c):
            coord_parts.append(pos_c)
            label_parts.append(np.full(len(pos_c), cls_id, dtype=np.int8))
        if len(neg_c):
            coord_parts.append(neg_c)
            label_parts.append(np.zeros(len(neg_c), dtype=np.int8))

    coords = np.concatenate(coord_parts)
    y = np.concatenate(label_parts)
    X = extract_sym30_forward(seq, coords)
    return X, y


def plot_species(
    datasets: Sequence[tuple[str, str, str, str]],
    output: Path,
    max_samples: int = MAX_SAMPLES,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), facecolor="white", dpi=220)
    flat_axes = axes.ravel()

    for idx, (key, disp, fasta, gff) in enumerate(datasets):
        ax = flat_axes[idx]
        X, y = load_5class_dataset(Path(fasta), Path(gff), max_samples=max_samples, seed=SEED)
        X_s = StandardScaler().fit_transform(X)

        lda = LinearDiscriminantAnalysis(
            n_components=2,
            priors=[0.2, 0.2, 0.2, 0.2, 0.2],
        )
        emb = lda.fit_transform(X_s, y)
        acc = float(accuracy_score(y, lda.predict(X_s)))
        sil = float(silhouette_score(emb, y, sample_size=min(5000, len(y)), random_state=SEED))
        var = lda.explained_variance_ratio_
        n_pos = int((y > 0).sum())
        n_neg = int((y == 0).sum())
        print(
            f"{key}: n={len(y):,} (pos={n_pos:,}, neg={n_neg:,}), "
            f"LD1={var[0]*100:.1f}%, LD2={var[1]*100:.1f}%, "
            f"acc={acc*100:.1f}%, sil={sil:.3f}"
        )

        ax.set_facecolor("white")
        for cls_id, _label, color, marker, zo, alpha, pt_s in CLASS_STYLES:
            sel = y == cls_id
            if sel.any():
                ax.scatter(
                    emb[sel, 0],
                    emb[sel, 1],
                    c=color,
                    marker=marker,
                    s=pt_s,
                    alpha=alpha,
                    linewidths=0,
                    zorder=zo,
                    rasterized=True,
                )
        ax.set_title(f"{disp}  (sil={sil:.3f})", fontsize=11, fontstyle="italic", color="#000000")
        ax.set_xticks([])
        ax.set_yticks([])

    legend_ax = flat_axes[len(datasets)]
    legend_ax.axis("off")
    handles = [
        Line2D([], [], marker=marker, linestyle="", markersize=8, color=color, label=label)
        for _cls, label, color, marker, _zo, _a, _s in CLASS_STYLES
    ]
    legend_ax.legend(handles=handles, loc="center", frameon=False, fontsize=12)

    fig.tight_layout(pad=0.8)
    out_png = output.with_suffix(".png")
    fig.savefig(out_png, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("lda_ss_5class"))
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    args = parser.parse_args()

    plot_species(DATASETS, args.output, max_samples=args.max_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
