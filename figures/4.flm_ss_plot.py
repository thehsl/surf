#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patches

plt.rcParams["svg.fonttype"] = "none"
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DEFAULT_FASTA = Path("data/whole_genome/arabidopsis.fasta")
DEFAULT_GFF = Path("data/whole_genome/arabidopsis.gff3")
DEFAULT_REP_LIST = Path("data/whole_genome/araport11_representative_gene_models.txt")
FLM_CHR = "NC_003070.9"
FLM_GENE_ID = "gene-AT1G77080"
FLM_LOCUS_TAG = "AT1G77080"

INDEP_MAPS = (0, 2, 4)
BATCH_SIZE = 25_000
SINGLE_FEAT_DIM = 2 * len(HAAR_HALF_WIDTHS) * 6
FEAT_DIM = 2 * SINGLE_FEAT_DIM

COLOR_DONOR = "#de600f"
COLOR_ACCEPTOR = "#339cd1"
COLOR_EXON = "#1e293b"
COLOR_UTR = "#94a3b8"


def load_representative_id(rep_list: Path, locus_tag: str) -> str:
    prefix = f"{locus_tag}."
    with open_text(rep_list) as handle:
        for line in handle:
            item = line.strip()
            if item.startswith(prefix):
                return item
    raise ValueError(f"Representative model not found for {locus_tag}")


@dataclass
class TranscriptEntry:
    strand: str = ""
    gene: str = ""
    cds: list[tuple[int, int]] = field(default_factory=list)
    exon: list[tuple[int, int]] = field(default_factory=list)


def parse_chr_annotations(
    gff: Path,
    contig: str,
    target_gene: str,
) -> tuple[dict[str, TranscriptEntry], dict[str, str]]:
    mrna_to_gene: dict[str, str] = {}
    target_orig_ids: dict[str, str] = {}
    transcripts: dict[str, TranscriptEntry] = defaultdict(TranscriptEntry)
    with open_text(gff) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) != 9 or cols[0] != contig:
                continue
            ftype = cols[2]
            a, b = int(cols[3]), int(cols[4])
            strand = cols[6]
            attrs = dict(p.split("=", 1) for p in cols[8].split(";") if "=" in p)
            if ftype == "mRNA":
                tid = unquote(attrs.get("ID", ""))
                gid = unquote(attrs.get("Parent", ""))
                mrna_to_gene[tid] = gid
                if gid == target_gene:
                    orig = unquote(attrs.get("orig_transcript_id", tid))
                    orig_id = orig.removeprefix("gnl|JCVI|mRNA.").removeprefix(
                        "gnl|JCVI|"
                    )
                    target_orig_ids[tid] = orig_id
            elif ftype in ("CDS", "exon"):
                for parent in unquote(attrs.get("Parent", "")).split(","):
                    if not parent:
                        continue
                    entry = transcripts[parent]
                    entry.strand = strand
                    entry.gene = mrna_to_gene.get(parent, "")
                    if ftype == "CDS":
                        entry.cds.append((a - 1, b))
                    else:
                        entry.exon.append((a - 1, b))
    return transcripts, target_orig_ids


def extract_features_144(seq: np.ndarray, positions: np.ndarray) -> np.ndarray:
    n = len(positions)
    if n == 0:
        return np.empty((0, FEAT_DIM), dtype=np.float32)

    kernels = [
        k
        for h in HAAR_HALF_WIDTHS
        for k in (build_haar_dwt_detail(h), build_haar_dwt_approx(h))
    ]
    radii = [len(k) // 2 for k in kernels]
    maps3 = MAPPINGS[:, INDEP_MAPS]

    pad = max(radii) + 2
    padded = np.pad(seq, pad, mode="constant", constant_values=4)
    out = np.empty((n, FEAT_DIM), dtype=np.float32)

    for p_idx, p_off in enumerate((0, 1)):
        col_off = p_idx * SINGLE_FEAT_DIM
        for ki, (k, r) in enumerate(zip(kernels, radii, strict=True)):
            off = np.arange(-r, r + 1, dtype=np.int64)
            base = col_off + ki * 6
            for st in range(0, n, BATCH_SIZE):
                en = min(n, st + BATCH_SIZE)
                c = positions[st:en] + p_off + pad
                win = padded[c[:, None] + off[None, :]]
                resp = np.tensordot(maps3[win], k, axes=([1], [0]))
                out[st:en, base : base + 3] = resp.real.astype(np.float32)
                out[st:en, base + 3 : base + 6] = resp.imag.astype(np.float32)

    return out


def fit_surfboard_predictor(
    seq_fwd: np.ndarray,
    seq_rev: np.ndarray,
    gene_masks: tuple[np.ndarray, np.ndarray],
    pos_masks: tuple[np.ndarray, np.ndarray],
    motif: bytes,
) -> tuple[StandardScaler, LogisticRegression]:
    table = LUT[np.frombuffer(motif, dtype=np.uint8)][None, :]
    lengths = np.array([len(motif)], dtype=np.int64)
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for s_idx, seq in enumerate((seq_fwd, seq_rev)):
        coords = np.flatnonzero(_motif_mask(seq, table, lengths))
        coords = coords[gene_masks[s_idx][coords]]
        x_parts.append(extract_features_144(seq, coords))
        y_parts.append(pos_masks[s_idx][coords].astype(np.int8))
    x_all = np.concatenate(x_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    scaler = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=200, solver="lbfgs")
    clf.fit(scaler.fit_transform(x_all), y_all)
    return scaler, clf


def plot_flm_representative_and_novel(
    fasta: Path,
    gff: Path,
    rep_list: Path,
    output: Path,
) -> None:
    rep_id = load_representative_id(rep_list, FLM_LOCUS_TAG)
    transcripts, flm_orig_ids = parse_chr_annotations(gff, FLM_CHR, FLM_GENE_ID)
    rep_tid = next(tid for tid, oid in flm_orig_ids.items() if oid == rep_id)
    rep_label = f"FLM.{rep_id.split('.')[-1]}"

    codes = read_fasta(fasta)[FLM_CHR]
    chr_len = len(codes)
    seq_rev = COMPLEMENT[codes[::-1]]

    rep_exons_raw = sorted(transcripts[rep_tid].exon)
    rep_cds_raw = sorted(transcripts[rep_tid].cds)
    g_start = rep_exons_raw[0][0]
    g_end = rep_exons_raw[-1][1]
    gene_len = g_end - g_start

    rep_exons = [(a - g_start, b - g_start) for a, b in rep_exons_raw]
    rep_cds = [(a - g_start, b - g_start) for a, b in rep_cds_raw]
    rep_donors = {left for (_, left), _ in pairwise(rep_exons)}
    rep_acceptors = {right - 2 for _, (right, _) in pairwise(rep_exons)}

    pos_gt = (np.zeros(chr_len, dtype=bool), np.zeros(chr_len, dtype=bool))
    pos_ag = (np.zeros(chr_len, dtype=bool), np.zeros(chr_len, dtype=bool))
    gene_mask = (np.zeros(chr_len, dtype=bool), np.zeros(chr_len, dtype=bool))

    for entry in transcripts.values():
        if entry.gene == FLM_GENE_ID:
            continue
        cds = sorted(entry.cds)
        if not cds:
            continue
        strand = entry.strand
        if strand == "+":
            s_idx, spans = 0, cds
        elif strand == "-":
            s_idx, spans = 1, sorted((chr_len - b, chr_len - a) for a, b in cds)
        else:
            continue
        gene_mask[s_idx][spans[0][0] : spans[-1][1]] = True
        for (_, left), (right, _) in pairwise(spans):
            if left + 1 < right:
                pos_gt[s_idx][left] = True
                pos_ag[s_idx][right - 2] = True

    gt_sc, gt_clf = fit_surfboard_predictor(codes, seq_rev, gene_mask, pos_gt, b"GT")
    ag_sc, ag_clf = fit_surfboard_predictor(codes, seq_rev, gene_mask, pos_ag, b"AG")

    flm_seq = codes[g_start:g_end]
    gt_tbl = LUT[np.frombuffer(b"GT", dtype=np.uint8)][None, :]
    ag_tbl = LUT[np.frombuffer(b"AG", dtype=np.uint8)][None, :]
    mlen = np.array([2], dtype=np.int64)

    gt_rel = np.flatnonzero(_motif_mask(flm_seq, gt_tbl, mlen))
    ag_rel = np.flatnonzero(_motif_mask(flm_seq, ag_tbl, mlen))
    gt_scores = gt_clf.decision_function(
        gt_sc.transform(extract_features_144(codes, g_start + gt_rel))
    )
    ag_scores = ag_clf.decision_function(
        ag_sc.transform(extract_features_144(codes, g_start + ag_rel))
    )

    gt_is_rep = np.array([int(p) in rep_donors for p in gt_rel], dtype=bool)
    ag_is_rep = np.array([int(p) in rep_acceptors for p in ag_rel], dtype=bool)
    gt_novel_pos = gt_rel[(~gt_is_rep) & (gt_scores > 0.0)]
    ag_novel_pos = ag_rel[(~ag_is_rep) & (ag_scores > 0.0)]

    fig, ax = plt.subplots(figsize=(10.2, 2.35), facecolor="white", dpi=220)
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(axis="x", colors="#334155", labelsize=9)

    ax.plot(
        [rep_exons[0][0], rep_exons[-1][1]],
        [0.0, 0.0],
        color="#475569",
        linewidth=1.4,
        zorder=1,
    )
    for a, b in rep_exons:
        ax.add_patch(
            patches.Rectangle(
                (a, -0.16), b - a, 0.32, facecolor=COLOR_UTR, edgecolor="none", zorder=2
            )
        )
    for a, b in rep_cds:
        ax.add_patch(
            patches.Rectangle(
                (a, -0.28),
                b - a,
                0.56,
                facecolor=COLOR_EXON,
                edgecolor="none",
                zorder=3,
            )
        )

    y_donor = 0.62
    y_acceptor = 1.02
    for x in gt_novel_pos:
        ax.plot(
            [x, x],
            [0.28, y_donor],
            color=to_rgba(COLOR_DONOR, 0.55),
            linewidth=1.0,
            zorder=4,
        )
    ax.scatter(
        gt_novel_pos,
        np.full(len(gt_novel_pos), y_donor),
        s=58,
        marker="^",
        facecolors=to_rgba(COLOR_DONOR, 0.28),
        edgecolors=COLOR_DONOR,
        linewidths=1.35,
        zorder=5,
    )

    for x in ag_novel_pos:
        ax.plot(
            [x, x],
            [0.28, y_acceptor],
            color=to_rgba(COLOR_ACCEPTOR, 0.55),
            linewidth=1.0,
            zorder=4,
        )
    ax.scatter(
        ag_novel_pos,
        np.full(len(ag_novel_pos), y_acceptor),
        s=52,
        marker="s",
        facecolors=to_rgba(COLOR_ACCEPTOR, 0.28),
        edgecolors=COLOR_ACCEPTOR,
        linewidths=1.35,
        zorder=5,
    )

    ax.set_yticks([0.0])
    ax.set_yticklabels([rep_label], fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.55, 1.32)
    ax.set_xlim(-100, gene_len + 120)
    ax.set_xlabel("Position along FLM (bp)", fontsize=9.8, color="#1e293b")

    handles = [
        Line2D(
            [],
            [],
            marker="^",
            linestyle="",
            markersize=7.5,
            markerfacecolor=to_rgba(COLOR_DONOR, 0.28),
            markeredgecolor=COLOR_DONOR,
            markeredgewidth=1.35,
            label="Novel predicted donor (GT)",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markersize=7.2,
            markerfacecolor=to_rgba(COLOR_ACCEPTOR, 0.28),
            markeredgecolor=COLOR_ACCEPTOR,
            markeredgewidth=1.35,
            label="Novel predicted acceptor (AG)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.0),
    )

    fig.subplots_adjust(left=0.08, right=0.985, top=0.96, bottom=0.31)
    out_svg = output.with_suffix(".svg")
    out_png = output.with_suffix(".png")
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Representative: {rep_id} ({rep_label})")
    print(f"Novel predicted donors (>0): {len(gt_novel_pos)}")
    print(f"Novel predicted acceptors (>0): {len(ag_novel_pos)}")
    print(f"wrote {out_svg}")
    print(f"wrote {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument("--gff", type=Path, default=DEFAULT_GFF)
    parser.add_argument("--rep-list", type=Path, default=DEFAULT_REP_LIST)
    parser.add_argument("--output", type=Path, default=Path("flm_ss_pred"))
    args = parser.parse_args()
    plot_flm_representative_and_novel(args.fasta, args.gff, args.rep_list, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
