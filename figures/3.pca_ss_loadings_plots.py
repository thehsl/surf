#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

plt.rcParams["svg.fonttype"] = "none"

SEED = 0
FIT_SAMPLES = 5000
INDEP_MAPS = (0, 2, 4)
BATCH_SIZE = 50_000
N_HAAR = len(HAAR_HALF_WIDTHS)
SINGLE_FEAT_DIM = 2 * N_HAAR * 6
FEAT_DIM = 2 * SINGLE_FEAT_DIM

DATASETS: tuple[tuple[str, str, str, str, str], ...] = (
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

SITE_SPECS: tuple[tuple[str, str, int, int, int], ...] = (
    ("GT", "GT", 0, 2, 0),
    ("AG", "AG", 1, 3, 1),
)

KERNEL_NAMES: tuple[str, str] = ("detail", "approx")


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


def select_fit_indices(
    n: int,
    rng: np.random.Generator,
    fit_samples: int,
) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.int64)
    perm = rng.permutation(n)
    return perm[: min(n, fit_samples)]


def load_fit_matrix(
    fasta: Path,
    gff: Path,
    fit_samples: int = FIT_SAMPLES,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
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

    pos_items: dict[str, list[tuple[str, int, np.ndarray]]] = {
        n: [] for n, *_ in SITE_SPECS
    }
    neg_items: dict[str, list[tuple[str, int, np.ndarray]]] = {
        n: [] for n, *_ in SITE_SPECS
    }

    for contig, seq_fwd in codes.items():
        txs = tx_by_contig.get(contig)
        if not txs:
            continue
        seq_rev = COMPLEMENT[seq_fwd[::-1]]
        tx_seqs = (seq_fwd, seq_rev)
        pos_masks, gene_masks = build_tx_masks(txs, len(seq_fwd))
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
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    def append_class(
        items: list[tuple[str, int, np.ndarray]],
        cls_id: int,
        pair_offsets: tuple[int, int],
    ) -> None:
        total = sum(len(c) for _, _, c in items)
        if total == 0:
            return
        fit_idx = select_fit_indices(total, rng, fit_samples)
        c_names = np.concatenate(
            [np.full(len(c), ct, dtype=object) for ct, _, c in items]
        )
        s_ids = np.concatenate([np.full(len(c), s, dtype=np.int8) for _, s, c in items])
        coords = np.concatenate([c for _, _, c in items])

        sel_ct = c_names[fit_idx]
        sel_s = s_ids[fit_idx]
        sel_c = coords[fit_idx]
        parts: list[np.ndarray] = []
        for contig in dict.fromkeys(sel_ct):
            seq_fwd = codes[contig]
            m_ct = sel_ct == contig
            for s_idx in (0, 1):
                m = m_ct & (sel_s == s_idx)
                if m.any():
                    tx = seq_fwd if s_idx == 0 else COMPLEMENT[seq_fwd[::-1]]
                    parts.append(extract_features(tx, sel_c[m], pair_offsets))
        if parts:
            xf = np.concatenate(parts, axis=0)
            x_parts.append(xf)
            y_parts.append(np.full(len(xf), cls_id, dtype=np.int8))

    for name, _motif, _off, pos_id, neg_id in SITE_SPECS:
        pair_offsets = (0, 1) if name == "GT" else (-1, 0)
        append_class(pos_items[name], pos_id, pair_offsets)
        append_class(neg_items[name], neg_id, pair_offsets)

    return np.concatenate(x_parts, axis=0), np.concatenate(y_parts)


def feature_metadata() -> tuple[np.ndarray, np.ndarray]:
    scales: list[int] = []
    kernels: list[str] = []
    for _p_idx in range(2):
        for h in HAAR_HALF_WIDTHS:
            for kname in KERNEL_NAMES:
                for _c in range(6):
                    scales.append(h)
                    kernels.append(kname)
    return np.array(scales, dtype=np.int64), np.array(kernels, dtype=object)


def compute_loading_rows(
    datasets: Sequence[tuple[str, str, str, str, str]],
    fit_samples: int = FIT_SAMPLES,
) -> list[dict[str, str | float]]:
    scales, kernels = feature_metadata()
    rows: list[dict[str, str | float]] = []

    for key, code, fasta, gff, _color in datasets:
        x_fit, y_fit = load_fit_matrix(
            Path(fasta),
            Path(gff),
            fit_samples=fit_samples,
            seed=SEED,
        )
        scaler = StandardScaler()
        x_fit_s = scaler.fit_transform(x_fit)
        lda = LinearDiscriminantAnalysis(n_components=2)
        z_fit = np.asarray(lda.fit_transform(x_fit_s, y_fit))
        evr = lda.explained_variance_ratio_
        print(
            f"{key:<12} n={len(x_fit):,}  "
            f"EVR=({evr[0] * 100:.1f}%, {evr[1] * 100:.1f}%)"
        )

        for ld_idx in range(2):
            z_col = z_fit[:, ld_idx]
            z_std = float(np.std(z_col))
            z_norm = (z_col - float(np.mean(z_col))) / max(z_std, 1e-12)
            corr = (x_fit_s.T @ z_norm) / float(len(z_col))
            w2 = corr**2
            w2 /= float(np.sum(w2))
            ld_label = f"LD{ld_idx + 1}"
            for h in HAAR_HALF_WIDTHS:
                rows.append(
                    {
                        "species": key,
                        "code": code,
                        "pc": ld_label,
                        "group": "scale",
                        "category": str(h),
                        "weight": float(w2[scales == h].sum()),
                        "evr": float(evr[ld_idx]),
                    }
                )
            for kname in KERNEL_NAMES:
                rows.append(
                    {
                        "species": key,
                        "code": code,
                        "pc": ld_label,
                        "group": "kernel",
                        "category": kname,
                        "weight": float(w2[kernels == kname].sum()),
                        "evr": float(evr[ld_idx]),
                    }
                )
    return rows


def save_csv(rows: Sequence[dict[str, str | float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["species", "code", "pc", "group", "category", "weight", "evr"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, str | float]]:
    rows: list[dict[str, str | float]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "species": row["species"],
                    "code": row["code"],
                    "pc": row["pc"],
                    "group": row["group"],
                    "category": row["category"],
                    "weight": float(row["weight"]),
                    "evr": float(row["evr"]),
                }
            )
    return rows


def plot_loadings(
    rows: Sequence[dict[str, str | float]],
    datasets: Sequence[tuple[str, str, str, str, str]],
    output: Path,
) -> None:
    lookup: dict[tuple[str, str, str, str], float] = {
        (
            str(r["species"]),
            str(r["pc"]),
            str(r["group"]),
            str(r["category"]),
        ): float(r["weight"])
        for r in rows
    }

    n_sp = len(datasets)
    bar_w = 0.175
    offsets = (np.arange(n_sp) - (n_sp - 1) / 2.0) * bar_w

    scale_cats = [str(h) for h in HAAR_HALF_WIDTHS]
    x_scale = np.arange(len(scale_cats), dtype=np.float64)

    ld_labels = ("LD1", "LD2")
    scale_max = max(
        lookup[(key, ld, "scale", cat)]
        for key, *_ in datasets
        for ld in ld_labels
        for cat in scale_cats
    )
    y_hi = max(0.4, np.ceil(scale_max * 20.0) / 20.0 + 0.02)

    fig, axes = plt.subplots(
        len(ld_labels),
        1,
        figsize=(5.6, 5.2),
        sharex=True,
        sharey=True,
        facecolor="white",
        dpi=220,
    )

    for row_idx, (ax, ld_label) in enumerate(zip(axes, ld_labels, strict=True)):
        ax.set_facecolor("white")
        for sp_idx, (key, code, _fa, _gff, color) in enumerate(datasets):
            vals = [lookup[(key, ld_label, "scale", cat)] for cat in scale_cats]
            ax.bar(
                x_scale + offsets[sp_idx],
                vals,
                width=bar_w,
                facecolor=to_rgba(color, 0.24),
                edgecolor=to_rgba(color, 0.92),
                linewidth=1.15,
                label=rf"$\it{{{code}}}$",
                zorder=3,
            )
        ax.set_ylim(0.0, y_hi)
        ax.set_xlim(-0.55, len(scale_cats) - 0.45)
        ax.tick_params(axis="y", labelsize=9.5, colors="#000000")
        ax.set_ylabel(
            f"{ld_label}\nSquared loadings",
            fontsize=10.5,
            color="#000000",
        )
        ax.set_xticks(x_scale)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#000000")
        ax.spines["bottom"].set_color("#000000")
        ax.grid(axis="y", color="#888888", alpha=0.2, lw=0.6, zorder=1)
        ax.set_axisbelow(True)

        if row_idx == len(ld_labels) - 1:
            ax.set_xticklabels(
                [str(2 * h) for h in HAAR_HALF_WIDTHS], fontsize=10.0, color="#000000"
            )
            ax.tick_params(axis="x", length=0, pad=6)
            ax.set_xlabel("Haar width (bp)", fontsize=10.5, color="#000000")
        else:
            ax.tick_params(axis="x", length=0, labelbottom=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=n_sp,
        frameon=False,
        fontsize=10.5,
        bbox_to_anchor=(0.54, 1.01),
    )

    fig.tight_layout(pad=0.9, rect=(0.0, 0.0, 1.0, 0.94))
    out_svg = output.with_suffix(".svg")
    out_png = output.with_suffix(".png")
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_svg}")
    print(f"wrote {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("lda_ss_4class_loadings"),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("lda_ss_4class_loadings.csv"),
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
    )
    parser.add_argument(
        "--fit-samples",
        type=int,
        default=FIT_SAMPLES,
    )
    args = parser.parse_args()

    if args.from_csv and args.csv.exists():
        rows = load_csv(args.csv)
    else:
        rows = compute_loading_rows(DATASETS, fit_samples=args.fit_samples)
        save_csv(rows, args.csv)
        print(f"wrote {args.csv}")

    plot_loadings(rows, DATASETS, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
