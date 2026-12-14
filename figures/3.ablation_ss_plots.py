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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["svg.fonttype"] = "none"

SEED = 0
FIT_SAMPLES = 5000
EVAL_SAMPLES = 5000
INDEP_MAPS = (0, 2, 4)
BATCH_SIZE = 50_000
N_HAAR = len(HAAR_HALF_WIDTHS)
N_KERNELS = 2 * N_HAAR
FEAT_DIM = N_KERNELS * 6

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

SITE_SPECS: tuple[tuple[str, str, str, int], ...] = (
    ("GT", "Donor (GT)", "GT", 0),
    ("AG", "Acceptor (AG)", "AG", 1),
)


def _without_kernels(drop_idxs: set[int]) -> list[int]:
    cols: list[int] = []
    for ki in range(N_KERNELS):
        if ki not in drop_idxs:
            cols.extend(range(ki * 6, (ki + 1) * 6))
    return cols


ABLATION_GROUPS: tuple[tuple[str, list[int]], ...] = (
    *(
        (f"-H{h}", _without_kernels({2 * i, 2 * i + 1}))
        for i, h in enumerate(HAAR_HALF_WIDTHS)
    ),
    ("-Haar ψ", _without_kernels({2 * i for i in range(N_HAAR)})),
    ("-Haar φ", _without_kernels({2 * i + 1 for i in range(N_HAAR)})),
    ("Full", _without_kernels(set())),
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
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    pos_masks = {
        name: (np.zeros(length, dtype=bool), np.zeros(length, dtype=bool))
        for name, _, _, _ in SITE_SPECS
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
        gene_masks[s_idx][g_lo:g_hi] = True
        for (_, prev_end), (next_start, _) in pairwise(tx_spans):
            if 0 <= prev_end < length:
                pos_masks["GT"][s_idx][prev_end] = True
            if 0 < next_start <= length:
                pos_masks["AG"][s_idx][next_start - 1] = True
    return pos_masks, gene_masks


def extract_features(seq: np.ndarray, positions: np.ndarray) -> np.ndarray:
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

    pad = max(radii) + 1
    padded = np.pad(seq, pad, mode="constant", constant_values=4)
    n = len(positions)
    out = np.empty((n, d), dtype=np.float32)

    for ki, (k, r) in enumerate(zip(kernels, radii, strict=True)):
        off = np.arange(-r, r + 1, dtype=np.int64)
        base = ki * 6
        for start in range(0, n, BATCH_SIZE):
            end = min(n, start + BATCH_SIZE)
            c = positions[start:end] + pad
            win = padded[c[:, None] + off[None, :]]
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
    n_fit = min(fit_samples, max(1, n * 7 // 10))
    n_eval = min(eval_samples, n - n_fit)
    return perm[:n_fit], perm[n_fit : n_fit + n_eval]


def load_binary_site_datasets(
    fasta: Path,
    gff: Path,
    fit_samples: int = FIT_SAMPLES,
    eval_samples: int = EVAL_SAMPLES,
    seed: int = SEED,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    codes = read_fasta(fasta)
    tx_by_contig = read_cds_transcripts(gff)
    motif_tables = {
        name: (
            LUT[np.frombuffer(motif.encode("ascii"), dtype=np.uint8)][None, :],
            np.array([len(motif)], dtype=np.int64),
            center_offset,
        )
        for name, _title, motif, center_offset in SITE_SPECS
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
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for name, _title, _motif, _off in SITE_SPECS:

        def build_split(
            items: list[tuple[str, int, np.ndarray]],
        ) -> tuple[np.ndarray, np.ndarray]:
            total = sum(len(c) for _, _, c in items)
            fit_idx, eval_idx = split_fit_eval(total, rng, fit_samples, eval_samples)
            c_names = np.concatenate(
                [np.full(len(c), ct, dtype=object) for ct, _, c in items]
            )
            s_ids = np.concatenate(
                [np.full(len(c), s, dtype=np.int8) for _, s, c in items]
            )
            coords = np.concatenate([c for _, _, c in items])

            def gather(idxs: np.ndarray) -> np.ndarray:
                sel_ct = c_names[idxs]
                sel_s = s_ids[idxs]
                sel_c = coords[idxs]
                parts = []
                for contig in dict.fromkeys(sel_ct):
                    seq_fwd = codes[contig]
                    m_ct = sel_ct == contig
                    for s_idx in (0, 1):
                        m = m_ct & (sel_s == s_idx)
                        if m.any():
                            tx = seq_fwd if s_idx == 0 else COMPLEMENT[seq_fwd[::-1]]
                            parts.append(extract_features(tx, sel_c[m]))
                return (
                    np.concatenate(parts, axis=0)
                    if parts
                    else np.empty((0, FEAT_DIM), dtype=np.float32)
                )

            return gather(fit_idx), gather(eval_idx)

        X_pos_fit, X_pos_eval = build_split(pos_items[name])
        X_neg_fit, X_neg_eval = build_split(neg_items[name])

        X_fit = np.concatenate([X_pos_fit, X_neg_fit], axis=0)
        y_fit = np.concatenate(
            [
                np.ones(len(X_pos_fit), dtype=np.int8),
                np.zeros(len(X_neg_fit), dtype=np.int8),
            ]
        )
        X_eval = np.concatenate([X_pos_eval, X_neg_eval], axis=0)
        y_eval = np.concatenate(
            [
                np.ones(len(X_pos_eval), dtype=np.int8),
                np.zeros(len(X_neg_eval), dtype=np.int8),
            ]
        )
        result[name] = (X_fit, y_fit, X_eval, y_eval)

    return result


def plot_ablation(
    datasets: Sequence[tuple[str, str, str, str, str]],
    output: Path,
    fit_samples: int = FIT_SAMPLES,
    eval_samples: int = EVAL_SAMPLES,
) -> None:
    n_sp = len(datasets)
    n_grp = len(ABLATION_GROUPS)
    aucs: dict[str, np.ndarray] = {
        site_key: np.zeros((n_sp, n_grp), dtype=np.float64)
        for site_key, _, _, _ in SITE_SPECS
    }

    for sp_idx, (key, _code, fasta, gff, _color) in enumerate(datasets):
        splits = load_binary_site_datasets(
            Path(fasta),
            Path(gff),
            fit_samples=fit_samples,
            eval_samples=eval_samples,
            seed=SEED,
        )
        for site_key, _title, _motif, _off in SITE_SPECS:
            X_fit, y_fit, X_eval, y_eval = splits[site_key]
            row_str = []
            for g_idx, (g_name, cols) in enumerate(ABLATION_GROUPS):
                scaler = StandardScaler()
                Xf = scaler.fit_transform(X_fit[:, cols])
                Xe = scaler.transform(X_eval[:, cols])
                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(Xf, y_fit)
                auc = float(roc_auc_score(y_eval, clf.predict_proba(Xe)[:, 1]))
                aucs[site_key][sp_idx, g_idx] = auc
                row_str.append(f"{g_name}={auc:.4f}")
            print(f"{key:<12} {site_key}: " + "  ".join(row_str))

    fig, axes = plt.subplots(
        1, 2, figsize=(15.5, 4.5), sharey=True, facecolor="white", dpi=220
    )
    x = np.arange(n_grp, dtype=np.float64)
    bar_w = 0.18
    offsets = (np.arange(n_sp) - (n_sp - 1) / 2.0) * bar_w

    for ax_idx, (ax, (site_key, title, _motif, _off)) in enumerate(
        zip(axes, SITE_SPECS, strict=True)
    ):
        ax.set_facecolor("white")
        for sp_idx, (_key, code, _fa, _gff, color) in enumerate(datasets):
            ax.bar(
                x + offsets[sp_idx],
                aucs[site_key][sp_idx],
                width=bar_w,
                facecolor=to_rgba(color, 0.24),
                edgecolor=color,
                linewidth=1.1,
                label=rf"$\it{{{code}}}$",
                zorder=3,
            )
        ax.set_ylim(0.80, 1.00)
        ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
        ax.tick_params(axis="y", labelsize=10, colors="#000000")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [g[0] for g in ABLATION_GROUPS],
            fontsize=8.5,
            color="#000000",
            rotation=30,
            ha="right",
        )
        ax.tick_params(axis="x", length=0, pad=6)
        if ax_idx == 0:
            ax.set_ylabel("AUROC", fontsize=11, color="#000000")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#000000")
        ax.spines["bottom"].set_color("#000000")
        ax.grid(axis="y", color="#888888", alpha=0.2, lw=0.6, zorder=1)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=n_sp,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 1.03),
    )

    fig.tight_layout(pad=1.0, rect=(0.0, 0.0, 1.0, 0.94))
    out_svg = output.with_suffix(".svg")
    out_png = output.with_suffix(".png")
    fig.savefig(out_svg, format="svg", facecolor="white", bbox_inches="tight")
    fig.savefig(out_png, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_svg}")
    print(f"wrote {out_png}")

    delta_groups = ABLATION_GROUPS[:-1]
    x_d = np.arange(len(delta_groups), dtype=np.float64)
    fig, axes = plt.subplots(
        1, 2, figsize=(15.0, 4.5), sharey=False, facecolor="white", dpi=220
    )
    for ax_idx, (ax, (site_key, title, _motif, _off)) in enumerate(
        zip(axes, SITE_SPECS, strict=True)
    ):
        ax.set_facecolor("white")
        deltas = aucs[site_key][:, :-1] - aucs[site_key][:, -1:]
        for sp_idx, (_key, code, _fa, _gff, color) in enumerate(datasets):
            ax.bar(
                x_d + offsets[sp_idx],
                deltas[sp_idx],
                width=bar_w,
                facecolor=to_rgba(color, 0.24),
                edgecolor=color,
                linewidth=1.1,
                label=rf"$\it{{{code}}}$",
                zorder=3,
            )
        ax.axhline(0.0, color="#000000", lw=0.9, zorder=2)
        y_lo = min(-0.042, float(np.min(deltas)) * 1.12)
        ax.set_ylim(y_lo, 0.006 if site_key == "GT" else 0.01)
        ax.tick_params(axis="y", labelsize=10, colors="#000000")
        ax.set_xticks(x_d)
        ax.set_xticklabels(
            [g[0] for g in delta_groups],
            fontsize=8.5,
            color="#000000",
            rotation=30,
            ha="right",
        )
        ax.tick_params(axis="x", length=0, pad=6)
        if ax_idx == 0:
            ax.set_ylabel(r"$\Delta$AUROC (vs. Full)", fontsize=11, color="#000000")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#000000")
        ax.spines["bottom"].set_color("#000000")
        ax.grid(axis="y", color="#888888", alpha=0.2, lw=0.6, zorder=1)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=n_sp,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(pad=1.0, rect=(0.0, 0.0, 1.0, 0.94))
    delta_out = output.with_name(f"{output.stem}_delta")
    fig.savefig(
        delta_out.with_suffix(".svg"),
        format="svg",
        facecolor="white",
        bbox_inches="tight",
    )
    fig.savefig(
        delta_out.with_suffix(".png"), dpi=220, facecolor="white", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"wrote {delta_out.with_suffix('.svg')}")
    print(f"wrote {delta_out.with_suffix('.png')}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("ablation_ss_4species"))
    parser.add_argument("--fit-samples", type=int, default=FIT_SAMPLES)
    parser.add_argument("--eval-samples", type=int, default=EVAL_SAMPLES)
    args = parser.parse_args()
    plot_ablation(
        DATASETS,
        args.output,
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
