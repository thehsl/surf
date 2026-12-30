#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _plot import SITE_KEYS, SPECIES_5, save_fig, style_axis

SPECIES_COLORS: dict[str, str] = {code: color for _, code, _, _, color in SPECIES_5}
SPECIES_ORDER: tuple[str, ...] = tuple(code for _, code, _, _, _ in SPECIES_5)


def _attr_values(attrs: str, key: str) -> list[str]:
    for item in attrs.split(";"):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        if k.strip() == key:
            return [x.strip() for x in v.split(",") if x.strip()]
    return []


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def read_gff3_truth(
    gff_path: Path,
) -> tuple[set[tuple[str, str, int]], set[tuple[str, str, int]]]:
    skip: set[str] = set()
    txs: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    with gff_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            t = raw.strip()
            if t.startswith("##FASTA"):
                break
            if not t or t.startswith("#"):
                continue
            cols = t.split("\t")
            if len(cols) != 9:
                continue
            feat = cols[2]
            if feat in ("gene", "pseudogene"):
                skip.update(_attr_values(cols[8], "ID"))
            elif feat == "exon" and cols[6] in ("+", "-"):
                s, e = int(cols[3]), int(cols[4])
                if 1 <= s <= e:
                    for parent in _attr_values(cols[8], "Parent"):
                        txs[(cols[0], parent, cols[6])].append((s, e))
    donors: set[tuple[str, str, int]] = set()
    acceptors: set[tuple[str, str, int]] = set()
    for (seqid, parent, strand), spans in txs.items():
        if parent in skip or len(spans) < 2:
            continue
        merged = _merge_spans(spans)
        for (_a_s, a_e), (b_s, _b_e) in pairwise(merged):
            if b_s < a_e + 3:
                continue
            if strand == "+":
                donors.add((seqid, "+", a_e))
                acceptors.add((seqid, "+", b_s - 3))
            else:
                donors.add((seqid, "-", b_s - 3))
                acceptors.add((seqid, "-", a_e))
    return donors, acceptors


def read_bed_scores(
    bed_path: Path,
) -> tuple[dict[tuple[str, str, int], float], dict[tuple[str, str, int], float]]:
    donors: dict[tuple[str, str, int], float] = {}
    acceptors: dict[tuple[str, str, int], float] = {}
    with bed_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            t = raw.strip()
            if not t or t.startswith("#"):
                continue
            cols = t.split("\t")
            if len(cols) < 6:
                continue
            key = (cols[0], cols[5], int(cols[1]))
            score = float(cols[4])
            target = donors if cols[3] == "donor" else acceptors
            prev = target.get(key)
            if prev is None or score > prev:
                target[key] = score
    return donors, acceptors


def compute_pr_curve(
    truth: set[tuple[str, str, int]],
    preds: dict[tuple[str, str, int], float],
    max_points: int = 400,
) -> tuple[np.ndarray, np.ndarray, float, tuple[float, float]]:
    n_pos = len(truth)
    if n_pos == 0 or not preds:
        return np.array([0.0]), np.array([1.0]), 0.0, (0.0, 0.0)
    items = sorted(preds.items(), key=lambda kv: kv[1], reverse=True)
    scores = np.fromiter((s for _, s in items), dtype=np.float64, count=len(items))
    is_tp = np.fromiter(
        (1 if k in truth else 0 for k, _ in items), dtype=np.int64, count=len(items)
    )
    tp_cum = np.cumsum(is_tp)
    pred_cum = np.arange(1, len(items) + 1, dtype=np.float64)
    distinct = np.flatnonzero(np.diff(scores))
    end_idx = np.append(distinct, len(scores) - 1)
    tp_u = tp_cum[end_idx]
    pred_u = pred_cum[end_idx]
    rec = tp_u / float(n_pos)
    prec = tp_u / pred_u
    rec_full = np.concatenate(([0.0], rec))
    prec_full = np.concatenate(([1.0], prec))
    pr_auc = float(np.sum(np.diff(rec_full) * prec))
    mask05 = scores >= 0.5
    n05 = int(mask05.sum())
    if n05 > 0:
        tp05 = int(is_tp[:n05].sum())
        op = (tp05 / float(n_pos), tp05 / float(n05))
    else:
        op = (0.0, 1.0)
    if len(rec_full) > max_points:
        keep = np.unique(
            np.round(np.linspace(0, len(rec_full) - 1, max_points)).astype(int)
        )
        rec_out = rec_full[keep]
        prec_out = prec_full[keep]
    else:
        rec_out = rec_full
        prec_out = prec_full
    return rec_out, prec_out, pr_auc, op


def write_curves_tsv(
    out_tsv: Path,
    curves: dict[
        tuple[str, str], tuple[np.ndarray, np.ndarray, float, tuple[float, float]]
    ],
) -> None:
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", encoding="utf-8") as fh:
        fh.write("species\tsite\tpr_auc\top_rec\top_prec\trecall\tprecision\n")
        for code in SPECIES_ORDER:
            for site in SITE_KEYS:
                if (code, site) not in curves:
                    continue
                rec, prec, auc, (op_r, op_p) = curves[(code, site)]
                for r, p in zip(rec, prec, strict=True):
                    fh.write(
                        f"{code}\t{site}\t{auc:.6f}\t{op_r:.6f}\t{op_p:.6f}\t{r:.6f}\t{p:.6f}\n"
                    )


def read_curves_tsv(
    in_tsv: Path,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float, tuple[float, float]]]:
    grouped: dict[
        tuple[str, str], tuple[list[float], list[float], float, tuple[float, float]]
    ] = {}
    with in_tsv.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            return {}
        for raw in fh:
            cols = raw.strip().split("\t")
            if len(cols) != 7:
                continue
            key = (cols[0], cols[1])
            if key not in grouped:
                grouped[key] = (
                    [],
                    [],
                    float(cols[2]),
                    (float(cols[3]), float(cols[4])),
                )
            grouped[key][0].append(float(cols[5]))
            grouped[key][1].append(float(cols[6]))
    return {
        k: (np.asarray(rs, dtype=np.float64), np.asarray(ps, dtype=np.float64), auc, op)
        for k, (rs, ps, auc, op) in grouped.items()
    }


def plot_pr(
    out_path: Path,
    curves: dict[
        tuple[str, str], tuple[np.ndarray, np.ndarray, float, tuple[float, float]]
    ],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    for idx, (ax, site_key) in enumerate(zip(axes, SITE_KEYS, strict=True)):
        for code in SPECIES_ORDER:
            if (code, site_key) not in curves:
                continue
            rec, prec, auc, (op_r, op_p) = curves[(code, site_key)]
            color = SPECIES_COLORS[code]
            ax.plot(rec, prec, color=color, lw=1.6, label=f"{code} ({auc:.3f})")
            ax.scatter(
                [op_r],
                [op_p],
                color=color,
                s=16,
                zorder=4,
                edgecolors="white",
                linewidths=0.5,
            )
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 1.02), xlabel="Recall")
        ax.set_title(site_key, fontsize=9.5, pad=6)
        ax.set_aspect("equal", adjustable="box")
        if idx == 0:
            ax.set_ylabel("Precision", fontsize=9)
        ax.legend(loc="lower left", frameon=False, fontsize=8)
        style_axis(ax)
    fig.tight_layout()
    save_fig(fig, out_path)


def parse_entries(
    entries: Sequence[str],
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray, float, tuple[float, float]]]:
    curves: dict[
        tuple[str, str], tuple[np.ndarray, np.ndarray, float, tuple[float, float]]
    ] = {}
    for spec in entries:
        code, paths = spec.split("=", 1)
        bed_s, gff_s = paths.split(":", 1)
        d_truth, a_truth = read_gff3_truth(Path(gff_s))
        d_pred, a_pred = read_bed_scores(Path(bed_s))
        for site_key, truth, preds in (
            ("5'SS", d_truth, d_pred),
            ("3'SS", a_truth, a_pred),
        ):
            rec, prec, auc, op = compute_pr_curve(truth, preds)
            curves[(code, site_key)] = (rec, prec, auc, op)
            f1 = (2.0 * op[0] * op[1] / (op[0] + op[1])) if (op[0] + op[1]) > 0 else 0.0
            print(
                f"{code:<4} {site_key}  PR-AUC={auc:.4f}  @0.5 R={op[0]:.4f} P={op[1]:.4f} F1={f1:.4f}  n_pos={len(truth):,}",
                flush=True,
            )
    return curves


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/pr_ss.svg"))
    p.add_argument("--entry", action="append", default=[])
    p.add_argument("--from-tsv", type=Path, default=None)
    p.add_argument("--out-tsv", type=Path, default=None)
    args = p.parse_args()
    if args.from_tsv is not None:
        curves = read_curves_tsv(args.from_tsv)
    else:
        curves = parse_entries(args.entry)
        if args.out_tsv is not None:
            write_curves_tsv(args.out_tsv, curves)
    plot_pr(args.out, curves)


if __name__ == "__main__":
    main()
