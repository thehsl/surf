#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from _plot import save_fig, style_axis
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from wavelet_signal import open_text, parse_attrs

DEFAULT_GFF = Path("data/whole_genome/arabidopsis.gff3")
DEFAULT_BED = Path("plots/flm_surf_rep.bed")
FLM_SEQID = "OZ408683.1"
FLM_GENE = "AT1G77080"
FLM_REP_NAME = "AT1G77080.6"
FLM_WINDOW = (31_155_900, 31_160_700)
DONOR_COLOR = "#de600f"
ACCEPTOR_COLOR = "#169243"


def load_flm_isoforms(
    gff_path: Path,
    seqid: str = FLM_SEQID,
    gene_tag: str = FLM_GENE,
    rep_name: str = FLM_REP_NAME,
) -> list[tuple[str, bool, list[tuple[int, int]]]]:
    tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tx_names: dict[str, str] = {}
    with open_text(gff_path) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            if not line or line.startswith("#") or gene_tag not in line:
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) != 9 or cols[0] != seqid or cols[6] != "+":
                continue
            attrs = parse_attrs(cols[8])
            if cols[2] == "mRNA":
                tx_id = attrs.get("ID", "").strip()
                if tx_id:
                    tx_names[tx_id] = attrs.get("standard_name", tx_id).strip()
            elif cols[2] == "exon":
                s, e = int(cols[3]), int(cols[4])
                for parent in attrs.get("Parent", "").split(","):
                    p = parent.strip()
                    if p.startswith("rna-"):
                        tx_exons[p].append((s, e))

    isoforms: list[tuple[str, bool, list[tuple[int, int]]]] = []
    for tx_id, exons in sorted(
        tx_exons.items(),
        key=lambda kv: (
            tx_names.get(kv[0], kv[0]) != rep_name,
            tx_names.get(kv[0], kv[0]),
        ),
    ):
        name = tx_names.get(tx_id, tx_id)
        is_rep = name == rep_name
        short = name.replace(f"{gene_tag}.", "FLM.")
        label = f"{short} (rep)" if is_rep else short
        isoforms.append((label, is_rep, sorted(exons)))
    return isoforms


def load_flm_predictions(
    bed_path: Path,
    seqid: str = FLM_SEQID,
    window: tuple[int, int] = FLM_WINDOW,
) -> list[tuple[str, int, float]]:
    lo, hi = window
    preds: list[tuple[str, int, float]] = []
    with open_text(bed_path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 6 or cols[0] != seqid or cols[5] != "+":
                continue
            pos = int(cols[1])
            if lo <= pos <= hi:
                preds.append((cols[3], pos, float(cols[4])))
    return preds


def plot_flm_benchmark(
    out_path: Path,
    gff_path: Path = DEFAULT_GFF,
    bed_path: Path = DEFAULT_BED,
    seqid: str = FLM_SEQID,
    window: tuple[int, int] = FLM_WINDOW,
) -> None:
    isoforms = load_flm_isoforms(gff_path, seqid=seqid)
    preds = load_flm_predictions(bed_path, seqid=seqid, window=window)
    lo_kb, hi_kb = window[0] / 1000.0, window[1] / 1000.0
    top_h = max(0.75, 0.23 * len(isoforms))

    fig, (ax_g, ax_s) = plt.subplots(
        2,
        1,
        figsize=(8.0, 2.65 + top_h),
        sharex=True,
        gridspec_kw={"height_ratios": [top_h, 1.55]},
    )

    for idx, (_label, is_rep, exons) in enumerate(isoforms):
        y = float(idx)
        color = "#2b4c7e" if is_rep else "#6c8ebf"
        ax_g.plot(
            [exons[0][0] / 1000.0, exons[-1][1] / 1000.0],
            [y, y],
            color=color,
            lw=1.1,
            zorder=1,
        )
        for s, e in exons:
            ax_g.add_patch(
                Rectangle(
                    (s / 1000.0, y - 0.28),
                    (e - s) / 1000.0,
                    0.56,
                    facecolor=color,
                    edgecolor="none",
                    zorder=2,
                )
            )
    ax_g.set_yticks(range(len(isoforms)), [lbl for lbl, _, _ in isoforms], fontsize=8.0)
    ax_g.set_ylim(-0.6, max(0.6, len(isoforms) - 0.4))
    ax_g.invert_yaxis()
    style_axis(ax_g)

    for kind, pos, score in preds:
        x = pos / 1000.0
        color = DONOR_COLOR if kind == "donor" else ACCEPTOR_COLOR
        ax_s.vlines(x, 0.0, score, color=color, lw=1.5, zorder=2)
        ax_s.scatter(x, score, s=44, color=color, edgecolors="white", lw=0.6, zorder=3)
    ax_s.set(
        xlim=(lo_kb, hi_kb),
        ylim=(0.0, 1.05),
        xlabel=f"{seqid} (kb)",
        ylabel="Surf score",
    )
    ax_s.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax_s.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax_s.set_axisbelow(True)
    style_axis(ax_s)

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc=DONOR_COLOR,
                mec="white",
                ms=6.0,
                label="5'SS",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                mfc=ACCEPTOR_COLOR,
                mec="white",
                ms=6.0,
                label="3'SS",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.2,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save_fig(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gff", type=Path, default=DEFAULT_GFF)
    p.add_argument("--bed", type=Path, default=DEFAULT_BED)
    p.add_argument("-o", "--out", type=Path, default=Path("plots/benchmark_flm.svg"))
    args = p.parse_args()
    plot_flm_benchmark(args.out, gff_path=args.gff, bed_path=args.bed)


if __name__ == "__main__":
    main()
