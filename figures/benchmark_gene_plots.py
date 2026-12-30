#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from _plot import save_fig, style_axis
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from wavelet_signal import open_text, parse_attrs

DEFAULT_GFF = Path("data/whole_genome/arabidopsis.gff3")
DEFAULT_BED = Path("plots/svp_surf_rep.bed")
SVP_SEQID = "OZ408684.1"
SVP_GENE = "AT2G22540"
SVP_REP_NAME = "AT2G22540.1"
SVP_WINDOW = (17_655_000, 17_659_300)
DONOR_COLOR = "#de600f"
ACCEPTOR_COLOR = "#169243"


@dataclass(frozen=True)
class GeneSpec:
    symbol: str
    seqid: str
    strand: str
    gene_tag: str
    rep_name: str
    window: tuple[int, int]
    bed_path: Path
    out_path: Path


GENE_SPECS: dict[str, GeneSpec] = {
    "svp": GeneSpec(
        symbol="SVP",
        seqid=SVP_SEQID,
        strand="+",
        gene_tag=SVP_GENE,
        rep_name=SVP_REP_NAME,
        window=SVP_WINDOW,
        bed_path=DEFAULT_BED,
        out_path=Path("plots/benchmark_svp.svg"),
    ),
    "flc": GeneSpec(
        symbol="FLC",
        seqid="OZ408687.1",
        strand="-",
        gene_tag="AT5G10140",
        rep_name="AT5G10140.1",
        window=(3_178_500, 3_185_000),
        bed_path=Path("plots/flc_surf_rep.bed"),
        out_path=Path("plots/benchmark_flc.svg"),
    ),
    "flm": GeneSpec(
        symbol="FLM",
        seqid="OZ408683.1",
        strand="+",
        gene_tag="AT1G77080",
        rep_name="AT1G77080.6",
        window=(31_155_900, 31_160_700),
        bed_path=Path("plots/flm_surf_rep.bed"),
        out_path=Path("plots/benchmark_flm.svg"),
    ),
    "cca1": GeneSpec(
        symbol="CCA1",
        seqid="OZ408684.1",
        strand="+",
        gene_tag="AT2G46830",
        rep_name="AT2G46830.1",
        window=(27_326_900, 27_330_500),
        bed_path=Path("plots/cca1_surf_rep.bed"),
        out_path=Path("plots/benchmark_cca1.svg"),
    ),
}


def load_gene_isoforms(
    gff_path: Path,
    seqid: str,
    gene_tag: str,
    rep_name: str,
    symbol: str,
    strand: str = "+",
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
            if len(cols) != 9 or cols[0] != seqid or cols[6] != strand:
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
        short = name.replace(f"{gene_tag}.", f"{symbol}.")
        label = f"{short} (rep)" if is_rep else short
        isoforms.append((label, is_rep, sorted(exons)))
    return isoforms


def load_gene_predictions(
    bed_path: Path,
    seqid: str,
    window: tuple[int, int],
    strand: str = "+",
) -> list[tuple[str, int, float]]:
    lo, hi = window
    preds: list[tuple[str, int, float]] = []
    with open_text(bed_path) as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 6 or cols[0] != seqid or cols[5] != strand:
                continue
            pos = int(cols[1])
            if lo <= pos <= hi:
                preds.append((cols[3], pos, float(cols[4])))
    return preds


def plot_gene_benchmark(
    spec: GeneSpec,
    out_path: Path | None = None,
    gff_path: Path = DEFAULT_GFF,
    bed_path: Path | None = None,
) -> None:
    isoforms = load_gene_isoforms(
        gff_path,
        seqid=spec.seqid,
        gene_tag=spec.gene_tag,
        rep_name=spec.rep_name,
        symbol=spec.symbol,
        strand=spec.strand,
    )
    preds = load_gene_predictions(
        bed_path or spec.bed_path,
        seqid=spec.seqid,
        window=spec.window,
        strand=spec.strand,
    )
    lo_kb, hi_kb = spec.window[0] / 1000.0, spec.window[1] / 1000.0
    n_iso = max(1, len(isoforms))
    top_h = max(0.75, 0.30 * n_iso)
    fig_h = 2.55 + top_h

    fig, (ax_g, ax_s) = plt.subplots(
        2,
        1,
        figsize=(8.0, fig_h),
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
                    (s / 1000.0, y - 0.25),
                    (e - s) / 1000.0,
                    0.50,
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
        xlabel=f"{spec.seqid} ({spec.strand}, kb)",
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
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    save_fig(fig, out_path or spec.out_path)


def plot_svp_benchmark(
    out_path: Path,
    gff_path: Path = DEFAULT_GFF,
    bed_path: Path = DEFAULT_BED,
) -> None:
    plot_gene_benchmark(
        GENE_SPECS["svp"], out_path=out_path, gff_path=gff_path, bed_path=bed_path
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--gene",
        nargs="+",
        choices=("all", *GENE_SPECS),
        default=["svp"],
    )
    p.add_argument("--gff", type=Path, default=DEFAULT_GFF)
    p.add_argument("--bed", type=Path, default=None)
    p.add_argument("-o", "--out", type=Path, default=None)
    args = p.parse_args()
    selected = list(GENE_SPECS) if "all" in args.gene else args.gene
    for key in selected:
        spec = GENE_SPECS[key]
        plot_gene_benchmark(
            spec,
            out_path=args.out if len(selected) == 1 else None,
            gff_path=args.gff,
            bed_path=args.bed if len(selected) == 1 else None,
        )


if __name__ == "__main__":
    main()
