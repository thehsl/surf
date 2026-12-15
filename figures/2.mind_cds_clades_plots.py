#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from haar import LUT
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from mind import compute_mind
from numba import njit
from numpy.typing import NDArray

plt.rcParams["svg.fonttype"] = "none"

SPECIES_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("human", "H. sapiens", "Animal", "human.fasta", "human.gff3"),
    (
        "takifugu",
        "T. rubripes",
        "Animal",
        "diverse/takifugu.fna.gz",
        "diverse/takifugu.gff.gz",
    ),
    (
        "ciona",
        "C. intestinalis",
        "Animal",
        "diverse/ciona.fna.gz",
        "diverse/ciona.gff.gz",
    ),
    ("fly", "D. melanogaster", "Animal", "fly.fasta", "fly.gff3"),
    ("celegans", "C. elegans", "Animal", "celegans.fasta", "celegans.gff3"),
    (
        "nematostella",
        "N. vectensis",
        "Animal",
        "diverse/nematostella.fna.gz",
        "diverse/nematostella.gff.gz",
    ),
    (
        "arabidopsis",
        "A. thaliana",
        "Plant & Alga",
        "arabidopsis.fasta",
        "arabidopsis.gff3",
    ),
    (
        "tomato",
        "S. lycopersicum",
        "Plant & Alga",
        "tomato.fasta",
        "tomato.gff3",
    ),
    ("rice", "O. sativa", "Plant & Alga", "rice.fasta", "rice.gff3"),
    (
        "selaginella",
        "S. moellendorffii",
        "Plant & Alga",
        "diverse/selaginella.fna.gz",
        "diverse/selaginella.gff.gz",
    ),
    (
        "chlamydomonas",
        "C. reinhardtii",
        "Plant & Alga",
        "diverse/chlamydomonas.fna.gz",
        "diverse/chlamydomonas.gff.gz",
    ),
    (
        "cmerolae",
        "C. merolae",
        "Plant & Alga",
        "diverse/cmerolae.fna.gz",
        "diverse/cmerolae.gff.gz",
    ),
    (
        "scerevisiae",
        "S. cerevisiae",
        "Fungus",
        "diverse/scerevisiae.fna.gz",
        "diverse/scerevisiae.gff.gz",
    ),
    (
        "spombe",
        "S. pombe",
        "Fungus",
        "diverse/spombe.fna.gz",
        "diverse/spombe.gff.gz",
    ),
    (
        "ncrassa",
        "N. crassa",
        "Fungus",
        "diverse/ncrassa.fna.gz",
        "diverse/ncrassa.gff.gz",
    ),
    (
        "cneoformans",
        "C. neoformans",
        "Fungus",
        "diverse/cneoformans.fna.gz",
        "diverse/cneoformans.gff.gz",
    ),
    (
        "ddiscoideum",
        "D. discoideum",
        "Protist",
        "diverse/ddiscoideum.fna.gz",
        "diverse/ddiscoideum.gff.gz",
    ),
    (
        "pfalciparum",
        "P. falciparum",
        "Protist",
        "diverse/pfalciparum.fna.gz",
        "diverse/pfalciparum.gff.gz",
    ),
    (
        "lmajor",
        "L. major",
        "Protist",
        "diverse/lmajor.fna.gz",
        "diverse/lmajor.gff.gz",
    ),
    (
        "ptricornutum",
        "P. tricornutum",
        "Protist",
        "diverse/ptricornutum.fna.gz",
        "diverse/ptricornutum.gff.gz",
    ),
    (
        "ecoli",
        "E. coli",
        "Bacteria",
        "diverse/ecoli.fna.gz",
        "diverse/ecoli.gff.gz",
    ),
    (
        "bsubtilis",
        "B. subtilis",
        "Bacteria",
        "diverse/bsubtilis.fna.gz",
        "diverse/bsubtilis.gff.gz",
    ),
    (
        "saureus",
        "S. aureus",
        "Bacteria",
        "diverse/saureus.fna.gz",
        "diverse/saureus.gff.gz",
    ),
    (
        "synechocystis",
        "Synechocystis sp.",
        "Bacteria",
        "diverse/synechocystis.fna.gz",
        "diverse/synechocystis.gff.gz",
    ),
    (
        "paeruginosa",
        "P. aeruginosa",
        "Bacteria",
        "diverse/paeruginosa.fna.gz",
        "diverse/paeruginosa.gff.gz",
    ),
    (
        "scoelicolor",
        "S. coelicolor",
        "Bacteria",
        "diverse/scoelicolor.fna.gz",
        "diverse/scoelicolor.gff.gz",
    ),
    (
        "mjannaschii",
        "M. jannaschii",
        "Archaea",
        "diverse/mjannaschii.fna.gz",
        "diverse/mjannaschii.gff.gz",
    ),
    (
        "ssolfataricus",
        "S. solfataricus",
        "Archaea",
        "diverse/ssolfataricus.fna.gz",
        "diverse/ssolfataricus.gff.gz",
    ),
    (
        "nmaritimus",
        "N. maritimus",
        "Archaea",
        "diverse/nmaritimus.fna.gz",
        "diverse/nmaritimus.gff.gz",
    ),
    (
        "hsalinarum",
        "H. salinarum",
        "Archaea",
        "diverse/hsalinarum.fna.gz",
        "diverse/hsalinarum.gff.gz",
    ),
)

CDS_COLOR = "#3393c4"
NON_CDS_COLOR = "#c72168"


def iter_fasta(path: Path) -> Iterator[tuple[str, NDArray[np.uint8]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    name: str | None = None
    chunks: list[bytes] = []
    with opener(path, "rb") as handle:
        for line in handle:
            if line.startswith(b">"):
                if name is not None:
                    raw = b"".join(chunks)
                    yield name, LUT[np.frombuffer(raw, dtype=np.uint8)]
                    chunks.clear()
                name = line[1:].split(None, 1)[0].decode("ascii")
            else:
                stripped = line.strip()
                if stripped:
                    chunks.append(stripped)
    if name is not None:
        raw = b"".join(chunks)
        yield name, LUT[np.frombuffer(raw, dtype=np.uint8)]


def parse_cds_intervals(gff_path: Path) -> dict[str, list[tuple[int, int]]]:
    opener = gzip.open if gff_path.suffix == ".gz" else open
    cds_by_contig: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with opener(gff_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                if line.rstrip() == "##FASTA":
                    break
                continue
            if "\tCDS\t" not in line:
                continue
            row = line.rstrip("\r\n").split("\t")
            if len(row) < 5 or row[2] != "CDS":
                continue
            start, end = int(row[3]), int(row[4])
            if 1 <= start <= end:
                cds_by_contig[row[0]].append((start, end))
    return cds_by_contig


@njit
def accumulate_cds_freq(
    codes: np.ndarray,
    is_cds: np.ndarray,
    mind_vals: np.ndarray,
    counts: np.ndarray,
    inv_sums: np.ndarray,
) -> None:
    n = codes.shape[0]
    for i in range(n):
        b = codes[i]
        if b >= 4:
            continue
        v = mind_vals[i]
        if np.isnan(v) or v < 1.0:
            continue
        r = 1 if is_cds[i] else 0
        counts[r, b] += 1
        inv_sums[r, b] += 1.0 / float(v)


def quantify_species(
    key: str,
    display_name: str,
    clade: str,
    fasta_path: Path,
    gff_path: Path,
    max_dist: int = 0,
) -> dict[str, float | int | str]:
    t0 = time.perf_counter()
    cds_by_contig = parse_cds_intervals(gff_path)
    counts = np.zeros((2, 4), dtype=np.int64)
    inv_sums = np.zeros((2, 4), dtype=np.float64)

    for contig_name, codes in iter_fasta(fasta_path):
        length = len(codes)
        if length == 0:
            continue
        is_cds = np.zeros(length, dtype=np.bool_)
        for lo, hi in cds_by_contig.get(contig_name, ()):
            s = max(0, lo - 1)
            e = min(length, hi)
            if e > s:
                is_cds[s:e] = True
        mind_vals = compute_mind(codes, max_dist=max_dist)
        accumulate_cds_freq(codes, is_cds, mind_vals, counts, inv_sums)

    mean_f = np.divide(
        inv_sums,
        np.maximum(counts, 1),
        out=np.zeros_like(inv_sums),
    )
    cds_bp = int(np.sum(counts[1]))
    non_bp = int(np.sum(counts[0]))

    cds_delta_f = float(
        (inv_sums[1, 1] + inv_sums[1, 2]) - (inv_sums[1, 0] + inv_sums[1, 3])
    ) / max(1, cds_bp)
    non_delta_f = float(
        (inv_sums[0, 1] + inv_sums[0, 2]) - (inv_sums[0, 0] + inv_sums[0, 3])
    ) / max(1, non_bp)

    cds_fa, cds_fc, cds_fg, cds_ft = (float(mean_f[1, b]) for b in range(4))
    non_fa, non_fc, non_fg, non_ft = (float(mean_f[0, b]) for b in range(4))
    cds_gc = 100.0 * float(counts[1, 1] + counts[1, 2]) / max(1, cds_bp)
    non_gc = 100.0 * float(counts[0, 1] + counts[0, 2]) / max(1, non_bp)

    elapsed = time.perf_counter() - t0
    print(
        f"[{key:14s}] {elapsed:5.1f}s | CDS Δf={cds_delta_f:+6.3f} (GC={cds_gc:4.1f}%) "
        f"| non-CDS Δf={non_delta_f:+6.3f} (GC={non_gc:4.1f}%)",
        file=sys.stderr,
        flush=True,
    )
    return {
        "species": key,
        "display_name": display_name,
        "clade": clade,
        "cds_delta_f": cds_delta_f,
        "non_cds_delta_f": non_delta_f,
        "cds_f_A": cds_fa,
        "cds_f_T": cds_ft,
        "cds_f_G": cds_fg,
        "cds_f_C": cds_fc,
        "non_cds_f_A": non_fa,
        "non_cds_f_T": non_ft,
        "non_cds_f_G": non_fg,
        "non_cds_f_C": non_fc,
        "cds_gc_pct": cds_gc,
        "non_cds_gc_pct": non_gc,
        "cds_bp": cds_bp,
        "non_cds_bp": non_bp,
    }


def _worker(
    task: tuple[str, str, str, Path, Path, int],
) -> dict[str, float | int | str]:
    key, disp, clade, fasta_path, gff_path, max_dist = task
    return quantify_species(key, disp, clade, fasta_path, gff_path, max_dist=max_dist)


def save_csv(rows: Sequence[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, float | int | str]]:
    str_keys = {"species", "display_name", "clade"}
    int_keys = {"cds_bp", "non_cds_bp"}
    rows: list[dict[str, float | int | str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            parsed: dict[str, float | int | str] = {}
            for k, v in raw.items():
                if k in str_keys:
                    parsed[k] = v
                elif k in int_keys:
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def plot_clades(
    rows: Sequence[dict[str, float | int | str]],
    output_svg: Path,
    output_png: Path | None,
) -> None:
    by_sp = {str(r["species"]): r for r in rows}
    ordered = [by_sp[spec[0]] for spec in SPECIES_SPECS if spec[0] in by_sp]

    y_pos: list[float] = []
    clade_spans: list[tuple[str, float, float]] = []
    y_cur = 0.0
    prev_clade: str | None = None
    span_start = 0.0
    for idx, row in enumerate(ordered):
        clade = str(row["clade"])
        if prev_clade is not None and clade != prev_clade:
            clade_spans.append((prev_clade, span_start, y_pos[-1]))
            y_cur += 0.75
            span_start = y_cur
        elif idx == 0:
            span_start = y_cur
        y_pos.append(y_cur)
        y_cur += 1.0
        prev_clade = clade
    if prev_clade is not None:
        clade_spans.append((prev_clade, span_start, y_pos[-1]))

    fig, ax = plt.subplots(figsize=(8.6, 9.6), dpi=240, facecolor="white")
    ax.set_facecolor("white")

    for c_idx, (clade, y0, y1) in enumerate(clade_spans):
        if c_idx % 2 == 1:
            ax.axhspan(y0 - 0.45, y1 + 0.45, color="#f4f5f7", zorder=0)
        ax.text(
            1.02,
            0.5 * (y0 + y1),
            clade,
            ha="left",
            va="center",
            fontsize=9.5,
            color="#333333",
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        )

    ax.axvline(0.0, color="#888888", linestyle="--", linewidth=0.9, zorder=1)

    cds_vals = np.array([float(r["cds_delta_f"]) for r in ordered], dtype=np.float64)
    non_vals = np.array(
        [float(r["non_cds_delta_f"]) for r in ordered], dtype=np.float64
    )
    y_arr = np.array(y_pos, dtype=np.float64)

    ax.scatter(
        cds_vals,
        y_arr,
        s=52,
        marker="o",
        facecolors=to_rgba(CDS_COLOR, 0.24),
        edgecolors=to_rgba(CDS_COLOR, 0.9),
        linewidths=1.25,
        zorder=4,
    )
    ax.scatter(
        non_vals,
        y_arr,
        s=44,
        marker="D",
        facecolors=to_rgba(NON_CDS_COLOR, 0.24),
        edgecolors=to_rgba(NON_CDS_COLOR, 0.9),
        linewidths=1.25,
        zorder=3,
    )

    x_lo = float(min(np.min(cds_vals), np.min(non_vals)))
    x_hi = float(max(np.max(cds_vals), np.max(non_vals)))
    pad_x = 0.06 * (x_hi - x_lo)
    ax.set_xlim(x_lo - pad_x, x_hi + pad_x)
    ax.set_ylim(y_pos[-1] + 0.75, y_pos[0] - 0.75)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [str(r["display_name"]) for r in ordered],
        fontsize=9.5,
        color="#000000",
        fontstyle="italic",
    )
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3.5, labelsize=10.0, colors="#000000", pad=4)
    ax.set_xlabel("Δf (bp⁻¹)", fontsize=11.0, color="#000000", labelpad=6)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#000000")
    ax.spines["bottom"].set_linewidth(1.1)
    ax.grid(axis="x", color="#888888", alpha=0.18, linewidth=0.6, zorder=1)
    ax.grid(axis="y", color="#888888", alpha=0.12, linewidth=0.5, zorder=1)
    ax.set_axisbelow(True)

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8.0,
            markerfacecolor=to_rgba(CDS_COLOR, 0.24),
            markeredgecolor=to_rgba(CDS_COLOR, 0.9),
            markeredgewidth=1.25,
            label="CDS",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="",
            markersize=7.2,
            markerfacecolor=to_rgba(NON_CDS_COLOR, 0.24),
            markeredgecolor=to_rgba(NON_CDS_COLOR, 0.9),
            markeredgewidth=1.25,
            label="non-CDS",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=11.0,
        bbox_to_anchor=(0.48, 0.995),
    )

    fig.tight_layout(pad=0.9, rect=(0.0, 0.0, 0.87, 0.965))
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg", facecolor="white", bbox_inches="tight")
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            output_png, format="png", dpi=240, facecolor="white", bbox_inches="tight"
        )
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/whole_genome"))
    parser.add_argument("--max-dist", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("whole_genome_30species_mind_cds.csv"),
    )
    parser.add_argument("--from-csv", action="store_true")
    parser.add_argument(
        "--output-svg",
        type=Path,
        default=Path("whole_genome_30species_mind_cds.svg"),
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("whole_genome_30species_mind_cds.png"),
    )
    args = parser.parse_args()

    if args.from_csv:
        rows = load_csv(args.csv)
    else:
        tasks = [
            (
                key,
                disp,
                clade,
                args.data_dir / fasta_rel,
                args.data_dir / gff_rel,
                args.max_dist,
            )
            for key, disp, clade, fasta_rel, gff_rel in SPECIES_SPECS
        ]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                rows = list(pool.map(_worker, tasks))
        else:
            rows = [_worker(t) for t in tasks]
        save_csv(rows, args.csv)

    plot_clades(rows, args.output_svg, args.output_png)
    print(f"wrote {args.output_svg}", file=sys.stderr)
    if args.output_png is not None:
        print(f"wrote {args.output_png}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
