#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

plt.rcParams["svg.fonttype"] = "none"

LUT = np.full(256, 4, dtype=np.uint8)
for _code, _value in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3), strict=True):
    LUT[_code] = _value

W0 = 6.0
MORLET_LIMIT = 8.0
DEFAULT_PERIODS: tuple[float, ...] = (3.0, 4.0)
NODES = np.array(
    [
        0.09501250983763744,
        0.2816035507792589,
        0.4580167776572274,
        0.6178762444026438,
        0.7554044083550030,
        0.8656312023878318,
        0.9445750230732324,
        0.9894009349916499,
    ]
)
WEIGHTS = np.array(
    [
        0.1894506104550685,
        0.1826034150449236,
        0.1691565193950025,
        0.1495959888165767,
        0.1246289712555339,
        0.0951585116824928,
        0.0622535239386479,
        0.0271524594117541,
    ]
)

LOW_INTRON_MAPPING = np.array(
    [1.0j, -1.0j, -1.0, 1.0, 0.0j],
    dtype=np.complex128,
)

SPECIES: tuple[tuple[str, str], ...] = (
    ("arabidopsis", "A. thaliana"),
    ("rice", "O. sativa"),
    ("celegans", "C. elegans"),
    ("fly", "D. melanogaster"),
    ("human", "H. sapiens"),
)

EXON_COLOR = "#de600f"
INTRON_COLOR = "#339cd1"
INTERGENIC_COLOR = "#787d87"
GRID_COLOR = "#888888"


def morlet_integral(lower: float, upper: float, w0: float = W0) -> complex:
    lower, upper = max(lower, -MORLET_LIMIT), min(upper, MORLET_LIMIT)
    if lower >= upper:
        return 0.0
    squared = w0 * w0
    norm_squared = -math.expm1(-squared) + 2.0 * math.exp(-0.75 * squared) * math.expm1(
        -0.25 * squared
    )
    norm = 1.0 / math.sqrt(math.sqrt(math.pi) * norm_squared)
    correction = math.exp(-0.5 * squared)
    segments = math.ceil((upper - lower) * 2.0)
    step = (upper - lower) / segments
    integral = 0.0
    for segment in range(segments):
        middle = lower + (segment + 0.5) * step
        left = middle - NODES * step / 2.0
        right = middle + NODES * step / 2.0
        integral += (
            WEIGHTS
            * (step / 2.0)
            * (
                np.exp(-0.5 * left**2) * (np.exp(-1j * w0 * left) - correction)
                + np.exp(-0.5 * right**2) * (np.exp(-1j * w0 * right) - correction)
            )
        ).sum()
    return norm * integral


def build_kernel(period: float, w0: float = W0) -> NDArray[np.complex128]:
    dilation = period * w0 / (2.0 * math.pi)
    natural = math.ceil(MORLET_LIMIT * dilation + 0.5)
    kernel = np.zeros(2 * natural + 1, dtype=np.complex128)
    for tap in range(len(kernel)):
        displacement = tap - natural
        kernel[tap] = math.sqrt(dilation) * morlet_integral(
            (displacement - 0.5) / dilation, (displacement + 0.5) / dilation, w0
        )
    return kernel


def iter_fasta(path: Path) -> Iterator[tuple[str, NDArray[np.uint8]]]:
    name: str | None = None
    chunks: list[bytes] = []
    with path.open("rb") as handle:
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


def parse_gff_intervals(
    gff_path: Path,
) -> tuple[dict[str, list[tuple[int, int]]], dict[str, list[tuple[int, int]]]]:
    gene_ids: set[str] = set()
    rrna_ids: set[str] = set()
    parents_by_id: dict[str, list[str]] = {}
    exon_rows: list[tuple[str, int, int, str, list[str]]] = []

    with gff_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                if line.rstrip() == "##FASTA":
                    break
                continue
            stripped = line.rstrip("\r\n")
            if not stripped:
                continue
            row = stripped.split("\t")
            if len(row) != 9:
                continue
            ftype = row[2]
            attr_text = row[8]

            ident = ""
            parents: list[str] = []
            is_rrna = ftype == "rRNA"
            for field in attr_text.split(";"):
                key, sep, value = field.partition("=")
                if not sep:
                    continue
                k = key.strip()
                if k == "ID":
                    ident = value
                elif k == "Parent":
                    parents = [p for p in value.split(",") if p]
                elif k in ("gbkey", "biotype", "gene_biotype") and value == "rRNA":
                    is_rrna = True
                elif k in ("product", "description") and value.endswith("ribosomal RNA"):
                    is_rrna = True

            if ident:
                parents_by_id[ident] = parents
                if ftype == "gene":
                    gene_ids.add(ident)
                if is_rrna:
                    rrna_ids.add(ident)
            if not is_rrna and ftype == "exon":
                strand = row[6]
                if strand in ("+", "-"):
                    exon_rows.append((row[0], int(row[3]), int(row[4]), strand, parents))

    anc_cache: dict[str, tuple[bool, bool]] = {}

    def resolve_ancestors(parent: str) -> tuple[bool, bool]:
        if parent not in anc_cache:
            seen: set[str] = set()
            pending = [parent]
            has_gene = False
            rrna = False
            while pending:
                cur = pending.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                if cur in rrna_ids:
                    rrna = True
                if cur in gene_ids:
                    has_gene = True
                else:
                    pending.extend(parents_by_id.get(cur, ()))
            anc_cache[parent] = (has_gene, rrna)
        return anc_cache[parent]

    exons_by_contig: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tx_exons: dict[str, list[tuple[str, int, int]]] = defaultdict(list)

    for seqid, start, end, _strand, parents in exon_rows:
        if start < 1 or end < start:
            continue
        resolved = [resolve_ancestors(p) for p in parents]
        if any(rrna for _, rrna in resolved):
            continue
        exons_by_contig[seqid].append((start, end))
        for parent, (has_gene, _) in zip(parents, resolved, strict=True):
            if has_gene:
                tx_exons[parent].append((seqid, start, end))

    introns_by_contig: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for raw_exons in tx_exons.values():
        unique_exons = sorted(set(raw_exons), key=lambda x: (x[1], x[2]))
        for idx in range(len(unique_exons) - 1):
            seqid0, _, e0 = unique_exons[idx]
            seqid1, s1, _ = unique_exons[idx + 1]
            if seqid0 == seqid1:
                lo, hi = e0 + 1, s1 - 1
                if hi >= lo:
                    introns_by_contig[seqid0].append((lo, hi))

    return exons_by_contig, introns_by_contig


def quantify_species(
    species: str,
    display_name: str,
    data_dir: Path,
    periods: Sequence[float],
    threads: int,
) -> list[dict[str, float | int | str]]:
    t0 = time.perf_counter()
    fasta_path = data_dir / f"{species}.fasta"
    gff_path = data_dir / f"{species}.gff3"

    exons_by_contig, introns_by_contig = parse_gff_intervals(gff_path)
    t_gff = time.perf_counter() - t0
    print(
        f"[{species}] parsed GFF3 in {t_gff:.1f}s "
        f"({len(exons_by_contig)} exon contigs)",
        file=sys.stderr,
        flush=True,
    )

    kernels = [build_kernel(p) for p in periods]
    radii = [len(k) // 2 for k in kernels]
    max_radius = max(radii)
    n_fft = 1 << 18
    chunk_size = n_fft - 4 * max_radius
    kernel_ffts = [
        np.asarray(np.fft.fft(k[::-1], n=n_fft), dtype=np.complex128) for k in kernels
    ]

    n_periods = len(periods)
    total_sums = np.zeros((n_periods, 3), dtype=np.float64)
    total_counts = np.zeros(4, dtype=np.int64)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for contig_name, codes in iter_fasta(fasta_path):
            length = len(codes)
            if length == 0:
                continue

            region = np.zeros(length, dtype=np.uint8)
            for lo, hi in introns_by_contig.get(contig_name, ()):
                s = max(0, lo - 1)
                e = min(length, hi)
                if e > s:
                    region[s:e] = 1
            for lo, hi in exons_by_contig.get(contig_name, ()):
                s = max(0, lo - 1)
                e = min(length, hi)
                if e > s:
                    region[s:e] = 2
            region[codes == 4] = 3

            def process_chunk(
                start: int,
            ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
                end = min(length, start + chunk_size)
                seg_start = max(0, start - max_radius)
                seg_end = min(length, end + max_radius)
                signal = LOW_INTRON_MAPPING[codes[seg_start:seg_end]]
                sig_fft = np.fft.fft(signal, n=n_fft)
                reg = region[start:end]
                counts = np.bincount(reg, minlength=4)[:4]
                sums = np.empty((n_periods, 3), dtype=np.float64)
                for p_idx, (radius, k_fft) in enumerate(
                    zip(radii, kernel_ffts, strict=True)
                ):
                    conv = np.fft.ifft(sig_fft * k_fft)
                    offset = radius - seg_start
                    coeffs = conv[start + offset : end + offset]
                    energy = coeffs.real * coeffs.real + coeffs.imag * coeffs.imag
                    sums[p_idx] = np.bincount(reg, weights=energy, minlength=4)[:3]
                return sums, counts

            starts = range(0, length, chunk_size)
            if threads > 1 and length > chunk_size:
                for s_arr, c_arr in pool.map(process_chunk, starts):
                    total_sums += s_arr
                    total_counts += c_arr
            else:
                for st in starts:
                    s_arr, c_arr = process_chunk(st)
                    total_sums += s_arr
                    total_counts += c_arr

    elapsed = time.perf_counter() - t0
    results: list[dict[str, float | int | str]] = []
    for p_idx, period in enumerate(periods):
        intergenic_mean = (
            float(total_sums[p_idx, 0] / total_counts[0]) if total_counts[0] else 0.0
        )
        intron_mean = (
            float(total_sums[p_idx, 1] / total_counts[1]) if total_counts[1] else 0.0
        )
        exon_mean = (
            float(total_sums[p_idx, 2] / total_counts[2]) if total_counts[2] else 0.0
        )
        print(
            f"[{species} p={period:g}] done in {elapsed:.1f}s | "
            f"exon={exon_mean:.5f} ({total_counts[2]:,} bp), "
            f"intron={intron_mean:.5f} ({total_counts[1]:,} bp), "
            f"intergenic={intergenic_mean:.5f} ({total_counts[0]:,} bp), "
            f"N={total_counts[3]:,} bp",
            file=sys.stderr,
            flush=True,
        )
        results.append(
            {
                "period": float(period),
                "species": species,
                "display_name": display_name,
                "exon_mean_energy": exon_mean,
                "intron_mean_energy": intron_mean,
                "intergenic_mean_energy": intergenic_mean,
                "exon_bp": int(total_counts[2]),
                "intron_bp": int(total_counts[1]),
                "intergenic_bp": int(total_counts[0]),
                "n_bp": int(total_counts[3]),
            }
        )
    return results


def save_csv(rows: Sequence[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "period",
        "species",
        "display_name",
        "exon_mean_energy",
        "intron_mean_energy",
        "intergenic_mean_energy",
        "exon_bp",
        "intron_bp",
        "intergenic_bp",
        "n_bp",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "period": float(row.get("period", 3.0)),
                    "species": row["species"],
                    "display_name": row["display_name"],
                    "exon_mean_energy": float(row["exon_mean_energy"]),
                    "intron_mean_energy": float(row["intron_mean_energy"]),
                    "intergenic_mean_energy": float(row["intergenic_mean_energy"]),
                    "exon_bp": int(row["exon_bp"]),
                    "intron_bp": int(row["intron_bp"]),
                    "intergenic_bp": int(row["intergenic_bp"]),
                    "n_bp": int(row["n_bp"]),
                }
            )
    return rows


def plot_bars(
    rows: Sequence[dict[str, float | int | str]],
    periods: Sequence[float],
    output_svg: Path,
    output_png: Path | None,
) -> None:
    by_period: dict[float, list[dict[str, float | int | str]]] = defaultdict(list)
    for row in rows:
        by_period[float(row["period"])].append(row)

    species_order = {sp: idx for idx, (sp, _) in enumerate(SPECIES)}
    panel_rows = [
        sorted(by_period[float(p)], key=lambda r: species_order.get(str(r["species"]), 99))
        for p in periods
    ]

    n_panels = len(periods)
    fig_w = 7.6 if n_panels == 1 else 7.2 * n_panels
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(fig_w, 4.2),
        sharey=True,
        dpi=180,
        facecolor="white",
        squeeze=False,
    )
    axes_flat = axes[0]

    y_max = max(
        float(r[key])
        for grp in panel_rows
        for r in grp
        for key in ("exon_mean_energy", "intron_mean_energy", "intergenic_mean_energy")
    )
    y_hi = math.ceil((y_max + 0.03) * 10.0) / 10.0
    if y_hi <= 1.0 and y_hi > 0.8:
        y_hi = 1.0
    yticks = np.round(np.arange(0.0, y_hi + 1e-9, 0.2), 2)

    bar_w = 0.24
    for idx, (ax, grp) in enumerate(zip(axes_flat, panel_rows, strict=True)):
        x = np.arange(len(grp), dtype=np.float64)
        labels = [str(r["display_name"]) for r in grp]
        exon_vals = np.array([float(r["exon_mean_energy"]) for r in grp])
        intron_vals = np.array([float(r["intron_mean_energy"]) for r in grp])
        inter_vals = np.array([float(r["intergenic_mean_energy"]) for r in grp])

        ax.set_facecolor("white")
        ax.bar(x - bar_w, exon_vals, width=bar_w, color=EXON_COLOR, zorder=3)
        ax.bar(x, intron_vals, width=bar_w, color=INTRON_COLOR, zorder=3)
        ax.bar(x + bar_w, inter_vals, width=bar_w, color=INTERGENIC_COLOR, zorder=3)

        ax.set_ylim(0.0, y_hi)
        ax.set_yticks(yticks)
        if idx == 0:
            ax.tick_params(axis="y", labelsize=9.5, colors="#000000")
        else:
            ax.tick_params(axis="y", length=0)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0, color="#000000", fontstyle="italic")
        ax.tick_params(axis="x", length=0, pad=6)

        ax.grid(axis="y", color=GRID_COLOR, alpha=0.2, linewidth=0.6, zorder=1)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#000000")
        ax.spines["bottom"].set_color("#000000")

    if n_panels > 1:
        fig.subplots_adjust(wspace=0.10)

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg", facecolor="white", bbox_inches="tight")
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            output_png, format="png", dpi=200, facecolor="white", bbox_inches="tight"
        )
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/whole_genome"))
    parser.add_argument(
        "--periods",
        nargs="+",
        type=float,
        default=list(DEFAULT_PERIODS),
    )
    parser.add_argument(
        "-p",
        "--threads",
        type=int,
        default=max(1, min(12, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("whole_genome_region_energy.csv"),
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Skip CWT computation and re-plot from existing CSV",
    )
    parser.add_argument(
        "--reuse-csv",
        action="store_true",
        help="Reuse already-computed periods from existing CSV and only compute missing ones",
    )
    parser.add_argument(
        "--output-svg",
        type=Path,
        default=Path("whole_genome_region_energy.svg"),
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=Path("whole_genome_region_energy.png"),
    )
    args = parser.parse_args()

    periods = [float(p) for p in args.periods]
    if args.from_csv:
        rows = load_csv(args.csv)
    else:
        existing_rows = load_csv(args.csv) if (args.reuse_csv and args.csv.exists()) else []
        existing_periods = {float(r["period"]) for r in existing_rows}
        missing_periods = [p for p in periods if p not in existing_periods]
        rows = list(existing_rows)
        if missing_periods:
            for sp, disp in SPECIES:
                rows.extend(
                    quantify_species(sp, disp, args.data_dir, missing_periods, args.threads)
                )
        save_csv(rows, args.csv)

    plot_bars(rows, periods, args.output_svg, args.output_png)
    print(f"wrote {args.output_svg}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
