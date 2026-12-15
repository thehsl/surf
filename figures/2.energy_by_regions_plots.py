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
from haar import COMPLEMENT, LUT, build_haar_dwt_approx, build_haar_dwt_detail
from matplotlib import patches
from matplotlib.colors import to_rgba
from numpy.typing import NDArray

plt.rcParams["svg.fonttype"] = "none"

DEFAULT_PERIODS: tuple[float, ...] = (8.0,)
COMPONENTS: tuple[str, str] = ("detail", "approx")

MAPPING_0 = np.array(
    [1.0j, -1.0j, -1.0, 1.0, 0.0j],
    dtype=np.complex128,
)

SPECIES: tuple[tuple[str, str], ...] = (
    ("arabidopsis", "At"),
    ("rice", "Os"),
    ("celegans", "Ce"),
    ("fly", "Dm"),
    ("human", "Hs"),
)

REGION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("genome", "whole genome", "#64748b"),
    ("exon", "exon", "#3393c4"),
    ("intron", "intron", "#238d43"),
    ("ss5", "5'SS", "#de600f"),
    ("ss3", "3'SS", "#c72168"),
)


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


def parse_gff_strand_intervals(
    gff_path: Path,
) -> tuple[
    dict[tuple[str, str], list[tuple[int, int]]],
    dict[tuple[str, str], list[tuple[int, int]]],
]:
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
                elif (
                    k in ("gbkey", "biotype", "gene_biotype") and value == "rRNA"
                ) or (
                    k in ("product", "description") and value.endswith("ribosomal RNA")
                ):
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
                    exon_rows.append(
                        (row[0], int(row[3]), int(row[4]), strand, parents)
                    )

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

    exons_by_cs: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    tx_exons: dict[str, tuple[str, str, list[tuple[int, int]]]] = {}

    for seqid, start, end, strand, parents in exon_rows:
        if start < 1 or end < start:
            continue
        resolved = [resolve_ancestors(p) for p in parents]
        if any(rrna for _, rrna in resolved):
            continue
        exons_by_cs[(seqid, strand)].append((start - 1, end))
        for parent, (has_gene, _) in zip(parents, resolved, strict=True):
            if has_gene:
                entry = tx_exons.get(parent)
                if entry is None:
                    tx_exons[parent] = (seqid, strand, [(start - 1, end)])
                else:
                    entry[2].append((start - 1, end))

    introns_by_cs: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for seqid, strand, raw_spans in tx_exons.values():
        unique_spans = sorted(set(raw_spans))
        for idx in range(len(unique_spans) - 1):
            e0 = unique_spans[idx][1]
            s1 = unique_spans[idx + 1][0]
            if s1 > e0:
                introns_by_cs[(seqid, strand)].append((e0, s1))

    return exons_by_cs, introns_by_cs


def build_strand_region_mask(
    seq: NDArray[np.uint8],
    strand: str,
    exons: Sequence[tuple[int, int]],
    introns: Sequence[tuple[int, int]],
) -> NDArray[np.uint8]:
    length = len(seq)
    region = np.zeros(length, dtype=np.uint8)

    if strand == "+":
        tx_introns = [
            (max(0, lo), min(length, hi))
            for lo, hi in introns
            if min(length, hi) > max(0, lo)
        ]
        tx_exons = [
            (max(0, lo), min(length, hi))
            for lo, hi in exons
            if min(length, hi) > max(0, lo)
        ]
    else:
        tx_introns = [
            (max(0, length - hi), min(length, length - lo))
            for lo, hi in introns
            if min(length, length - lo) > max(0, length - hi)
        ]
        tx_exons = [
            (max(0, length - hi), min(length, length - lo))
            for lo, hi in exons
            if min(length, length - lo) > max(0, length - hi)
        ]

    for lo, hi in tx_introns:
        region[lo:hi] = 2
    for lo, hi in tx_exons:
        region[lo:hi] = 1
    for lo, hi in tx_introns:
        span = hi - lo
        if span >= 2:
            region[lo : lo + 2] = 3
            region[hi - 2 : hi] = 4
        elif span == 1:
            region[lo] = 3

    region[seq == 4] = 0
    return region


def build_fft_kernels(
    specs: Sequence[tuple[str, float]],
) -> tuple[list[int], int, int, int, list[NDArray[np.complex128]]]:
    kernels = [
        build_haar_dwt_approx(max(1, round(p * 0.5)))
        if comp == "approx"
        else build_haar_dwt_detail(max(1, round(p * 0.5)))
        for comp, p in specs
    ]
    radii = [len(k) // 2 for k in kernels]
    max_radius = max(radii)
    n_fft = 1 << 18
    chunk_size = n_fft - 4 * max_radius
    kernel_ffts = [
        np.asarray(np.fft.fft(k[::-1], n=n_fft), dtype=np.complex128) for k in kernels
    ]
    return radii, max_radius, n_fft, chunk_size, kernel_ffts


def quantify_genome_only(
    species: str,
    data_dir: Path,
    specs: Sequence[tuple[str, float]],
    threads: int,
) -> tuple[NDArray[np.float64], int]:
    t0 = time.perf_counter()
    fasta_path = data_dir / f"{species}.fasta"
    radii, max_radius, n_fft, chunk_size, kernel_ffts = build_fft_kernels(specs)
    n_specs = len(specs)
    genome_sums = np.zeros(n_specs, dtype=np.float64)
    genome_bp = 0
    zero_sums = np.zeros(n_specs, dtype=np.float64)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for _contig_name, codes in iter_fasta(fasta_path):
            length = len(codes)
            if length == 0:
                continue

            def process_genome_chunk(
                start: int,
                length: int = length,
                codes: NDArray[np.uint8] = codes,
            ) -> tuple[NDArray[np.float64], int]:
                end = min(length, start + chunk_size)
                valid = codes[start:end] < 4
                cnt = int(np.sum(valid))
                if cnt == 0:
                    return zero_sums, 0
                seg_start = max(0, start - max_radius)
                seg_end = min(length, end + max_radius)
                signal = MAPPING_0[codes[seg_start:seg_end]]
                sig_fft = np.fft.fft(signal, n=n_fft)
                sums = np.empty(n_specs, dtype=np.float64)
                for s_idx, (radius, k_fft) in enumerate(
                    zip(radii, kernel_ffts, strict=True)
                ):
                    conv = np.fft.ifft(sig_fft * k_fft)
                    offset = radius - seg_start
                    coeffs = conv[start + offset : end + offset]
                    energy = coeffs.real * coeffs.real + coeffs.imag * coeffs.imag
                    sums[s_idx] = float(np.sum(energy[valid]))
                return sums, cnt

            starts = range(0, length, chunk_size)
            if threads > 1 and length > chunk_size:
                for s_arr, c_val in pool.map(process_genome_chunk, starts):
                    genome_sums += s_arr
                    genome_bp += c_val
            else:
                for st in starts:
                    s_arr, c_val = process_genome_chunk(st)
                    genome_sums += s_arr
                    genome_bp += c_val

    means = genome_sums / max(1, genome_bp)
    elapsed = time.perf_counter() - t0
    for s_idx, (comp, period) in enumerate(specs):
        print(
            f"[{species} {comp} p={period:g} genome] done in {elapsed:.1f}s | "
            f"whole_genome={means[s_idx]:.5f} ({genome_bp:,} bp)",
            file=sys.stderr,
            flush=True,
        )
    return means, genome_bp


def quantify_species(
    species: str,
    display_name: str,
    data_dir: Path,
    specs: Sequence[tuple[str, float]],
    threads: int,
) -> list[dict[str, float | int | str]]:
    t0 = time.perf_counter()
    fasta_path = data_dir / f"{species}.fasta"
    gff_path = data_dir / f"{species}.gff3"

    exons_by_cs, introns_by_cs = parse_gff_strand_intervals(gff_path)
    t_gff = time.perf_counter() - t0
    print(
        f"[{species}] parsed GFF3 in {t_gff:.1f}s ({len(exons_by_cs)} strand-contigs)",
        file=sys.stderr,
        flush=True,
    )

    radii, max_radius, n_fft, chunk_size, kernel_ffts = build_fft_kernels(specs)
    n_specs = len(specs)
    total_sums = np.zeros((n_specs, 4), dtype=np.float64)
    total_counts = np.zeros(4, dtype=np.int64)
    genome_sums = np.zeros(n_specs, dtype=np.float64)
    genome_bp = 0
    zero_sums = np.zeros((n_specs, 4), dtype=np.float64)
    zero_counts = np.zeros(4, dtype=np.int64)
    zero_g_sums = np.zeros(n_specs, dtype=np.float64)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for contig_name, codes in iter_fasta(fasta_path):
            length = len(codes)
            if length == 0:
                continue

            for strand in ("+", "-"):
                exons = exons_by_cs.get((contig_name, strand), ())
                introns = introns_by_cs.get((contig_name, strand), ())
                count_genome = strand == "+"
                if not count_genome and not exons and not introns:
                    continue

                tx_codes = codes if strand == "+" else COMPLEMENT[codes[::-1]]
                region = (
                    build_strand_region_mask(tx_codes, strand, exons, introns)
                    if (exons or introns)
                    else np.zeros(length, dtype=np.uint8)
                )

                def process_chunk(
                    start: int,
                    length: int = length,
                    tx_codes: NDArray[np.uint8] = tx_codes,
                    region: NDArray[np.uint8] = region,
                    count_genome: bool = count_genome,
                ) -> tuple[
                    NDArray[np.float64], NDArray[np.int64], NDArray[np.float64], int
                ]:
                    end = min(length, start + chunk_size)
                    reg = region[start:end]
                    has_reg = bool(np.any(reg))
                    valid = tx_codes[start:end] < 4 if count_genome else None
                    g_cnt = int(np.sum(valid)) if valid is not None else 0
                    if not has_reg and g_cnt == 0:
                        return zero_sums, zero_counts, zero_g_sums, 0

                    seg_start = max(0, start - max_radius)
                    seg_end = min(length, end + max_radius)
                    signal = MAPPING_0[tx_codes[seg_start:seg_end]]
                    sig_fft = np.fft.fft(signal, n=n_fft)
                    counts = (
                        np.bincount(reg, minlength=5)[1:5] if has_reg else zero_counts
                    )
                    sums = np.zeros((n_specs, 4), dtype=np.float64)
                    g_sums = np.zeros(n_specs, dtype=np.float64)
                    for s_idx, (radius, k_fft) in enumerate(
                        zip(radii, kernel_ffts, strict=True)
                    ):
                        conv = np.fft.ifft(sig_fft * k_fft)
                        offset = radius - seg_start
                        coeffs = conv[start + offset : end + offset]
                        energy = coeffs.real * coeffs.real + coeffs.imag * coeffs.imag
                        if has_reg:
                            sums[s_idx] = np.bincount(reg, weights=energy, minlength=5)[
                                1:5
                            ]
                        if valid is not None and g_cnt > 0:
                            g_sums[s_idx] = float(np.sum(energy[valid]))
                    return sums, counts, g_sums, g_cnt

                starts = range(0, length, chunk_size)
                if threads > 1 and length > chunk_size:
                    for s_arr, c_arr, gs_arr, gc_val in pool.map(process_chunk, starts):
                        total_sums += s_arr
                        total_counts += c_arr
                        genome_sums += gs_arr
                        genome_bp += gc_val
                else:
                    for st in starts:
                        s_arr, c_arr, gs_arr, gc_val = process_chunk(st)
                        total_sums += s_arr
                        total_counts += c_arr
                        genome_sums += gs_arr
                        genome_bp += gc_val

    elapsed = time.perf_counter() - t0
    results: list[dict[str, float | int | str]] = []
    for s_idx, (component, period) in enumerate(specs):
        genome_mean = float(genome_sums[s_idx] / genome_bp) if genome_bp else 0.0
        exon_mean = (
            float(total_sums[s_idx, 0] / total_counts[0]) if total_counts[0] else 0.0
        )
        intron_mean = (
            float(total_sums[s_idx, 1] / total_counts[1]) if total_counts[1] else 0.0
        )
        ss5_mean = (
            float(total_sums[s_idx, 2] / total_counts[2]) if total_counts[2] else 0.0
        )
        ss3_mean = (
            float(total_sums[s_idx, 3] / total_counts[3]) if total_counts[3] else 0.0
        )
        print(
            f"[{species} {component} p={period:g}] done in {elapsed:.1f}s | "
            f"genome={genome_mean:.5f} ({genome_bp:,} bp), "
            f"exon={exon_mean:.5f} ({total_counts[0]:,} bp), "
            f"intron={intron_mean:.5f} ({total_counts[1]:,} bp), "
            f"5'SS={ss5_mean:.5f} ({total_counts[2]:,} bp), "
            f"3'SS={ss3_mean:.5f} ({total_counts[3]:,} bp)",
            file=sys.stderr,
            flush=True,
        )
        results.append(
            {
                "component": component,
                "period": float(period),
                "species": species,
                "display_name": display_name,
                "genome_mean_energy": genome_mean,
                "exon_mean_energy": exon_mean,
                "intron_mean_energy": intron_mean,
                "ss5_mean_energy": ss5_mean,
                "ss3_mean_energy": ss3_mean,
                "genome_bp": int(genome_bp),
                "exon_bp": int(total_counts[0]),
                "intron_bp": int(total_counts[1]),
                "ss5_bp": int(total_counts[2]),
                "ss3_bp": int(total_counts[3]),
            }
        )
    return results


def save_csv(rows: Sequence[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "component",
        "period",
        "species",
        "display_name",
        "genome_mean_energy",
        "exon_mean_energy",
        "intron_mean_energy",
        "ss5_mean_energy",
        "ss3_mean_energy",
        "genome_bp",
        "exon_bp",
        "intron_bp",
        "ss5_bp",
        "ss3_bp",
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
                    "component": row.get("component") or "detail",
                    "period": float(row.get("period", 8.0)),
                    "species": row["species"],
                    "display_name": row["display_name"],
                    "genome_mean_energy": float(row.get("genome_mean_energy") or 0.0),
                    "exon_mean_energy": float(row["exon_mean_energy"]),
                    "intron_mean_energy": float(row["intron_mean_energy"]),
                    "ss5_mean_energy": float(row["ss5_mean_energy"]),
                    "ss3_mean_energy": float(row["ss3_mean_energy"]),
                    "genome_bp": int(row.get("genome_bp") or 0),
                    "exon_bp": int(row["exon_bp"]),
                    "intron_bp": int(row["intron_bp"]),
                    "ss5_bp": int(row["ss5_bp"]),
                    "ss3_bp": int(row["ss3_bp"]),
                }
            )
    return rows


def with_component_suffix(path: Path, component: str) -> Path:
    return path.with_name(f"{path.stem}_{component}{path.suffix}")


def plot_bars(
    rows: Sequence[dict[str, float | int | str]],
    periods: Sequence[float],
    output_svg: Path,
    output_png: Path | None,
    component: str = "detail",
) -> None:
    by_period: dict[float, list[dict[str, float | int | str]]] = defaultdict(list)
    for row in rows:
        if str(row.get("component", "detail")) == component:
            by_period[float(row["period"])].append(row)

    species_order = {sp: idx for idx, (sp, _) in enumerate(SPECIES)}
    panel_rows = [
        sorted(
            by_period[float(p)], key=lambda r: species_order.get(str(r["species"]), 99)
        )
        for p in periods
    ]

    n_panels = len(periods)
    fig_w = max(5.6, 4.2 * n_panels + 1.0)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(fig_w, 6.5),
        sharey=True,
        dpi=220,
        facecolor="white",
        squeeze=False,
    )
    axes_flat = axes[0]

    energy_keys = tuple(f"{key}_mean_energy" for key, _, _ in REGION_SPECS)
    x_max = max(float(r[k]) for grp in panel_rows for r in grp for k in energy_keys)
    x_hi = math.ceil((x_max + 0.04) * 10.0) / 10.0
    if 0.8 < x_hi <= 1.0:
        x_hi = 1.0
    tick_step = 0.2 if x_hi <= 1.6 else (0.5 if x_hi <= 4.0 else 1.0)
    xticks = np.round(np.arange(0.0, x_hi + 1e-9, tick_step), 2)
    species_labels = dict(SPECIES)

    n_reg = len(REGION_SPECS)
    bar_h = 0.155
    offsets = [(i - 0.5 * (n_reg - 1)) * bar_h for i in range(n_reg)]

    for idx, (ax, grp) in enumerate(zip(axes_flat, panel_rows, strict=True)):
        y = np.arange(len(grp), dtype=np.float64)
        labels = [
            species_labels.get(str(r["species"]), str(r["display_name"])) for r in grp
        ]

        ax.set_facecolor("white")
        for off, (reg_key, _reg_label, reg_color) in zip(
            offsets, REGION_SPECS, strict=True
        ):
            vals = np.array([float(r[f"{reg_key}_mean_energy"]) for r in grp])
            ax.barh(
                y + off,
                vals,
                height=bar_h,
                facecolor=to_rgba(reg_color, 0.28),
                edgecolor=to_rgba(reg_color, 0.92),
                linewidth=1.1,
                zorder=3,
            )

        ax.set_xlim(x_hi + 0.05, 0.0)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{v:.1f}" for v in xticks], fontsize=10.0, color="#000000")
        ax.tick_params(axis="x", length=3, colors="#000000", pad=4)

        ax.set_yticks(y)
        ax.yaxis.tick_right()
        if idx == n_panels - 1:
            ax.set_yticklabels(
                labels, fontsize=11.0, color="#000000", fontstyle="italic"
            )
            ax.tick_params(axis="y", length=0, pad=6, labelright=True, labelleft=False)
        else:
            ax.tick_params(axis="y", length=0, labelright=False, labelleft=False)

        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_color("#000000")
        ax.spines["right"].set_linewidth(1.1)
        ax.spines["bottom"].set_color("#000000")
        ax.spines["bottom"].set_linewidth(1.1)
        ax.grid(axis="x", color="#888888", alpha=0.18, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)

    handles = [
        patches.Patch(
            facecolor=to_rgba(reg_color, 0.28),
            edgecolor=to_rgba(reg_color, 0.92),
            linewidth=1.1,
            label=reg_label,
        )
        for _reg_key, reg_label, reg_color in REGION_SPECS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=9.4,
        columnspacing=0.95,
        handlelength=1.25,
        bbox_to_anchor=(0.48, 0.995),
    )

    if n_panels > 1:
        fig.subplots_adjust(top=0.92, wspace=0.18)
    else:
        fig.subplots_adjust(top=0.92)

    output_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_svg, format="svg", facecolor="white", bbox_inches="tight")
    if output_png is not None:
        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            output_png, format="png", dpi=220, facecolor="white", bbox_inches="tight"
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
        "--components",
        nargs="+",
        choices=COMPONENTS,
        default=list(COMPONENTS),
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
        help="Skip Haar DWT computation and re-plot from existing CSV",
    )
    parser.add_argument(
        "--reuse-csv",
        action="store_true",
        help="Reuse already-computed entries from existing CSV and only compute missing ones",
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
    components = list(dict.fromkeys(args.components))
    specs = [(comp, p) for comp in components for p in periods]
    if args.from_csv:
        rows = load_csv(args.csv)
    else:
        existing_rows = (
            load_csv(args.csv) if (args.reuse_csv and args.csv.exists()) else []
        )
        for sp, _disp in SPECIES:
            sp_missing_genome = [
                r
                for r in existing_rows
                if r["species"] == sp and int(r.get("genome_bp") or 0) == 0
            ]
            if sp_missing_genome:
                sp_specs = [
                    (str(r["component"]), float(r["period"])) for r in sp_missing_genome
                ]
                g_means, g_bp = quantify_genome_only(
                    sp, args.data_dir, sp_specs, args.threads
                )
                for r, gm in zip(sp_missing_genome, g_means, strict=True):
                    r["genome_mean_energy"] = float(gm)
                    r["genome_bp"] = int(g_bp)

        existing_specs = {
            (str(r.get("component", "detail")), float(r["period"]))
            for r in existing_rows
        }
        missing_specs = [s for s in specs if s not in existing_specs]
        rows = list(existing_rows)
        if missing_specs:
            for sp, disp in SPECIES:
                rows.extend(
                    quantify_species(
                        sp, disp, args.data_dir, missing_specs, args.threads
                    )
                )
        save_csv(rows, args.csv)

    for component in components:
        out_svg = (
            with_component_suffix(args.output_svg, component)
            if len(components) > 1
            else args.output_svg
        )
        out_png = (
            with_component_suffix(args.output_png, component)
            if (args.output_png is not None and len(components) > 1)
            else args.output_png
        )
        plot_bars(rows, periods, out_svg, out_png, component=component)
        print(f"wrote {out_svg}", file=sys.stderr)
        if out_png is not None:
            print(f"wrote {out_png}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
