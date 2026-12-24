#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import haar
import matplotlib.pyplot as plt
import numpy as np
from _plot import save_fig

SPECIES: tuple[tuple[str, str], ...] = (
    ("arabidopsis", "A. thaliana"),
    ("rice", "O. sativa"),
    ("fly", "D. melanogaster"),
    ("human", "H. sapiens"),
)

DEFAULT_COMPONENTS: tuple[str, ...] = ("detail", "approx")
DEFAULT_PERIODS: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
REGIONS: tuple[tuple[str, str, str], ...] = (
    ("genome_mean_energy", "Genome", "#7f8c8d"),
    ("exon_mean_energy", "Exon", "#245b78"),
    ("intron_mean_energy", "Intron", "#339cd1"),
    ("ss5_mean_energy", "5'SS", "#de600f"),
    ("ss3_mean_energy", "3'SS", "#169243"),
)
FIELDNAMES: tuple[str, ...] = (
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
)


def quantify_all(
    data_dir: Path,
    specs: Sequence[tuple[str, float]],
    species_list: Sequence[tuple[str, str]],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for sp, display in species_list:
        fasta = data_dir / f"{sp}.fasta"
        gff = data_dir / f"{sp}.gff3"
        res = haar.region_energy(
            fasta,
            list(specs),
            gff=gff if gff.is_file() else None,
        )
        for r in res:
            rows.append(
                {
                    "component": r.component,
                    "period": r.period,
                    "species": sp,
                    "display_name": display,
                    "genome_mean_energy": r.genome_mean_energy,
                    "exon_mean_energy": r.exon_mean_energy,
                    "intron_mean_energy": r.intron_mean_energy,
                    "ss5_mean_energy": r.ss5_mean_energy,
                    "ss3_mean_energy": r.ss3_mean_energy,
                    "genome_bp": r.genome_bp,
                    "exon_bp": r.exon_bp,
                    "intron_bp": r.intron_bp,
                    "ss5_bp": r.ss5_bp,
                    "ss3_bp": r.ss3_bp,
                }
            )
    return rows


def save_csv(rows: Sequence[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, float | int | str]]:
    out: list[dict[str, float | int | str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out.append(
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
    return out


def plot_component(
    rows: Sequence[dict[str, float | int | str]],
    component: str,
    out_path: Path,
) -> None:
    sub = [r for r in rows if r["component"] == component]
    if not sub:
        return
    periods = sorted({float(r["period"]) for r in sub})
    sp_order = list(
        dict.fromkeys((str(r["species"]), str(r["display_name"])) for r in sub)
    )
    lookup = {(str(r["species"]), float(r["period"])): r for r in sub}

    fig, axes = plt.subplots(
        1,
        len(sp_order),
        figsize=(2.8 * len(sp_order) + 0.4, 3.0),
        sharey=True,
        squeeze=False,
    )
    xs = np.arange(len(periods), dtype=float)
    for ax, (sp, _disp) in zip(axes[0], sp_order, strict=True):
        for col_key, label, color in REGIONS:
            ys = [float(lookup[(sp, p)][col_key]) for p in periods if (sp, p) in lookup]
            if ys:
                ax.plot(
                    xs[: len(ys)],
                    ys,
                    marker="o",
                    ms=3.5,
                    lw=1.5,
                    color=color,
                    label=label,
                )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{p:g}" for p in periods], fontsize=7.5)
        ax.set_xlabel("Period (bp)", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("Mean Haar energy", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(REGIONS),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    save_fig(fig, out_path.with_name(f"{out_path.stem}_{component}{out_path.suffix}"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/whole_genome"))
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure2/energy_by_regions.svg")
    )
    p.add_argument(
        "--csv", type=Path, default=Path("plots/figure2/energy_by_regions.csv")
    )
    p.add_argument("--from-csv", action="store_true")
    p.add_argument(
        "--components",
        nargs="+",
        choices=DEFAULT_COMPONENTS,
        default=list(DEFAULT_COMPONENTS),
    )
    p.add_argument("--periods", nargs="+", type=float, default=list(DEFAULT_PERIODS))
    args = p.parse_args()

    if args.from_csv and args.csv.is_file():
        rows = load_csv(args.csv)
    else:
        specs = [(c, per) for c in args.components for per in args.periods]
        rows = quantify_all(args.data_dir, specs, SPECIES)
        save_csv(rows, args.csv)

    for comp in args.components:
        plot_component(rows, comp, args.out)


if __name__ == "__main__":
    main()
