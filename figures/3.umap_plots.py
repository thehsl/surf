#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from urllib.parse import unquote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import umap
from cwt import (
    LUT,
    PERIODS,
    W0,
    CwtFeatureBank,
    _motif_mask,
    cwt_features,
    open_text,
    read_fasta,
)
from matplotlib.lines import Line2D
from sklearn.metrics import silhouette_score

SEED = 0
MAX_POSITIVES = 2000
WINDOW = 30

DATASETS: tuple[tuple[str, str, str], ...] = (
    (
        "arabidopsis",
        "data/truth.arabidopsis.chr5.fasta.gz",
        "data/truth.arabidopsis.chr5.gff3.gz",
    ),
    ("rice", "data/truth.rice.chr5.fasta.gz", "data/truth.rice.chr5.gff3.gz"),
    ("tomato", "data/truth.tomato.chr5.fasta.gz", "data/truth.tomato.chr5.gff3.gz"),
    ("human", "data/truth.human.chr21.fasta.gz", "data/truth.human.chr21.gff3.gz"),
    ("mouse", "data/truth.mouse.chr19.fasta.gz", "data/truth.mouse.chr19.gff3.gz"),
    (
        "zebrafish",
        "data/truth.zebrafish.chr25.fasta.gz",
        "data/truth.zebrafish.chr25.gff3.gz",
    ),
    ("celegans", "data/truth.elegans.chrI.fasta.gz", "data/truth.elegans.chrI.gff3.gz"),
)

SS_KINDS: tuple[str, ...] = ("GT", "AC", "AG", "CT")
START_STOP_KINDS: tuple[str, ...] = (
    "ATG",
    "CAT",
    "TAA",
    "TTA",
    "TAG",
    "CTA",
    "TGA",
    "TCA",
)

START_STOP_SITE: dict[str, tuple[str, str, int]] = {
    "ATG": ("GS", "+", 0),
    "CAT": ("GS", "-", 0),
    "TAA": ("GE", "+", 3),
    "TTA": ("GE", "-", 3),
    "TAG": ("GE", "+", 3),
    "CTA": ("GE", "-", 3),
    "TGA": ("GE", "+", 3),
    "TCA": ("GE", "-", 3),
}
START_STOP_SITE_KINDS: dict[tuple[str, str], list[tuple[str, int]]] = {}
for _kind, (_site, _strand, _offset) in START_STOP_SITE.items():
    START_STOP_SITE_KINDS.setdefault((_site, _strand), []).append((_kind, _offset))


@dataclass(frozen=True)
class ModeConfig:
    name: str
    kinds: tuple[str, ...]
    strands: dict[str, int]
    mask_fn: Callable[
        [list[tuple[str, str, list[tuple[int, int]]]], str, int], dict[str, np.ndarray]
    ]
    mask_on_shifted: bool
    default_output: str
    panel_size: int
    colors: tuple[str, str]
    tables: dict[str, tuple[np.ndarray, np.ndarray]]
    widths: dict[str, int]


def build_motif_tables(
    kinds: Sequence[str],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, int]]:
    tables: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    widths: dict[str, int] = {}
    for kind in kinds:
        motifs = (kind.encode("ascii"),)
        width = max(map(len, motifs))
        table = np.zeros((len(motifs), width), dtype=np.uint8)
        lengths = np.zeros(len(motifs), dtype=np.int64)
        for row, motif in enumerate(motifs):
            table[row, : len(motif)] = LUT[np.frombuffer(motif, dtype=np.uint8)]
            lengths[row] = len(motif)
        tables[kind] = (table, lengths)
        widths[kind] = width
    return tables, widths


def resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if candidate.suffix == ".gz":
        uncompressed = candidate.with_suffix("")
        if uncompressed.exists():
            return uncompressed
    else:
        compressed = candidate.with_name(f"{candidate.name}.gz")
        if compressed.exists():
            return compressed
    return candidate


def read_annotation(path: str | Path) -> list[tuple[str, str, list[tuple[int, int]]]]:
    transcripts = defaultdict(lambda: {"seqid": "", "strand": "", "cds": []})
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
            parents = [
                unquote(p)
                for piece in attributes.split(";")
                if piece.startswith("Parent=")
                for p in piece[7:].split(",")
                if p
            ]
            for parent in parents:
                entry = transcripts[parent]
                entry["seqid"], entry["strand"] = seqid, strand
                entry["cds"].append((int(a) - 1, int(b)))
    return [
        (entry["seqid"], entry["strand"], sorted(entry["cds"]))
        for entry in transcripts.values()
        if entry["cds"]
    ]


def splice_sites(
    transcripts: list[tuple[str, str, list[tuple[int, int]]]],
    name: str,
    length: int,
) -> dict[str, np.ndarray]:
    masks = {kind: np.zeros(length, dtype=bool) for kind in SS_KINDS}
    for seqid, strand, spans in transcripts:
        if seqid != name:
            continue
        for (_, left), (right, _) in pairwise(spans):
            if left >= right:
                continue
            donor, acceptor = ("GT", "AG") if strand == "+" else ("AC", "CT")
            donor_position = left if strand == "+" else right - 2
            acceptor_position = right - 2 if strand == "+" else left
            if 0 <= donor_position < length:
                masks[donor][donor_position] = True
            if 0 <= acceptor_position < length:
                masks[acceptor][acceptor_position] = True
    return masks


def oriented_span(span: tuple[int, int], length: int, strand: str) -> tuple[int, int]:
    a, b = span
    return (length - b, length - a) if strand == "-" else (a, b)


def start_stop_sites(
    transcripts: list[tuple[str, str, list[tuple[int, int]]]],
    name: str,
    length: int,
) -> dict[str, np.ndarray]:
    masks = {kind: np.zeros(length, dtype=bool) for kind in START_STOP_KINDS}
    for seqid, strand, spans in transcripts:
        if seqid != name or not spans:
            continue
        cds = sorted(oriented_span(span, length, strand) for span in spans)
        sign = -1 if strand == "+" else 1
        sites = [("GS", cds[0][0]), ("GE", cds[-1][1])]
        for (_, left), (right, _) in pairwise(cds):
            sites += [("IS", left), ("IE", right)]
        for site, position in sites:
            for kind, offset in START_STOP_SITE_KINDS.get((site, strand), ()):
                genomic = (
                    position if strand == "+" else length - 1 - position
                ) + sign * offset
                if 0 <= genomic < length:
                    masks[kind][genomic] = True
    return masks


def _make_modes() -> dict[str, ModeConfig]:
    ss_tables, ss_widths = build_motif_tables(SS_KINDS)
    start_stop_tables, start_stop_widths = build_motif_tables(START_STOP_KINDS)
    return {
        "ss": ModeConfig(
            name="ss",
            kinds=SS_KINDS,
            strands={kind: 0 if kind in ("GT", "AG") else 1 for kind in SS_KINDS},
            mask_fn=splice_sites,
            mask_on_shifted=False,
            default_output="umap_ss",
            panel_size=6,
            colors=("#339cd1", "#de600f"),
            tables=ss_tables,
            widths=ss_widths,
        ),
        "start-stop": ModeConfig(
            name="start-stop",
            kinds=START_STOP_KINDS,
            strands={
                kind: 0 if strand == "+" else 1
                for kind, (_, strand, _) in START_STOP_SITE.items()
            },
            mask_fn=start_stop_sites,
            mask_on_shifted=True,
            default_output="umap_start_stop",
            panel_size=4,
            colors=("#1f77b4", "#d62728"),
            tables=start_stop_tables,
            widths=start_stop_widths,
        ),
    }


MODES = _make_modes()


def build_window(masks: dict[str, np.ndarray], length: int, radius: int) -> np.ndarray:
    sites = np.zeros(length, dtype=bool)
    for mask in masks.values():
        sites |= mask
    window = np.zeros(length, dtype=bool)
    for position in np.flatnonzero(sites):
        window[max(0, position - radius) : min(length, position + radius + 1)] = True
    return window


def build_candidates(
    sequence: np.ndarray,
    mode: ModeConfig,
    masks: dict[str, np.ndarray] | None = None,
    window: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out: list[list[np.ndarray]] = [[], [], [], []]
    for kind_index, kind in enumerate(mode.kinds):
        table, lengths = mode.tables[kind]
        found = np.flatnonzero(_motif_mask(sequence, table, lengths))
        if not len(found):
            continue
        strand = mode.strands[kind]
        shift = mode.widths[kind] - 1 if strand else 0
        if mode.mask_on_shifted:
            if shift:
                found = found + shift
            if window is not None:
                found = found[window[found]]
                if not len(found):
                    continue
            labels = (
                masks[kind][found].astype(np.int8)
                if masks is not None
                else np.zeros(len(found), dtype=np.int8)
            )
        else:
            if window is not None:
                found = found[window[found]]
                if not len(found):
                    continue
            labels = (
                masks[kind][found].astype(np.int8)
                if masks is not None
                else np.zeros(len(found), dtype=np.int8)
            )
            if shift:
                found = found + shift
        out[0].append(found.astype(np.int64))
        out[1].append(np.full(len(found), strand, dtype=np.int8))
        out[2].append(np.full(len(found), kind_index, dtype=np.int8))
        out[3].append(labels)
    if not out[0]:
        empty = np.zeros(0, dtype=np.int64)
        return (
            empty,
            empty.astype(np.int8),
            empty.astype(np.int8),
            empty.astype(np.int8),
        )
    order = np.lexsort((np.concatenate(out[1]), np.concatenate(out[0])))
    return (
        np.concatenate(out[0])[order],
        np.concatenate(out[1])[order],
        np.concatenate(out[2])[order],
        np.concatenate(out[3])[order],
    )


def sample_candidates(
    kinds: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    max_positives: int,
    n_kinds: int,
) -> np.ndarray:
    selected = []
    for kind_index in range(n_kinds):
        positive = np.flatnonzero((kinds == kind_index) & (labels == 1))
        negative = np.flatnonzero((kinds == kind_index) & (labels == 0))
        if not len(positive):
            continue
        n_positive = min(len(positive), max_positives)
        n_negative = min(len(negative), n_positive)
        selected += [
            rng.choice(positive, size=n_positive, replace=False),
            rng.choice(negative, size=n_negative, replace=False),
        ]
    return np.concatenate(selected) if selected else np.zeros(0, dtype=np.int64)


def load(
    fasta: str | Path,
    truth: str | Path,
    mode: ModeConfig,
    max_positives: int,
    window: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = read_fasta(resolve_path(fasta))
    name = next(iter(codes))
    sequence = codes[name]
    masks = mode.mask_fn(read_annotation(resolve_path(truth)), name, len(sequence))
    window_mask = None if window is None else build_window(masks, len(sequence), window)
    positions, strands, kinds, labels = build_candidates(
        sequence, mode, masks, window_mask
    )
    bank = CwtFeatureBank(sequence, PERIODS, W0)
    index = sample_candidates(
        kinds, labels, np.random.default_rng(SEED), max_positives, len(mode.kinds)
    )
    features = cwt_features(bank, positions[index], strands[index])
    return features, labels[index], kinds[index]


def umap_embedding(features: np.ndarray) -> np.ndarray:
    return np.asarray(
        umap.UMAP(
            n_components=2,
            n_neighbors=min(15, max(2, len(features) - 1)),
            random_state=SEED,
            n_jobs=1,
            compatibility_layout=True,
        ).fit_transform(features)
    )


def plot(
    mode: ModeConfig,
    output: str | Path,
    max_positives: int = MAX_POSITIVES,
    window: int | None = None,
    datasets: Sequence[tuple[str, str, str]] = DATASETS,
) -> None:
    neg_color, pos_color = mode.colors
    figure, axes = plt.subplots(
        len(datasets),
        len(mode.kinds),
        figsize=(mode.panel_size * len(mode.kinds), mode.panel_size * len(datasets)),
    )
    axes = np.atleast_2d(axes)
    for row, (label, fasta, truth) in enumerate(datasets):
        features, labels, kinds = load(fasta, truth, mode, max_positives, window)
        for column, kind in enumerate(mode.kinds):
            ax = axes[row, column]
            mask = kinds == column
            y = labels[mask]
            if mask.sum() < 3 or len(np.unique(y)) < 2:
                ax.axis("off")
                continue
            embedding = umap_embedding(features[mask])
            score = float(silhouette_score(embedding, y))
            for value, color, marker in ((0, neg_color, "o"), (1, pos_color, "^")):
                selected = y == value
                if selected.any():
                    ax.scatter(
                        embedding[selected, 0],
                        embedding[selected, 1],
                        c=color,
                        marker=marker,
                        s=8,
                        alpha=0.7,
                    )
            ax.set_title(f"{label} {kind}  sil={score:.3f}")
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [
        Line2D([], [], marker="o", linestyle="", color=neg_color, label="negative"),
        Line2D([], [], marker="^", linestyle="", color=pos_color, label="positive"),
    ]
    figure.legend(handles=handles, loc="lower center", ncol=2)
    figure.tight_layout(rect=(0, 0.03, 1, 0.99))
    out_path = Path(output).with_suffix(".png")
    figure.savefig(str(out_path), dpi=330)
    plt.close(figure)
    print(f"wrote {out_path}")


def export_csv(
    mode: ModeConfig,
    path: str | Path,
    max_positives: int = MAX_POSITIVES,
    window: int | None = None,
    datasets: Sequence[tuple[str, str, str]] = DATASETS,
) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("dataset\tkind\tx\ty\tlabel\n")
        for label, fasta, truth in datasets:
            features, labels, kinds = load(fasta, truth, mode, max_positives, window)
            if len(features) < 3:
                continue
            embedding = umap_embedding(features)
            handle.writelines(
                f"{label}\t{mode.kinds[kind]}\t{x:.6g}\t{y:.6g}\t{int(value)}\n"
                for (x, y), kind, value in zip(embedding, kinds, labels)
            )
    print(f"wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    dataset_names = tuple(d[0] for d in DATASETS)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--max-positives",
        type=int,
        default=MAX_POSITIVES,
    )
    common.add_argument(
        "--datasets",
        nargs="+",
        choices=dataset_names,
        default=None,
    )
    common.add_argument(
        "--window",
        type=int,
        default=None,
    )
    common.add_argument(
        "--csv",
        default=None,
    )

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    ss_parser = subparsers.add_parser(
        "ss",
        parents=[common],
    )
    ss_parser.add_argument(
        "--output",
        default=MODES["ss"].default_output,
    )
    ss_parser.set_defaults(mode_key="ss")

    start_stop_parser = subparsers.add_parser(
        "start-stop",
        aliases=["start_stop"],
        parents=[common],
    )
    start_stop_parser.add_argument(
        "--output",
        default=MODES["start-stop"].default_output,
    )
    start_stop_parser.set_defaults(mode_key="start-stop")

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    mode = MODES[args.mode_key]
    datasets = (
        tuple(d for d in DATASETS if d[0] in set(args.datasets))
        if args.datasets
        else DATASETS
    )
    if args.csv is not None:
        export_csv(
            mode,
            args.csv,
            max_positives=args.max_positives,
            window=args.window,
            datasets=datasets,
        )
    else:
        plot(
            mode,
            args.output,
            max_positives=args.max_positives,
            window=args.window,
            datasets=datasets,
        )


if __name__ == "__main__":
    main()
