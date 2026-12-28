#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import wavelet_signal
from _plot import plt
from numpy.typing import NDArray
from scipy.signal import oaconvolve

Interval: TypeAlias = tuple[int, int, int, int]
PlotName: TypeAlias = Literal["introns", "exons", "controls-gtag", "controls-aggt"]

PLOT_NAMES: tuple[PlotName, ...] = (
    "introns",
    "exons",
    "controls-gtag",
    "controls-aggt",
)
REPEAT_FEATURES: tuple[str, ...] = (
    "repeat_region",
    "mobile_element",
    "mobile_genetic_element",
    "CENTROMERIC_REPEAT",
    "TELOMERIC_REPEAT",
    "LONG_TERMINAL_REPEAT",
)
DEFAULT_VMAX: float = 2.0


def sort_intervals(intervals: Sequence[Interval]) -> list[Interval]:
    return sorted(intervals, key=lambda x: (x[2] - x[1], x))


def merge_closed(
    spans: Sequence[tuple[int, int]],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    merged = wavelet_signal.merge_spans(spans)
    if not merged:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    arr = np.asarray(merged, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def overlaps(
    starts: NDArray[np.int64], ends: NDArray[np.int64], gs: int, ge: int
) -> bool:
    if len(starts) == 0:
        return False
    idx = int(np.searchsorted(starts, ge, side="right"))
    return idx > 0 and int(ends[idx - 1]) >= gs


def lowercase_spans(raw: NDArray[np.uint8]) -> list[tuple[int, int]]:
    if len(raw) == 0:
        return []
    padded = np.zeros(len(raw) + 2, dtype=np.int8)
    padded[1:-1] = (raw >= 97) & (raw <= 122)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1) + 1
    ends = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def read_fasta_masked(
    path: wavelet_signal.PathInput,
    exclude_contigs: Sequence[str] = (),
) -> tuple[list[str], list[NDArray[np.uint8]], list[tuple[int, int, int]]]:
    excluded = set(exclude_contigs)
    records: dict[str, tuple[NDArray[np.uint8], list[tuple[int, int]]]] = {}
    name: str | None = None
    buf = bytearray()

    def flush() -> None:
        nonlocal name, buf
        assert name is not None
        if name not in excluded:
            if not buf:
                raise ValueError(f"{path}: empty FASTA record '{name}'")
            raw = np.frombuffer(buf, np.uint8)
            records[name] = (wavelet_signal.LUT[raw].copy(), lowercase_spans(raw))
        name, buf = None, bytearray()

    with wavelet_signal.open_text(path) as handle:
        for lineno, line in enumerate(handle, 1):
            t = line.strip()
            if t.startswith(">"):
                if name is not None:
                    flush()
                parts = t[1:].split()
                if not parts or parts[0] in records:
                    raise ValueError(f"{path}:{lineno}: missing or duplicate FASTA ID")
                name = parts[0]
            elif t:
                if name is None:
                    raise ValueError(f"{path}:{lineno}: expected a FASTA header")
                if name not in excluded:
                    buf.extend("".join(t.split()).encode("ascii"))
    if name is None:
        raise ValueError(f"{path}: no FASTA records")
    flush()
    names = sorted(records)
    if not names:
        raise ValueError("No contigs remaining after exclusion")
    seqs = [records[n][0] for n in names]
    soft_repeats = [
        (cid, s, e) for cid, n in enumerate(names) for s, e in records[n][1]
    ]
    return names, seqs, soft_repeats


def parse_spliced_features(
    gff: wavelet_signal.PathInput,
    name_to_id: dict[str, int],
    lens: Sequence[int],
) -> tuple[list[Interval], list[Interval], list[tuple[int, int, int]]]:
    _, txs, repeats = wavelet_signal.read_gff_exons(
        gff, name_to_id, lens, REPEAT_FEATURES
    )
    exons = {
        (cid, s, e, strand) for (cid, _, strand), spans in txs.items() for s, e in spans
    }
    introns = {
        (cid, a_end + 1, b_start - 1, strand)
        for (cid, _, strand), spans in txs.items()
        for (_, a_end), (b_start, _) in pairwise(spans)
        if b_start - 1 >= a_end + 1
    }
    if not exons:
        raise ValueError("No spliced exon features found in GFF3")
    return sort_intervals(list(exons)), sort_intervals(list(introns)), repeats


def sample_motif_controls(
    target_lengths: Sequence[int],
    excl_s: NDArray[np.int64],
    excl_e: NDArray[np.int64],
    rep_s: NDArray[np.int64],
    rep_e: NDArray[np.int64],
    lens: Sequence[int],
    offs: Sequence[int],
    seqs: Sequence[NDArray[np.uint8]],
    gtag: bool,
    radius: int = 300,
    seed: int = 42,
) -> list[Interval]:
    motifs = ((2, 3, 0, 2), (1, 3, 0, 1)) if gtag else ((0, 2, 2, 3), (0, 1, 1, 3))
    start_shift, end_shift, end_margin = (1, 2, 0) if gtag else (3, 0, 2)
    rng = np.random.default_rng(seed)
    valid_cids = [cid for cid, clen in enumerate(lens) if clen >= 3]
    if not valid_cids or not target_lengths:
        raise ValueError("Could not place any control intervals")
    weights = np.asarray([lens[cid] for cid in valid_cids], dtype=np.float64)
    weights /= weights.sum()
    chosen_cids = rng.choice(valid_cids, size=len(target_lengths), p=weights)
    by_cid: dict[int, list[int]] = {}
    for ri, cid in enumerate(chosen_cids):
        by_cid.setdefault(int(cid), []).append(ri)

    result: list[Interval | None] = [None] * len(target_lengths)
    for cid, ris in by_cid.items():
        seq = seqs[cid]
        clen = lens[cid]
        off = offs[cid]
        cand_pos = []
        for s0, s1, _, _ in motifs:
            starts = np.flatnonzero((seq[:-1] == s0) & (seq[1:] == s1)) + start_shift
            starts = starts[starts <= clen].astype(np.int32, copy=False)
            cand_pos.append(starts)
        remaining = list(ris)
        for _ in range(200):
            if not remaining:
                break
            nxt: list[int] = []
            for ri in remaining:
                si = int(rng.random() >= 0.5)
                starts = cand_pos[si]
                placed: Interval | None = None
                if len(starts):
                    start = int(starts[int(rng.integers(0, len(starts)))])
                    end = start + target_lengths[ri] - 1
                    e_idx = end - end_shift
                    if end + end_margin <= clen and 0 <= e_idx and e_idx + 1 < clen:
                        _, _, e0, e1 = motifs[si]
                        if int(seq[e_idx]) == e0 and int(seq[e_idx + 1]) == e1:
                            gs, ge = off + start, off + end
                            if (
                                not overlaps(excl_s, excl_e, gs, ge)
                                and not overlaps(rep_s, rep_e, gs - radius, gs + radius)
                                and not overlaps(rep_s, rep_e, ge - radius, ge + radius)
                            ):
                                placed = (cid, start, end, si)
                if placed is not None:
                    result[ri] = placed
                else:
                    nxt.append(ri)
            remaining = nxt

    out = [iv for iv in result if iv is not None]
    if not out:
        raise ValueError("Could not place any control intervals")
    return sort_intervals(out)


def energy_scalogram(
    codes: NDArray[np.uint8],
    scales: Sequence[int],
    cycle: int = 1,
    mapping: wavelet_signal.ComplexMapping = "WS",
) -> NDArray[np.float32]:
    if len(codes) == 0 or not scales:
        return np.empty((len(codes), len(scales)), dtype=np.float32)
    sig = wavelet_signal.map_table(mapping).astype(np.complex64)[codes]
    out = np.empty((len(codes), len(scales)), dtype=np.float32)
    for j, w in enumerate(scales):
        kernel = (
            wavelet_signal.cycle_wavelet(w, cycle)[::-1].conj().astype(np.complex64)
        )
        off = w // 2
        coeff = oaconvolve(sig, kernel, mode="full")[off : off + len(codes)]
        out[:, j] = (coeff.real * coeff.real + coeff.imag * coeff.imag).astype(
            np.float32
        )
    return out


def render_stacked(
    data: NDArray[np.float32],
    interval_count: int,
    scales: Sequence[int],
    radius: int,
    boundary: Literal["start", "end"],
    out_path: Path,
    dpi: int = 300,
    vmax: float = DEFAULT_VMAX,
) -> None:
    extent = (-radius - 0.5, radius + 0.5, 0, interval_count)
    fig, axes = plt.subplots(
        1,
        len(scales),
        figsize=((5.2 if len(scales) == 1 else 4.1) * len(scales), 4.8),
        layout="constrained",
        squeeze=False,
    )
    for s_idx, ax in enumerate(axes[0]):
        im = ax.imshow(
            data[:, s_idx],
            aspect="auto",
            origin="lower",
            interpolation="nearest",
            extent=extent,
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
        )
        fig.colorbar(im, ax=ax, pad=0.01)
        ax.set(
            xlabel=f"Position from {boundary} boundary (bp)",
            ylabel="Interval rank" if s_idx == 0 else "",
            ylim=extent[2:],
            xlim=extent[:2],
        )
        ax.set_xticks(
            (-radius, 0, radius), (f"-{radius}", "0", f"+{radius}"), fontsize=8
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_stacked(
    fasta: wavelet_signal.PathInput,
    gff: wavelet_signal.PathInput,
    out_dir: Path,
    plots: Sequence[PlotName] = PLOT_NAMES,
    scales: Sequence[int] = (4,),
    cycle: int = 1,
    mapping: wavelet_signal.ComplexMapping = "WS",
    rows: int = 1500,
    radius: int = 300,
    seed: int = 42,
    dpi: int = 300,
    vmax: float = DEFAULT_VMAX,
    exclude_contigs: Sequence[str] = (),
) -> list[Path]:
    names, seqs, soft_repeats = read_fasta_masked(fasta, exclude_contigs)
    lens = [len(c) for c in seqs]
    offs = [0]
    for clen in lens[:-1]:
        offs.append(offs[-1] + clen)

    exons, introns, gff_repeats = parse_spliced_features(
        gff, {n: i for i, n in enumerate(names)}, lens
    )
    ex_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in exons]
    in_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in introns]
    rep_s, rep_e = merge_closed(
        [(offs[c] + s, offs[c] + e) for c, s, e in gff_repeats + soft_repeats]
    )
    del gff_repeats, soft_repeats

    groups: dict[PlotName, list[Interval]] = {}
    for name in plots:
        if name == "exons":
            groups[name] = exons
        elif name == "introns":
            if not introns:
                raise ValueError("No intron features found in GFF3")
            groups[name] = introns
        elif name == "controls-gtag":
            if not introns:
                raise ValueError("No intron features found in GFF3")
            ex_in_s, ex_in_e = merge_closed(ex_spans + in_spans)
            groups[name] = sample_motif_controls(
                [e - s + 1 for _, s, e, _ in introns],
                ex_in_s,
                ex_in_e,
                rep_s,
                rep_e,
                lens,
                offs,
                seqs,
                gtag=True,
                radius=radius,
                seed=seed,
            )
        elif name == "controls-aggt":
            ex_s, ex_e = merge_closed(ex_spans)
            groups[name] = sample_motif_controls(
                [e - s + 1 for _, s, e, _ in exons],
                ex_s,
                ex_e,
                rep_s,
                rep_e,
                lens,
                offs,
                seqs,
                gtag=False,
                radius=radius,
                seed=seed,
            )

    n_w, win = len(scales), 2 * radius + 1
    by_cs: dict[tuple[int, int], list[tuple[PlotName, int, int, int]]] = {}
    cnts: dict[PlotName, NDArray[np.int64]] = {}
    tots: dict[PlotName, NDArray[np.float64]] = {}
    iv_counts: dict[PlotName, int] = {}
    for plot_name, ivs in groups.items():
        if not ivs:
            raise ValueError("intervals must be non-empty")
        ordered = sort_intervals(ivs)
        n_iv, rc = len(ordered), min(rows, len(ordered))
        iv_counts[plot_name] = n_iv
        cnts[plot_name] = np.zeros((rc, 2, n_w, win), dtype=np.int64)
        tots[plot_name] = np.zeros((rc, 2, n_w, win), dtype=np.float64)
        for ri in range(rc):
            for cid, start, end, strand in ordered[
                (ri * n_iv) // rc : ((ri + 1) * n_iv) // rc
            ]:
                by_cs.setdefault((cid, strand), []).append((plot_name, ri, start, end))

    del exons, introns, ex_spans, in_spans, rep_s, rep_e, groups
    gc.collect()

    for (cid, strand), items in sorted(by_cs.items()):
        clen = lens[cid]
        codes = seqs[cid] if strand == 0 else wavelet_signal.revcomp(seqs[cid])
        mat = energy_scalogram(codes, scales, cycle, mapping)
        for plot_name, ri, start, end in items:
            first = start - 1 if strand == 0 else clen - end
            cnt = cnts[plot_name]
            tot = tots[plot_name]
            for bi, center in ((0, first), (1, first + end - start)):
                cl, cr = max(0, center - radius), min(clen, center + radius + 1)
                if cr <= cl:
                    continue
                vals = mat[cl:cr].astype(np.float64).T
                dx0, dx1 = cl - (center - radius), cr - (center - radius)
                finite = np.isfinite(vals)
                cnt[ri, bi, :, dx0:dx1] += finite
                tot[ri, bi, :, dx0:dx1] += np.where(finite, vals, 0.0)
        del mat, codes
        gc.collect()

    written: list[Path] = []
    for plot_name, iv_count in iv_counts.items():
        cnt = cnts[plot_name]
        tot = tots[plot_name]
        agg = np.full(cnt.shape, np.nan, dtype=np.float32)
        nz = cnt > 0
        agg[nz] = (tot[nz] / cnt[nz]).astype(np.float32)
        for bi, boundary in ((0, "start"), (1, "end")):
            path = out_dir / plot_name / f"{boundary}.png"
            render_stacked(
                agg[:, bi],
                iv_count,
                scales,
                radius,
                boundary,
                path,
                dpi=dpi,
                vmax=vmax,
            )
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("fasta", type=Path)
    p.add_argument("-g", "--gff", type=Path, required=True)
    p.add_argument(
        "-P", "--plots", nargs="+", choices=("all", *PLOT_NAMES), default=["all"]
    )
    p.add_argument("-o", "--out", type=Path, default=Path("plots/stacked"))
    p.add_argument("-n", "--rows", type=int, default=1500)
    p.add_argument("--radius", type=int, default=300)
    p.add_argument("-s", "--seed", type=int, default=42)
    p.add_argument("--scales", default="4")
    p.add_argument("--cycle", type=int, default=1)
    p.add_argument("-m", "--mapping", choices=("MK", "WS", "RY"), default="WS")
    p.add_argument("--vmax", type=float, default=DEFAULT_VMAX)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--exclude-contigs", nargs="*", default=())
    args = p.parse_args(argv)
    selected: list[PlotName] = (
        list(PLOT_NAMES)
        if "all" in args.plots
        else [n for n in PLOT_NAMES if n in args.plots]
    )
    plot_stacked(
        args.fasta,
        args.gff,
        args.out,
        plots=selected,
        scales=wavelet_signal.parse_ints(args.scales),
        cycle=args.cycle,
        mapping=args.mapping,
        rows=args.rows,
        radius=args.radius,
        seed=args.seed,
        dpi=args.dpi,
        vmax=args.vmax,
        exclude_contigs=args.exclude_contigs,
    )


if __name__ == "__main__":
    main()
