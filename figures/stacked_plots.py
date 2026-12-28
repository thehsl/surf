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


def overlaps_vec(
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    pos: NDArray[np.int64],
) -> NDArray[np.bool_]:
    if len(starts) == 0:
        return np.zeros(len(pos), dtype=np.bool_)
    idx = np.searchsorted(starts, pos, side="right")
    hit = idx > 0
    out = np.zeros(len(pos), dtype=np.bool_)
    if np.any(hit):
        out[hit] = ends[idx[hit] - 1] >= pos[hit]
    return out


def parse_spliced_features(
    gff: wavelet_signal.PathInput,
    name_to_id: dict[str, int],
    lens: Sequence[int],
) -> tuple[list[Interval], list[Interval]]:
    _, txs, _ = wavelet_signal.read_gff_exons(gff, name_to_id, lens)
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
    return sort_intervals(list(exons)), sort_intervals(list(introns))


def sample_motif_controls(
    target_lengths: Sequence[int],
    excl_s: NDArray[np.int64],
    excl_e: NDArray[np.int64],
    lens: Sequence[int],
    offs: Sequence[int],
    seqs: Sequence[NDArray[np.uint8]],
    gtag: bool,
    seed: int = 42,
) -> list[Interval]:
    motifs = ((2, 3, 0, 2), (1, 3, 0, 1)) if gtag else ((0, 2, 2, 3), (0, 1, 1, 3))
    start_shift, end_shift, end_margin = (1, 2, 0) if gtag else (3, 0, 2)
    valid_cids = [cid for cid, clen in enumerate(lens) if clen >= 3]
    if not valid_cids or not target_lengths:
        raise ValueError("Could not place any control intervals")

    rng = np.random.default_rng(seed)
    tlen_arr = np.asarray(target_lengths, dtype=np.int64)
    weights = np.asarray([lens[cid] for cid in valid_cids], dtype=np.float64)
    weights /= weights.sum()
    by_cid: dict[int, list[int]] = {}
    for ri, cid in enumerate(
        rng.choice(valid_cids, size=len(target_lengths), p=weights)
    ):
        by_cid.setdefault(int(cid), []).append(ri)

    result: list[Interval | None] = [None] * len(target_lengths)
    for cid, ris in by_cid.items():
        seq, clen, off = seqs[cid], lens[cid], offs[cid]
        cand_pos: list[NDArray[np.int64]] = []
        for s0, s1, _, _ in motifs:
            starts = (
                np.flatnonzero((seq[:-1] == s0) & (seq[1:] == s1)).astype(np.int64)
                + start_shift
            )
            starts = starts[starts <= clen]
            if len(starts):
                starts = starts[~overlaps_vec(excl_s, excl_e, off + starts)]
            cand_pos.append(starts)

        rem = np.asarray(ris, dtype=np.int64)
        for _ in range(200):
            if len(rem) == 0:
                break
            si_arr = rng.integers(0, 2, size=len(rem))
            keep = np.ones(len(rem), dtype=np.bool_)
            for si in (0, 1):
                pool = cand_pos[si]
                sub = np.flatnonzero(si_arr == si)
                if len(pool) == 0 or len(sub) == 0:
                    continue
                picks = pool[rng.integers(0, len(pool), size=len(sub))]
                ends = picks + tlen_arr[rem[sub]] - 1
                e_idx = ends - end_shift
                ok = (ends + end_margin <= clen) & (e_idx >= 0) & (e_idx + 1 < clen)
                if not np.any(ok):
                    continue
                sub, picks, ends, e_idx = sub[ok], picks[ok], ends[ok], e_idx[ok]
                _, _, e0, e1 = motifs[si]
                good = (
                    (seq[e_idx] == e0)
                    & (seq[e_idx + 1] == e1)
                    & ~overlaps_vec(excl_s, excl_e, off + ends)
                )
                for idx_pos, st_v, en_v in zip(
                    sub[good], picks[good], ends[good], strict=True
                ):
                    result[int(rem[idx_pos])] = (cid, int(st_v), int(en_v), si)
                    keep[idx_pos] = False
            rem = rem[keep]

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
        coeff = oaconvolve(sig, kernel, mode="full")[w // 2 : w // 2 + len(codes)]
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
    genome = wavelet_signal.read_fasta(fasta)
    excluded = set(exclude_contigs)
    names = sorted(n for n in genome if n not in excluded)
    if not names:
        raise ValueError("No contigs remaining after exclusion")
    seqs = [genome.pop(n) for n in names]
    del genome
    lens = [len(c) for c in seqs]
    offs = [0]
    for clen in lens[:-1]:
        offs.append(offs[-1] + clen)

    exons, introns = parse_spliced_features(
        gff, {n: i for i, n in enumerate(names)}, lens
    )
    ex_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in exons]
    in_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in introns]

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
            groups[name] = sample_motif_controls(
                [e - s + 1 for _, s, e, _ in introns],
                *merge_closed(ex_spans + in_spans),
                lens,
                offs,
                seqs,
                gtag=True,
                seed=seed,
            )
        elif name == "controls-aggt":
            groups[name] = sample_motif_controls(
                [e - s + 1 for _, s, e, _ in exons],
                *merge_closed(ex_spans),
                lens,
                offs,
                seqs,
                gtag=False,
                seed=seed,
            )

    n_w, win = len(scales), 2 * radius + 1
    by_cs: dict[tuple[int, int], list[tuple[PlotName, int, int, int]]] = {}
    cnts: dict[PlotName, NDArray[np.int64]] = {}
    tots: dict[PlotName, NDArray[np.float64]] = {}
    iv_counts: dict[PlotName, int] = {}
    for plot_name, ivs in groups.items():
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

    del exons, introns, ex_spans, in_spans, groups
    gc.collect()

    for (cid, strand), items in sorted(by_cs.items()):
        clen = lens[cid]
        codes = seqs[cid] if strand == 0 else wavelet_signal.revcomp(seqs[cid])
        mat = energy_scalogram(codes, scales, cycle, mapping)
        for plot_name, ri, start, end in items:
            first = start - 1 if strand == 0 else clen - end
            cnt, tot = cnts[plot_name], tots[plot_name]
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
        cnt, tot = cnts[plot_name], tots[plot_name]
        agg = np.full(cnt.shape, np.nan, dtype=np.float32)
        nz = cnt > 0
        agg[nz] = (tot[nz] / cnt[nz]).astype(np.float32)
        for bi, boundary in ((0, "start"), (1, "end")):
            path = out_dir / plot_name / f"{boundary}.png"
            render_stacked(
                agg[:, bi], iv_count, scales, radius, boundary, path, dpi, vmax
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
