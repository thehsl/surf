#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Literal, TypeAlias

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import wavelet_signal
from numpy.typing import NDArray
from scipy.signal import oaconvolve

plt.rcParams["svg.fonttype"] = "none"

Interval: TypeAlias = tuple[int, int, int, int]
PlotName: TypeAlias = Literal["introns", "exons", "controls-gtag", "controls-aggt"]
Component: TypeAlias = Literal["re", "im"]

PLOT_NAMES: tuple[PlotName, ...] = (
    "introns",
    "exons",
    "controls-gtag",
    "controls-aggt",
)
COMPONENTS: tuple[Component, ...] = ("re", "im")
DEFAULT_SCALES: tuple[int, ...] = (4, 8, 16, 32, 64, 128)


REPEAT_FEATURES: tuple[str, str] = ("repeat_region", "mobile_element")


def sort_intervals(intervals: Sequence[Interval]) -> list[Interval]:
    return sorted(intervals, key=lambda x: (x[2] - x[1], x))


def merge_closed(
    spans: Sequence[tuple[int, int]],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if not spans:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    ordered = sorted(spans)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    arr = np.asarray(merged, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def parse_exons_introns(
    gff: wavelet_signal.PathInput,
    name_to_id: dict[str, int],
    lens: Sequence[int],
) -> tuple[list[Interval], list[Interval], list[tuple[int, int, int]]]:
    exons: set[Interval] = set()
    repeats: list[tuple[int, int, int]] = []
    tx_exons: dict[tuple[str, int], list[Interval]] = defaultdict(list)
    with wavelet_signal.open_text(gff) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            t = line.rstrip("\r\n")
            if not t or t.startswith("#"):
                continue
            cols = t.split("\t")
            if len(cols) != 9:
                continue
            cid = name_to_id.get(cols[0])
            if cid is None:
                continue
            ftype = cols[2]
            if ftype in REPEAT_FEATURES:
                s, e = int(cols[3]), int(cols[4])
                if 1 <= s <= e <= lens[cid]:
                    repeats.append((cid, s, e))
                continue
            if ftype != "exon" or cols[6] not in ("+", "-"):
                continue
            s, e = int(cols[3]), int(cols[4])
            if not (1 <= s <= e <= lens[cid]):
                continue
            strand = 0 if cols[6] == "+" else 1
            iv: Interval = (cid, s, e, strand)
            exons.add(iv)
            for p in wavelet_signal.parse_attrs(cols[8]).get("Parent", "").split(","):
                if p.strip():
                    tx_exons[(p.strip(), strand)].append(iv)
    if not exons:
        raise ValueError("No exon features found in GFF3")
    introns = {
        (raw[0][0], a[2] + 1, b[1] - 1, raw[0][3])
        for raw in tx_exons.values()
        for a, b in pairwise(sorted(set(raw), key=lambda x: (x[1], x[2])))
        if b[1] - 1 >= a[2] + 1
    }
    return sort_intervals(list(exons)), sort_intervals(list(introns)), repeats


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
    cand_cid, cand_pos, end_sites = [], [], []
    for s0, s1, e0, e1 in motifs:
        cc, cp, es = [], [], []
        for cid, seq in enumerate(seqs):
            if len(seq) < 3:
                continue
            starts = np.flatnonzero((seq[:-1] == s0) & (seq[1:] == s1)) + start_shift
            starts = starts[starts <= len(seq)]
            if len(starts):
                cc.append(np.full(len(starts), cid, dtype=np.int64))
                cp.append(starts)
            ends = np.flatnonzero((seq[:-1] == e0) & (seq[1:] == e1)) + (
                end_shift + offs[cid]
            )
            if len(ends):
                es.append(ends)
        cand_cid.append(np.concatenate(cc) if cc else np.empty(0, dtype=np.int64))
        cand_pos.append(np.concatenate(cp) if cp else np.empty(0, dtype=np.int64))
        arr_e = np.concatenate(es) if es else np.empty(0, dtype=np.int64)
        arr_e.sort()
        end_sites.append(arr_e)

    rng = np.random.default_rng(seed)
    result: list[Interval | None] = [None] * len(target_lengths)
    remaining = list(range(len(target_lengths)))
    for _ in range(200):
        if not remaining:
            break
        nxt: list[int] = []
        for ri in remaining:
            rlen = target_lengths[ri]
            si = int(rng.random() >= 0.5)
            placed: Interval | None = None
            if len(cand_pos[si]) and len(end_sites[si]):
                pick = int(rng.integers(0, len(cand_pos[si])))
                cid, start = int(cand_cid[si][pick]), int(cand_pos[si][pick])
                end = start + rlen - 1
                gs, ge = offs[cid] + start, offs[cid] + end
                if end + end_margin <= lens[cid]:
                    ei = int(np.searchsorted(end_sites[si], ge))
                    ex_i = int(np.searchsorted(excl_s, ge, side="right"))
                    if (
                        ei < len(end_sites[si])
                        and int(end_sites[si][ei]) == ge
                        and (ex_i == 0 or int(excl_e[ex_i - 1]) < gs)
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


def scalogram(
    codes: NDArray[np.uint8],
    scales: Sequence[int],
    cycle: int = 1,
    mapping: wavelet_signal.ComplexMapping = "MK",
    component: Component = "re",
) -> NDArray[np.float32]:
    if len(codes) == 0 or not scales:
        return np.empty((len(codes), len(scales)), dtype=np.float32)
    sig = wavelet_signal.map_table(mapping)[codes]
    out = np.empty((len(codes), len(scales)), dtype=np.float32)
    for j, w in enumerate(scales):
        kernel = wavelet_signal.cycle_wavelet(w, cycle)[::-1].conj()
        off = w - w // 2
        coeff = oaconvolve(sig, kernel, mode="full")[off : off + len(codes)]
        vals = coeff.imag if component == "im" else coeff.real
        out[:, j] = vals.astype(np.float32)
    return out


def aggregate_boundaries(
    intervals: Sequence[Interval],
    lens: Sequence[int],
    plus_mats: Sequence[NDArray[np.float32]],
    minus_mats: Sequence[NDArray[np.float32]],
    rows: int,
    radius: int,
) -> NDArray[np.float32]:
    if not intervals:
        raise ValueError("intervals must be non-empty")
    ordered = sort_intervals(intervals)
    n_iv, rc = len(ordered), min(rows, len(ordered))
    n_w, win = plus_mats[0].shape[1], 2 * radius + 1
    out = np.full((rc, 2, n_w, win), np.nan, dtype=np.float32)
    for ri in range(rc):
        batch = ordered[(ri * n_iv) // rc : ((ri + 1) * n_iv) // rc]
        cnt = np.zeros((2, n_w, win), dtype=np.int64)
        tot = np.zeros((2, n_w, win), dtype=np.float64)
        for cid, start, end, strand in batch:
            clen = lens[cid]
            first = start - 1 if strand == 0 else clen - end
            mat = plus_mats[cid] if strand == 0 else minus_mats[cid]
            for bi, center in ((0, first), (1, first + end - start)):
                cl, cr = max(0, center - radius), min(clen, center + radius + 1)
                if cr <= cl:
                    continue
                vals = mat[cl:cr].astype(np.float64).T
                dx0, dx1 = cl - (center - radius), cr - (center - radius)
                finite = np.isfinite(vals)
                cnt[bi, :, dx0:dx1] += finite
                tot[bi, :, dx0:dx1] += np.where(finite, vals, 0.0)
        nz = cnt > 0
        out[ri, nz] = (tot[nz] / cnt[nz]).astype(np.float32)
    return out


def render_stacked(
    data: NDArray[np.float32],
    interval_count: int,
    scales: Sequence[int],
    radius: int,
    boundary: Literal["start", "end"],
    out_path: Path,
    dpi: int = 300,
) -> None:
    extent = (-radius - 0.5, radius + 0.5, 0, interval_count)
    finite = data[np.isfinite(data)]
    vlim = float(np.max(np.abs(finite))) if finite.size else 1.0
    if vlim <= 0.0:
        vlim = 1.0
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
            cmap="RdBu_r",
            vmin=-vlim,
            vmax=vlim,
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
    components: Sequence[Component] = COMPONENTS,
    scales: Sequence[int] = DEFAULT_SCALES,
    cycle: int = 1,
    mapping: wavelet_signal.ComplexMapping = "MK",
    rows: int = 1500,
    radius: int = 300,
    seed: int = 42,
    dpi: int = 300,
) -> list[Path]:
    genome = wavelet_signal.read_fasta(fasta)
    names = sorted(genome)
    seqs = [genome[n] for n in names]
    lens = [len(c) for c in seqs]
    offs = [0]
    for clen in lens[:-1]:
        offs.append(offs[-1] + clen)

    exons, introns, repeats = parse_exons_introns(
        gff, {n: i for i, n in enumerate(names)}, lens
    )
    ex_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in exons]
    in_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in introns]
    rep_spans = [(offs[c] + s, offs[c] + e) for c, s, e in repeats]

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
                *merge_closed(ex_spans + in_spans + rep_spans),
                lens,
                offs,
                seqs,
                gtag=True,
                seed=seed,
            )
        elif name == "controls-aggt":
            groups[name] = sample_motif_controls(
                [e - s + 1 for _, s, e, _ in exons],
                *merge_closed(ex_spans + rep_spans),
                lens,
                offs,
                seqs,
                gtag=False,
                seed=seed,
            )

    written: list[Path] = []
    for component in components:
        plus_mats = [scalogram(c, scales, cycle, mapping, component) for c in seqs]
        minus_mats = [
            scalogram(wavelet_signal.revcomp(c), scales, cycle, mapping, component)
            for c in seqs
        ]
        for plot_name, ivs in groups.items():
            agg = aggregate_boundaries(ivs, lens, plus_mats, minus_mats, rows, radius)
            for bi, boundary in ((0, "start"), (1, "end")):
                path = out_dir / plot_name / component / f"{boundary}.png"
                render_stacked(
                    agg[:, bi], len(ivs), scales, radius, boundary, path, dpi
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
    p.add_argument(
        "--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS)
    )
    p.add_argument("--scales", default=",".join(str(w) for w in DEFAULT_SCALES))
    p.add_argument("--cycle", type=int, default=1)
    p.add_argument("-m", "--mapping", choices=("MK", "WS", "RY"), default="MK")
    p.add_argument("--dpi", type=int, default=300)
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
        components=args.components,
        scales=wavelet_signal.parse_ints(args.scales),
        cycle=args.cycle,
        mapping=args.mapping,
        rows=args.rows,
        radius=args.radius,
        seed=args.seed,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
