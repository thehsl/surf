from __future__ import annotations

import gzip
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from os import PathLike
from pathlib import Path
from typing import IO, Literal, TypeAlias, cast
from urllib.parse import unquote

import numpy as np
from numpy.typing import NDArray

PathInput: TypeAlias = str | PathLike[str]
Component: TypeAlias = Literal["approx", "detail"]
Interval: TypeAlias = tuple[int, int, int, int]

LUT = np.full(256, 4, np.uint8)
for _code, _val in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3), strict=True):
    LUT[_code] = _val
COMPLEMENT = np.array([3, 2, 1, 0, 4], np.uint8)

HAAR_HALF_WIDTHS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
INDEP_MAPS: tuple[int, int, int] = (0, 2, 4)
ORTHO_HAAR_OPS: tuple[tuple[int, int, int, int, float], ...] = (
    (-64, 0, 0, 64, 1.0),
    (-64, 0, 0, 64, -1.0),
    (-64, -32, -32, 0, -1.0),
    (-32, -16, -16, 0, -1.0),
    (-16, -8, -8, 0, -1.0),
    (-8, -4, -4, 0, -1.0),
    (-4, -2, -2, 0, -1.0),
    (-4, -3, -3, -2, -1.0),
    (-2, -1, -1, 0, -1.0),
    (0, 32, 32, 64, -1.0),
    (0, 16, 16, 32, -1.0),
    (0, 8, 8, 16, -1.0),
    (0, 4, 4, 8, -1.0),
    (0, 2, 2, 4, -1.0),
    (0, 1, 1, 2, -1.0),
    (2, 3, 3, 4, -1.0),
)
ROOTS = np.array([1.0, 1.0j, -1.0, -1.0j], np.complex128)
MAPPINGS = np.array(
    [
        [ROOTS[0]] * 6,
        [ROOTS[1], ROOTS[1], ROOTS[2], ROOTS[2], ROOTS[3], ROOTS[3]],
        [ROOTS[2], ROOTS[3], ROOTS[1], ROOTS[3], ROOTS[1], ROOTS[2]],
        [ROOTS[3], ROOTS[2], ROOTS[3], ROOTS[1], ROOTS[2], ROOTS[1]],
        [0.0] * 6,
    ],
    dtype=np.complex128,
)
INV_SQRT2 = 1.0 / math.sqrt(2.0)


@dataclass(frozen=True)
class HaarConv:
    seq: str
    signal: NDArray[np.complex128]
    kernel: NDArray[np.complex128]
    conv: NDArray[np.complex128]
    energy: NDArray[np.float64]


@dataclass(frozen=True)
class HaarSpecs:
    scales: list[int]
    kernels: list[Component]
    half_widths: list[int]


@dataclass(frozen=True)
class RegionEnergy:
    component: Component
    period: float
    genome_mean_energy: float
    exon_mean_energy: float
    intron_mean_energy: float
    ss5_mean_energy: float
    ss3_mean_energy: float
    genome_bp: int
    exon_bp: int
    intron_bp: int
    ss5_bp: int
    ss3_bp: int


@dataclass(frozen=True)
class SplitData:
    x_fit: NDArray[np.float32]
    y_fit: NDArray[np.int8]
    x_eval: NDArray[np.float32]
    y_eval: NDArray[np.int8]


@dataclass(frozen=True)
class BinarySiteData:
    donor: SplitData
    acceptor: SplitData


@dataclass(frozen=True)
class AbsPlot:
    rel_dir: str
    boundary: str
    component: str
    interval_count: int
    data: NDArray[np.float32]


@dataclass(frozen=True)
class RoiPlot:
    rel_dir: str
    component: str
    contig: str
    start: int
    end: int
    strand: str
    upstream_flank: int
    downstream_flank: int
    body_end: int
    view_span: int
    panel: NDArray[np.float64]
    matching_exons: list[list[tuple[int, int]]]


def _open_text(path: PathInput) -> IO[str]:
    p = str(path)
    return cast(
        IO[str],
        (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8"),
    )


def _is_approx(component: str) -> bool:
    if component == "approx":
        return True
    if component == "detail":
        return False
    raise ValueError(f"Unknown component: {component}")


def _map_table(mapping: int) -> NDArray[np.complex128]:
    if mapping == 0:
        z = MAPPINGS[:, 2]
        return -z.imag + 1j * z.real
    if mapping == 1:
        return MAPPINGS[:, 0]
    if mapping == 2:
        return np.conj(MAPPINGS[:, 4])
    return MAPPINGS[:, mapping % 6]


def _encode_dna(seq: str) -> tuple[str, NDArray[np.uint8]]:
    clean = seq.strip().upper()
    if not clean:
        raise ValueError("Sequence must be non-empty")
    raw = clean.encode("ascii", errors="replace")
    for ch in clean:
        if ch not in "ACGTN":
            raise ValueError(f"Unsupported nucleotide character: {ch}")
    return clean, LUT[np.frombuffer(raw, np.uint8)]


def _read_fasta(path: PathInput) -> dict[str, NDArray[np.uint8]]:
    seqs: dict[str, NDArray[np.uint8]] = {}
    name: str | None = None
    buf = bytearray()

    def flush() -> None:
        nonlocal name, buf
        assert name is not None
        if not buf:
            raise ValueError(f"{path}: empty FASTA record '{name}'")
        seqs[name] = LUT[np.frombuffer(buf, np.uint8)].copy()
        name = None
        buf = bytearray()

    with _open_text(path) as handle:
        for lineno, line in enumerate(handle, 1):
            t = line.strip()
            if t.startswith(">"):
                if name is not None:
                    flush()
                parts = t[1:].split()
                if not parts or parts[0] in seqs:
                    raise ValueError(f"{path}:{lineno}: missing or duplicate FASTA ID")
                name = parts[0]
            elif t:
                if name is None:
                    raise ValueError(f"{path}:{lineno}: expected a FASTA header")
                buf.extend("".join(t.split()).encode("ascii"))
    if name is None:
        raise ValueError(f"{path}: no FASTA records")
    flush()
    return seqs


def _revcomp(codes: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return COMPLEMENT[codes[::-1]]


def _parse_attrs(text: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for item in text.split(";"):
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        if k.endswith("ID") and len(k) > 2 and k[:-2].isdigit():
            k = "ID"
        attrs[k] = unquote(v.strip())
    return attrs


def _complex_prefix(
    codes: NDArray[np.uint8], table: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    out = np.empty(len(codes) + 1, dtype=np.complex128)
    out[0] = 0.0
    np.cumsum(table[codes], out=out[1:])
    return out


def _eval_dwt_at(
    prefix: NDArray[np.complex128],
    pos: NDArray[np.int64],
    half_width: int,
    is_approx: bool,
) -> NDArray[np.complex128]:
    n = len(prefix) - 1
    h = max(half_width, 1)
    q = max(h // 2, 1)
    val = 1.0 / math.sqrt(4.0 * h)

    def rsum(lo: NDArray[np.int64], hi: NDArray[np.int64]) -> NDArray[np.complex128]:
        s = np.clip(lo, 0, n)
        e = np.clip(hi, 0, n)
        return np.where(e > s, prefix[e] - prefix[s], 0.0j)

    if is_approx:
        c_re = rsum(pos - h, pos + h)
        c_im = rsum(pos - h + q, pos + h + q)
    else:
        c_re = rsum(pos - h, pos) - rsum(pos, pos + h)
        c_im = rsum(pos - h + q, pos + q) - rsum(pos + q, pos + h + q)
    return (c_re + 1j * c_im) * val


def _haar_dwt_scalogram(
    codes: NDArray[np.uint8],
    half_widths: Sequence[int],
    is_approx: bool,
    is_phase: bool,
    mapping: int,
) -> NDArray[np.float32]:
    n = len(codes)
    n_w = len(half_widths)
    if n == 0 or n_w == 0:
        return np.empty((n, n_w), dtype=np.float32)
    prefix = _complex_prefix(codes, _map_table(mapping))
    out = np.empty((n, n_w), dtype=np.float32)

    def rsum(lo: NDArray[np.int64], hi: NDArray[np.int64]) -> NDArray[np.complex128]:
        s = np.clip(lo, 0, n)
        e = np.clip(hi, 0, n)
        return np.where(e > s, prefix[e] - prefix[s], 0.0j)

    for j, hw in enumerate(half_widths):
        h = max(hw, 1)
        s = 2 * h
        q = max(h // 2, 1)
        val = 1.0 / math.sqrt(s)
        base = np.arange(math.ceil(n / s), dtype=np.int64) * s
        if is_approx:
            ca = rsum(base, base + s) * val
            cb = rsum(base + q, base + q + s) * val
        else:
            ca = (rsum(base, base + h) - rsum(base + h, base + s)) * val
            cb = (rsum(base + q, base + q + h) - rsum(base + q + h, base + q + s)) * val
        w = (ca + 1j * cb) * INV_SQRT2
        energy = w.real * w.real + w.imag * w.imag
        vals = (
            np.where(energy > 1e-12, np.arctan2(w.imag, w.real), np.nan)
            if is_phase
            else energy
        )
        out[:, j] = np.repeat(vals, s)[:n].astype(np.float32)
    return out


def map_signal(seq: str, mapping: int = 0) -> tuple[str, NDArray[np.complex128]]:
    clean, codes = _encode_dna(seq)
    return clean, _map_table(mapping)[codes]


def haar_kernel(
    half_width: int, component: Component = "detail"
) -> NDArray[np.complex128]:
    approx = _is_approx(component)
    h = max(half_width, 1)
    q = max(h // 2, 1)
    r = h + q - 1
    val = 1.0 / math.sqrt(4.0 * h)
    t = np.arange(-r, r + 1, dtype=np.int64)
    if approx:
        re = np.where((t >= -h) & (t < h), val, 0.0)
        im = np.where((t >= -h + q) & (t < h + q), val, 0.0)
    else:
        re = np.where((t >= -h) & (t < 0), val, np.where((t >= 0) & (t < h), -val, 0.0))
        im = np.where(
            (t >= -h + q) & (t < q),
            val,
            np.where((t >= q) & (t < h + q), -val, 0.0),
        )
    return re + 1j * im


def haar_convolve(
    seq: str,
    half_width: int,
    component: Component = "detail",
    mapping: int = 0,
) -> HaarConv:
    clean, sig = map_signal(seq, mapping)
    kernel = haar_kernel(half_width, component)
    r = len(kernel) // 2
    conv = np.convolve(sig, kernel, mode="full")[r : r + len(sig)]
    energy = conv.real * conv.real + conv.imag * conv.imag
    return HaarConv(seq=clean, signal=sig, kernel=kernel, conv=conv, energy=energy)


def ortho_haar_specs() -> HaarSpecs:
    scales: list[int] = []
    kernels: list[Component] = []
    for a0, a1, b0, b1, sign in ORTHO_HAAR_OPS:
        h = (a1 - a0 + b1 - b0) // 2
        k: Component = "approx" if sign > 0 else "detail"
        scales.extend((h, h, h))
        kernels.extend((k, k, k))
    return HaarSpecs(scales=scales, kernels=kernels, half_widths=list(HAAR_HALF_WIDTHS))


def _base_csum(codes: NDArray[np.uint8]) -> NDArray[np.int32]:
    out = np.zeros((len(codes) + 1, 4), dtype=np.int32)
    for b in range(4):
        np.cumsum(codes == b, out=out[1:, b])
    return out


def _eval_site_features_batch(
    codes: NDArray[np.uint8],
    dinuc_starts: NDArray[np.int64],
    extra_half_width: int = 0,
) -> NDArray[np.float32]:
    ops = list(ORTHO_HAAR_OPS)
    if extra_half_width > 0:
        ew = int(extra_half_width)
        ops.extend([(-ew, 0, 0, ew, 1.0), (-ew, 0, 0, ew, -1.0)])
    n = len(codes)
    csum = _base_csum(codes)
    m0 = dinuc_starts
    m1 = m0 + 2
    out = np.empty((len(dinuc_starts), 3 * len(ops)), dtype=np.float32)

    def rcounts(lo: int, hi: int) -> NDArray[np.float64]:
        base = m0 if hi <= 0 else m1
        s = np.clip(base + lo, 0, n)
        e = np.clip(base + hi, 0, n)
        return np.where((e > s)[:, None], csum[e] - csum[s], 0).astype(np.float64)

    for oi, (a0, a1, b0, b1, sign) in enumerate(ops):
        w = rcounts(a0, a1) + sign * rcounts(b0, b1)
        norm = 1.0 / math.sqrt(a1 - a0 + b1 - b0)
        b = oi * 3
        out[:, b] = ((w[:, 0] - w[:, 3]) * INV_SQRT2 * norm).astype(np.float32)
        out[:, b + 1] = ((w[:, 1] - w[:, 2]) * INV_SQRT2 * norm).astype(np.float32)
        out[:, b + 2] = ((w[:, 0] - w[:, 1] - w[:, 2] + w[:, 3]) * 0.5 * norm).astype(
            np.float32
        )
    return out


def _is_rrna_attrs(ftype: str, attrs: dict[str, str]) -> bool:
    return (
        ftype == "rRNA"
        or attrs.get("gbkey") == "rRNA"
        or attrs.get("biotype") == "rRNA"
        or attrs.get("gene_biotype") == "rRNA"
        or attrs.get("product", "").endswith("ribosomal RNA")
        or attrs.get("description", "").endswith("ribosomal RNA")
    )


def _parse_region_gff(
    gff_path: PathInput,
) -> tuple[
    dict[tuple[str, int], list[tuple[int, int]]],
    dict[tuple[str, int], list[tuple[int, int]]],
]:
    gene_ids: set[str] = set()
    rrna_ids: set[str] = set()
    parents_by_id: dict[str, list[str]] = {}
    exon_rows: list[tuple[str, int, int, int, list[str]]] = []
    with _open_text(gff_path) as handle:
        for line in handle:
            if line.startswith("#"):
                if line.rstrip("\r\n") == "##FASTA":
                    break
                continue
            t = line.rstrip("\r\n")
            if not t:
                continue
            cols = t.split("\t")
            if len(cols) != 9:
                continue
            ftype = cols[2]
            attrs = _parse_attrs(cols[8])
            parents = [p for p in attrs.get("Parent", "").split(",") if p]
            rrna = _is_rrna_attrs(ftype, attrs)
            ident = attrs.get("ID", "")
            if ident:
                parents_by_id[ident] = parents
                if ftype == "gene":
                    gene_ids.add(ident)
                if rrna:
                    rrna_ids.add(ident)
            if not rrna and ftype == "exon" and cols[6] in ("+", "-"):
                s, e = int(cols[3]), int(cols[4])
                if s >= 1 and e >= s:
                    exon_rows.append(
                        (cols[0], s, e, 0 if cols[6] == "+" else 1, parents)
                    )

    anc_cache: dict[str, tuple[bool, bool]] = {}

    def resolve(parent: str) -> tuple[bool, bool]:
        if parent in anc_cache:
            return anc_cache[parent]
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
        res = (has_gene, rrna)
        anc_cache[parent] = res
        return res

    exons_by_cs: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    tx_exons: dict[str, tuple[str, int, list[tuple[int, int]]]] = {}
    for seqid, start, end, strand, parents in exon_rows:
        resolved = [resolve(p) for p in parents]
        if any(r for _, r in resolved):
            continue
        iv = (start - 1, end)
        exons_by_cs[(seqid, strand)].append(iv)
        for parent, (has_gene, _) in zip(parents, resolved, strict=True):
            if has_gene:
                entry = tx_exons.get(parent)
                if entry is None:
                    tx_exons[parent] = (seqid, strand, [iv])
                else:
                    entry[2].append(iv)

    introns_by_cs: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    for seqid, strand, spans in tx_exons.values():
        spans = sorted(set(spans))
        for a, b in pairwise(spans):
            if b[0] > a[1]:
                introns_by_cs[(seqid, strand)].append((a[1], b[0]))
    return exons_by_cs, introns_by_cs


def _build_region_mask(
    tx_codes: NDArray[np.uint8],
    strand: int,
    exons: Sequence[tuple[int, int]],
    introns: Sequence[tuple[int, int]],
) -> NDArray[np.uint8]:
    n = len(tx_codes)
    region = np.zeros(n, dtype=np.uint8)

    def orient(lo: int, hi: int) -> tuple[int, int]:
        if strand == 0:
            return min(lo, n), min(hi, n)
        return max(0, n - hi), max(0, n - lo)

    o_introns = [
        (a, b)
        for lo, hi in introns
        if (a := orient(lo, hi)[0]) < (b := orient(lo, hi)[1])
    ]
    for a, b in o_introns:
        region[a:b] = 2
    for lo, hi in exons:
        a, b = orient(lo, hi)
        if b > a:
            region[a:b] = 1
    for a, b in o_introns:
        if b - a >= 2:
            region[a : a + 2] = 3
            region[b - 2 : b] = 4
        else:
            region[a] = 3
    region[tx_codes >= 4] = 0
    return region


def region_energy(
    fasta: PathInput,
    specs: Sequence[tuple[Component, float]],
    gff: PathInput | None = None,
) -> list[RegionEnergy]:
    genome = _read_fasta(fasta)
    parsed = [(_is_approx(c), max(round(p * 0.5), 1)) for c, p in specs]
    exons_by_cs, introns_by_cs = _parse_region_gff(gff) if gff is not None else ({}, {})
    has_gff = gff is not None
    table = _map_table(0)
    sums = np.zeros((len(specs), 4), dtype=np.float64)
    counts = np.zeros(4, dtype=np.int64)
    g_sums = np.zeros(len(specs), dtype=np.float64)
    g_bp = 0
    chunk = 1 << 20

    for name, codes in genome.items():
        if len(codes) == 0:
            continue
        strands = (0, 1) if has_gff else (0,)
        for strand in strands:
            exons = exons_by_cs.get((name, strand), [])
            introns = introns_by_cs.get((name, strand), [])
            count_g = strand == 0
            if not count_g and not exons and not introns:
                continue
            tx = codes if strand == 0 else _revcomp(codes)
            region = (
                _build_region_mask(tx, strand, exons, introns)
                if has_gff and (exons or introns)
                else None
            )
            if count_g:
                g_bp += int(np.count_nonzero(tx < 4))
            if region is not None:
                for k in range(4):
                    counts[k] += int(np.count_nonzero(region == k + 1))
            prefix = _complex_prefix(tx, table)
            n = len(tx)
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                idx = np.arange(start, end, dtype=np.int64)
                valid_g = (tx[start:end] < 4) if count_g else None
                reg = region[start:end] if region is not None else None
                active = (
                    (reg > 0) | valid_g
                    if reg is not None and valid_g is not None
                    else (reg > 0 if reg is not None else valid_g)
                )
                if active is None or not np.any(active):
                    continue
                pos = idx[active]
                reg_a = reg[active] if reg is not None else None
                vg_a = valid_g[active] if valid_g is not None else None
                for si, (approx, hw) in enumerate(parsed):
                    z = _eval_dwt_at(prefix, pos, hw, approx)
                    e = z.real * z.real + z.imag * z.imag
                    if vg_a is not None:
                        g_sums[si] += float(np.sum(e[vg_a]))
                    if reg_a is not None:
                        for k in range(4):
                            m = reg_a == k + 1
                            if np.any(m):
                                sums[si, k] += float(np.sum(e[m]))

    return [
        RegionEnergy(
            component=comp,
            period=period,
            genome_mean_energy=float(g_sums[si] / g_bp) if g_bp else 0.0,
            exon_mean_energy=float(sums[si, 0] / counts[0]) if counts[0] else 0.0,
            intron_mean_energy=float(sums[si, 1] / counts[1]) if counts[1] else 0.0,
            ss5_mean_energy=float(sums[si, 2] / counts[2]) if counts[2] else 0.0,
            ss3_mean_energy=float(sums[si, 3] / counts[3]) if counts[3] else 0.0,
            genome_bp=g_bp,
            exon_bp=int(counts[0]),
            intron_bp=int(counts[1]),
            ss5_bp=int(counts[2]),
            ss3_bp=int(counts[3]),
        )
        for si, (comp, period) in enumerate(specs)
    ]


def _parse_cds_transcripts(
    gff: PathInput,
) -> dict[str, list[tuple[int, list[tuple[int, int]]]]]:
    txs: dict[str, tuple[str, int, list[tuple[int, int]]]] = {}
    with _open_text(gff) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            t = line.rstrip("\r\n")
            if not t or t.startswith("#"):
                continue
            cols = t.split("\t")
            if len(cols) != 9 or cols[2] != "CDS" or cols[6] not in ("+", "-"):
                continue
            a, b = int(cols[3]), int(cols[4])
            if a < 1 or a > b:
                continue
            strand = 0 if cols[6] == "+" else 1
            for p in _parse_attrs(cols[8]).get("Parent", "").split(","):
                if not p:
                    continue
                entry = txs.get(p)
                if entry is None:
                    txs[p] = (cols[0], strand, [(a - 1, b)])
                else:
                    entry[2].append((a - 1, b))
    by_contig: dict[str, list[tuple[int, list[tuple[int, int]]]]] = defaultdict(list)
    for seqid, strand, cds in txs.values():
        if cds:
            cds.sort()
            by_contig[seqid].append((strand, cds))
    return by_contig


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    spans.sort()
    out = [spans[0]]
    for s, e in spans[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _shuffle_spans(
    seq: NDArray[np.uint8], spans: list[tuple[int, int]], rng: np.random.Generator
) -> None:
    for s, e in _merge_spans(spans):
        sub = seq[s:e]
        valid = np.flatnonzero(sub < 4)
        if len(valid) > 1:
            sub[valid] = rng.permutation(sub[valid])


def _collect_cds_sites(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    by_contig: dict[str, list[tuple[int, list[tuple[int, int]]]]],
) -> tuple[
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
]:
    donor_pos: list[tuple[int, int, int]] = []
    donor_neg: list[tuple[int, int, int]] = []
    acc_pos: list[tuple[int, int, int]] = []
    acc_neg: list[tuple[int, int, int]] = []
    for cid, contig in enumerate(names):
        txs = by_contig.get(contig)
        if not txs:
            continue
        fwd = genome[contig]
        n = len(fwd)
        if n < 2:
            continue
        pd = [np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)]
        pa = [np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)]
        gm = [np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)]
        for strand, cds in txs:
            lo, hi = cds[0][0], min(cds[-1][1], n)
            if strand == 0:
                gm[0][lo:hi] = True
            else:
                gm[1][max(0, n - hi) : max(0, n - lo)] = True
            for a, b in pairwise(cds):
                e0, s1 = a[1], b[0]
                if e0 < s1 <= n:
                    if strand == 0:
                        if e0 < n:
                            pd[0][e0] = True
                        pa[0][s1 - 1] = True
                    else:
                        pd[1][n - s1] = True
                        if e0 < n:
                            pa[1][n - 1 - e0] = True
        for s_idx, seq in ((0, fwd), (1, _revcomp(fwd))):
            gt = np.flatnonzero((seq[:-1] == 2) & (seq[1:] == 3))
            ag = np.flatnonzero((seq[:-1] == 0) & (seq[1:] == 2)) + 1
            for c in gt[pd[s_idx][gt]]:
                donor_pos.append((cid, s_idx, int(c)))
            for c in gt[(~pd[s_idx][gt]) & gm[s_idx][gt]]:
                donor_neg.append((cid, s_idx, int(c)))
            for c in ag[pa[s_idx][ag]]:
                acc_pos.append((cid, s_idx, int(c)))
            for c in ag[(~pa[s_idx][ag]) & gm[s_idx][ag]]:
                acc_neg.append((cid, s_idx, int(c)))
    return donor_pos, donor_neg, acc_pos, acc_neg


def _split_idx(
    total: int, fit_n: int, eval_n: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    perm = rng.permutation(total)
    nf = min(total, fit_n)
    ne = min(total - nf, eval_n) if eval_n > 0 else 0
    return perm[:nf], perm[nf : nf + ne]


def load_ss_4class(
    fasta: PathInput,
    gff: PathInput,
    fit_samples: int = 2000,
    eval_samples: int = 0,
    seed: int = 0,
    extra_half_width: int = 0,
    shuffle_introns: bool = False,
) -> SplitData:
    genome = _read_fasta(fasta)
    by_contig = _parse_cds_transcripts(gff)
    rng = np.random.default_rng(seed)
    if shuffle_introns:
        for contig in sorted(genome):
            txs = by_contig.get(contig)
            if not txs:
                continue
            seq = genome[contig]
            spans = [
                (a[1] + 2, b[0] - 2)
                for _, cds in txs
                for a, b in pairwise(cds)
                if a[1] + 4 < b[0] <= len(seq)
            ]
            _shuffle_spans(seq, spans, rng)
    names = sorted(genome)
    dp, dn, ap, an = _collect_cds_sites(names, genome, by_contig)
    rng_s = np.random.default_rng(seed)
    fit_reqs: list[tuple[int, int, int, int]] = []
    eval_reqs: list[tuple[int, int, int, int]] = []
    for items, cls_id, shift in ((dp, 0, 0), (dn, 2, 0), (ap, 1, 1), (an, 3, 1)):
        fi, ei = _split_idx(len(items), fit_samples, eval_samples, rng_s)
        fit_reqs.extend(
            (items[int(i)][0], items[int(i)][1], items[int(i)][2] - shift, cls_id)
            for i in fi
        )
        eval_reqs.extend(
            (items[int(i)][0], items[int(i)][1], items[int(i)][2] - shift, cls_id)
            for i in ei
        )
    dim = 3 * len(ORTHO_HAAR_OPS) + (6 if extra_half_width > 0 else 0)

    def extract(
        reqs: list[tuple[int, int, int, int]],
    ) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
        if not reqs:
            return np.empty((0, dim), dtype=np.float32), np.empty(0, dtype=np.int8)
        grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        for cid, s, pos, cls_id in reqs:
            grouped[(cid, s)].append((pos, cls_id))
        xs: list[NDArray[np.float32]] = []
        ys: list[NDArray[np.int8]] = []
        for (cid, s), pts in sorted(grouped.items()):
            fwd = genome[names[cid]]
            tx = fwd if s == 0 else _revcomp(fwd)
            arr = np.asarray([p for p, _ in pts], dtype=np.int64)
            xs.append(_eval_site_features_batch(tx, arr, extra_half_width))
            ys.append(np.asarray([c for _, c in pts], dtype=np.int8))
        return np.vstack(xs), np.concatenate(ys)

    xf, yf = extract(fit_reqs)
    xe, ye = extract(eval_reqs)
    return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)


def load_ss_binary_dwt(
    fasta: PathInput,
    gff: PathInput,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
    paired_offsets: Sequence[int] = (0,),
) -> BinarySiteData:
    genome = _read_fasta(fasta)
    by_contig = _parse_cds_transcripts(gff)
    names = sorted(genome)
    dp, dn, ap, an = _collect_cds_sites(names, genome, by_contig)
    offsets = list(paired_offsets) if paired_offsets else [0]
    dim = len(HAAR_HALF_WIDTHS) * 2 * len(INDEP_MAPS) * 2 * len(offsets)
    rng = np.random.default_rng(seed)

    def build_split(
        pos: list[tuple[int, int, int]], neg: list[tuple[int, int, int]]
    ) -> SplitData:
        pf, pe = _split_idx(len(pos), fit_samples, eval_samples, rng)
        nf, ne = _split_idx(len(neg), fit_samples, eval_samples, rng)

        def run(
            pi: NDArray[np.int64], ni: NDArray[np.int64]
        ) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
            reqs = [(pos[int(i)][0], pos[int(i)][1], pos[int(i)][2], 1) for i in pi] + [
                (neg[int(i)][0], neg[int(i)][1], neg[int(i)][2], 0) for i in ni
            ]
            if not reqs:
                return np.empty((0, dim), dtype=np.float32), np.empty(0, dtype=np.int8)
            grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
            for cid, s, c, lbl in reqs:
                grouped[(cid, s)].append((c, lbl))
            xs: list[NDArray[np.float32]] = []
            ys: list[NDArray[np.int8]] = []
            for (cid, s), pts in sorted(grouped.items()):
                fwd = genome[names[cid]]
                tx = fwd if s == 0 else _revcomp(fwd)
                prefs = [_complex_prefix(tx, MAPPINGS[:, col]) for col in INDEP_MAPS]
                centers = np.asarray([c for c, _ in pts], dtype=np.int64)
                x = np.empty((len(pts), dim), dtype=np.float32)
                ci = 0
                for off in offsets:
                    positions = centers + off
                    for hw in HAAR_HALF_WIDTHS:
                        for approx in (False, True):
                            for pref in prefs:
                                z = _eval_dwt_at(pref, positions, hw, approx)
                                x[:, ci] = z.real.astype(np.float32)
                                x[:, ci + 1] = z.imag.astype(np.float32)
                                ci += 2
                xs.append(x)
                ys.append(np.asarray([lbl for _, lbl in pts], dtype=np.int8))
            return np.vstack(xs), np.concatenate(ys)

        xf, yf = run(pf, nf)
        xe, ye = run(pe, ne)
        return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)

    return BinarySiteData(donor=build_split(dp, dn), acceptor=build_split(ap, an))


def _sort_intervals(intervals: list[Interval]) -> list[Interval]:
    return sorted(intervals, key=lambda x: (x[2] - x[1], x))


def _merge_intervals_closed(
    spans: list[tuple[int, int]],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if not spans:
        e = np.empty(0, dtype=np.int64)
        return e, e
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    arr = np.asarray(merged, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def _parse_stacked_gff(
    gff_path: PathInput,
    name_to_id: dict[str, int],
    lens: list[int],
    offs: list[int],
    rep_models: set[str] | None,
) -> tuple[
    dict[str, list[Interval]],
    bool,
    dict[tuple[bool, bool], tuple[NDArray[np.int64], NDArray[np.int64]]],
    dict[int, list[int]],
    list[list[Interval]],
]:
    gene_ids: set[str] = set()
    rrna_ids: set[str] = set()
    parents_by_id: dict[str, list[str]] = {}
    tx_rep_flag: dict[str, bool] = {}
    exon_rows: list[tuple[int, int, int, int, list[str]]] = []
    rep_spans: list[tuple[int, int]] = []
    with _open_text(gff_path) as handle:
        for line in handle:
            if line.startswith("#"):
                if line.rstrip("\r\n") == "##FASTA":
                    break
                continue
            t = line.rstrip("\r\n")
            if not t:
                continue
            cols = t.split("\t")
            if len(cols) != 9:
                continue
            ftype = cols[2]
            cid = name_to_id.get(cols[0])
            if ftype in ("repeat_region", "mobile_element") and cid is not None:
                s, e = int(cols[3]), int(cols[4])
                if 1 <= s <= e <= lens[cid]:
                    rep_spans.append((offs[cid] + s, offs[cid] + e))
            attrs = _parse_attrs(cols[8])
            parents = [p for p in attrs.get("Parent", "").split(",") if p]
            rrna = _is_rrna_attrs(ftype, attrs)
            ident = attrs.get("ID", "")
            if ident:
                parents_by_id[ident] = parents
                if ftype == "gene":
                    gene_ids.add(ident)
                if rrna:
                    rrna_ids.add(ident)
                if rep_models is not None:
                    orig_tid = attrs.get("orig_transcript_id", "")
                    tokens = "".join(
                        ch if ch.isalnum() or ch == "." else " " for ch in orig_tid
                    ).split()
                    if (
                        ident in rep_models
                        or attrs.get("Name", "") in rep_models
                        or attrs.get("transcript_id", "") in rep_models
                        or orig_tid in rep_models
                        or any(tok in rep_models for tok in tokens)
                    ):
                        tx_rep_flag[ident] = True
                elif any(
                    tag.strip() in ("MANE Select", "RefSeq Select")
                    for tag in attrs.get("tag", "").split(",")
                ):
                    tx_rep_flag[ident] = True
            if (
                not rrna
                and ftype == "exon"
                and cid is not None
                and cols[6] in ("+", "-")
            ):
                s, e = int(cols[3]), int(cols[4])
                if 1 <= s <= e <= lens[cid]:
                    exon_rows.append((cid, s, e, 0 if cols[6] == "+" else 1, parents))

    anc_cache: dict[str, tuple[list[str], bool]] = {}

    def resolve(parent: str) -> tuple[list[str], bool]:
        if parent in anc_cache:
            return anc_cache[parent]
        seen: set[str] = set()
        pending = [parent]
        genes: list[str] = []
        rrna = False
        while pending:
            cur = pending.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if cur in rrna_ids:
                rrna = True
            if cur in gene_ids:
                genes.append(cur)
            else:
                pending.extend(parents_by_id.get(cur, ()))
        res = (genes, rrna)
        anc_cache[parent] = res
        return res

    all_exons: set[Interval] = set()
    tx_exons: dict[str, list[Interval]] = defaultdict(list)
    for cid, s, e, st, parents in exon_rows:
        resolved = [resolve(p) for p in parents]
        if any(r for _, r in resolved):
            continue
        iv = (cid, s, e, st)
        all_exons.add(iv)
        for parent, (genes, _) in zip(parents, resolved, strict=True):
            if genes:
                tx_exons[parent].append(iv)
    if not all_exons:
        raise ValueError("No exon features found in GFF3")

    sites: dict[int, set[int]] = defaultdict(set)
    single_exons: set[Interval] = set()
    first_exons: set[Interval] = set()
    last_exons: set[Interval] = set()
    fl_start: set[Interval] = set()
    fl_end: set[Interval] = set()
    introns: set[Interval] = set()
    tx_introns: dict[str, set[Interval]] = {}
    gene_txs: dict[str, list[str]] = defaultdict(list)
    transcript_exons: list[list[Interval]] = []

    for parent, raw in tx_exons.items():
        raw = sorted(set(raw), key=lambda x: (x[1], x[2]))
        cid, _, _, strand = raw[0]
        plus = strand == 0
        clen = lens[cid]
        for site in (raw[0][1], raw[0][1] + 1, max(0, raw[-1][2] - 1), raw[-1][2]):
            if 1 <= site <= clen:
                sites[cid].add(site - 1)
        cur_in: set[Interval] = set()
        for a, b in pairwise(raw):
            lo, hi = a[2] + 1, b[1] - 1
            if hi >= lo:
                iv = (cid, lo, hi, strand)
                introns.add(iv)
                cur_in.add(iv)
                for site in (lo, lo + 1, max(0, hi - 1), hi):
                    if lo <= site <= hi and 1 <= site <= clen:
                        sites[cid].add(site - 1)
        tx_introns[parent] = cur_in
        genes, _ = resolve(parent)
        for g in genes:
            gene_txs[g].append(parent)
        f_pos = raw[0][1] if plus else raw[-1][2]
        l_pos = raw[-1][2] if plus else raw[0][1]
        fm = [x for x in raw if (x[1] if plus else x[2]) == f_pos]
        lm = [x for x in raw if (x[2] if plus else x[1]) == l_pos]
        first_exons.update(fm)
        last_exons.update(lm)
        if len(raw) < 2:
            single_exons.update(raw)
        else:
            fl_start.update(fm)
            fl_end.update(lm)
        transcript_exons.append(_sort_intervals(raw))

    ex_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in all_exons]
    in_spans = [(offs[c] + s, offs[c] + e) for c, s, e, _ in introns]
    excl: dict[tuple[bool, bool], tuple[NDArray[np.int64], NDArray[np.int64]]] = {
        (False, False): _merge_intervals_closed(list(ex_spans)),
        (False, True): _merge_intervals_closed(ex_spans + in_spans),
    }
    has_repeats = bool(rep_spans)
    if has_repeats:
        excl[(True, False)] = _merge_intervals_closed(ex_spans + rep_spans)
        excl[(True, True)] = _merge_intervals_closed(ex_spans + in_spans + rep_spans)

    rep_introns: set[Interval] = set()
    non_rep_cand: set[Interval] = set()
    for tids in gene_txs.values():
        rep_tids = [t for t in tids if tx_rep_flag.get(t, False)]
        if not rep_tids:
            continue
        g_rep: set[Interval] = set()
        for t in rep_tids:
            g_rep.update(tx_introns.get(t, ()))
        rep_introns.update(g_rep)
        for t in tids:
            non_rep_cand.update(iv for iv in tx_introns.get(t, ()) if iv not in g_rep)
    introns_non_rep = {iv for iv in non_rep_cand if iv not in rep_introns}

    exon_sets = {
        "exons": _sort_intervals(list(all_exons)),
        "introns": _sort_intervals(list(introns)),
        "introns-non-rep": _sort_intervals(list(introns_non_rep)),
        "single-exons": _sort_intervals(list(single_exons)),
        "first-exons": _sort_intervals(list(first_exons)),
        "last-exons": _sort_intervals(list(last_exons)),
        "first-last-start": _sort_intervals(list(fl_start)),
        "first-last-end": _sort_intervals(list(fl_end)),
    }
    splice_sites = {cid: sorted(ss) for cid, ss in sites.items()}
    return exon_sets, has_repeats, excl, splice_sites, transcript_exons


def _parse_region_specs(
    specs: Sequence[str], name_to_id: dict[str, int], lens: list[int]
) -> list[Interval]:
    intervals: list[Interval] = []
    for spec in specs:
        p = Path(spec)
        if p.is_file():
            with _open_text(p) as handle:
                for line in handle:
                    t = line.rstrip("\r\n")
                    if not t or t.startswith(("#", "track", "browser")):
                        continue
                    fields = t.split("\t")
                    if len(fields) < 3:
                        raise ValueError(f"Expected >=3 BED columns in {spec}")
                    cid = name_to_id.get(fields[0])
                    if cid is None:
                        raise ValueError(f"Unknown contig: {fields[0]}")
                    s, e = int(fields[1]) + 1, int(fields[2])
                    st = 1 if len(fields) > 5 and fields[5] == "-" else 0
                    if not (1 <= s <= e <= lens[cid]):
                        raise ValueError(f"Invalid interval {s}-{e}")
                    intervals.append((cid, s, e, st))
        else:
            parts = spec.split(":")
            if len(parts) not in (2, 3) or "-" not in parts[1]:
                raise ValueError(f"Invalid region spec: {spec}")
            cid = name_to_id.get(parts[0])
            if cid is None:
                raise ValueError(f"Unknown contig: {parts[0]}")
            a, b = parts[1].split("-", 1)
            s, e = int(a.replace(",", "")), int(b.replace(",", ""))
            if len(parts) == 3:
                if parts[2] not in ("+", "-"):
                    raise ValueError(f"Invalid strand: {parts[2]}")
                st = 0 if parts[2] == "+" else 1
            else:
                st = 0
            if not (1 <= s <= e <= lens[cid]):
                raise ValueError(f"Invalid interval {s}-{e}")
            intervals.append((cid, s, e, st))
    if not intervals:
        raise ValueError("No regions found")
    return intervals


def _sample_controls(
    exon_sets: dict[str, list[Interval]],
    has_repeats: bool,
    excl_map: dict[tuple[bool, bool], tuple[NDArray[np.int64], NDArray[np.int64]]],
    lens: list[int],
    offs: list[int],
    seqs: list[NDArray[np.uint8]],
    seed: int,
    aggt: bool,
    length_offset: int,
    repeat_free: bool,
    gtag: bool,
) -> list[Interval]:
    use_motifs = aggt or gtag
    end_margin = 0 if gtag else 2
    excl_s, excl_e = excl_map[(repeat_free and has_repeats, gtag)]
    req = [
        e - s + 1 + length_offset
        for _, s, e, _ in exon_sets["introns" if gtag else "exons"]
    ]
    rng = np.random.default_rng(seed)
    cand_cid: list[NDArray[np.int64]] = []
    cand_pos: list[NDArray[np.int64]] = []
    end_sites: list[NDArray[np.int64]] = []
    if use_motifs:
        motifs = ((2, 3, 0, 2), (1, 3, 0, 1)) if gtag else ((0, 2, 2, 3), (0, 1, 1, 3))
        start_shift = 1 if gtag else 3
        end_shift = 2 if gtag else 0
        for s0, s1, e0, e1 in motifs:
            cc: list[NDArray[np.int64]] = []
            cp: list[NDArray[np.int64]] = []
            es: list[NDArray[np.int64]] = []
            for cid, seq in enumerate(seqs):
                if len(seq) < 3:
                    continue
                starts = (
                    np.flatnonzero((seq[:-1] == s0) & (seq[1:] == s1)) + start_shift
                )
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

    cum_w = np.cumsum(np.asarray(lens, dtype=np.float64))
    total_w = float(cum_w[-1]) if len(cum_w) else 1.0
    result: list[Interval | None] = [None] * len(req)
    remaining = list(range(len(req)))

    def outside(gs: int, ge: int) -> bool:
        idx = int(np.searchsorted(excl_s, ge, side="right"))
        return idx == 0 or int(excl_e[idx - 1]) < gs

    for _ in range(200):
        if not remaining:
            break
        nxt: list[int] = []
        for ri in remaining:
            rlen = req[ri]
            si = int(rng.random() >= 0.5)
            placed: Interval | None = None
            if use_motifs:
                if len(cand_pos[si]) and len(end_sites[si]):
                    pick = int(rng.integers(0, len(cand_pos[si])))
                    cid = int(cand_cid[si][pick])
                    start = int(cand_pos[si][pick])
                    end = start + rlen - 1
                    ge = offs[cid] + end
                    if end + end_margin <= lens[cid]:
                        ei = int(np.searchsorted(end_sites[si], ge))
                        if (
                            ei < len(end_sites[si])
                            and int(end_sites[si][ei]) == ge
                            and outside(offs[cid] + start, ge)
                        ):
                            placed = (cid, start, end, si)
            else:
                cid = min(
                    int(np.searchsorted(cum_w, rng.random() * total_w, side="right")),
                    len(lens) - 1,
                )
                clen = lens[cid]
                if clen >= rlen:
                    start = int(rng.integers(0, clen - rlen + 1)) + 1
                    end = start + rlen - 1
                    if outside(offs[cid] + start, offs[cid] + end):
                        placed = (cid, start, end, si)
            if placed is not None:
                result[ri] = placed
            else:
                nxt.append(ri)
        remaining = nxt

    out = [iv for iv in result if iv is not None]
    if not out:
        raise ValueError("Could not place any control intervals")
    return out


def _aggregate_boundaries(
    intervals: list[Interval],
    lens: list[int],
    plus_mats: list[NDArray[np.float32]],
    minus_mats: list[NDArray[np.float32]] | None,
    n_w: int,
    rows: int,
    radius: int,
    is_phase: bool,
) -> tuple[NDArray[np.float32], int]:
    ordered = _sort_intervals(intervals)
    n_iv = len(ordered)
    rc = min(rows, n_iv)
    win = 2 * radius + 1
    out = np.full((rc, 2, n_w, win), np.nan, dtype=np.float32)

    for ri in range(rc):
        batch = ordered[(ri * n_iv) // rc : ((ri + 1) * n_iv) // rc]
        cnt = np.zeros((2, n_w, win), dtype=np.int64)
        if is_phase:
            cos_t = np.zeros((2, n_w, win), dtype=np.float64)
            sin_t = np.zeros((2, n_w, win), dtype=np.float64)
        else:
            tot = np.zeros((2, n_w, win), dtype=np.float64)
        for cid, start, end, strand in batch:
            clen = lens[cid]
            first = start - 1 if strand == 0 else clen - end
            last = first + end - start + 1
            for bi, center in ((0, first), (1, last - 1)):
                left = center - radius
                cl = max(0, left)
                cr = min(clen, center + radius + 1)
                if cr <= cl:
                    continue
                if strand == 0:
                    vals = plus_mats[cid][cl:cr].astype(np.float64)
                elif minus_mats is not None:
                    vals = minus_mats[cid][cl:cr].astype(np.float64)
                else:
                    vals = plus_mats[cid][clen - cr : clen - cl][::-1].astype(
                        np.float64
                    )
                dx0 = cl - left
                dx1 = dx0 + (cr - cl)
                finite = np.isfinite(vals).T
                cnt[bi, :, dx0:dx1] += finite
                if is_phase:
                    cos_t[bi, :, dx0:dx1] += np.where(finite, np.cos(vals.T), 0.0)
                    sin_t[bi, :, dx0:dx1] += np.where(finite, np.sin(vals.T), 0.0)
                else:
                    tot[bi, :, dx0:dx1] += np.where(finite, vals.T, 0.0)
        nz = cnt > 0
        if is_phase:
            out[ri, nz] = np.arctan2(sin_t[nz], cos_t[nz]).astype(np.float32)
        else:
            out[ri, nz] = np.log1p(tot[nz] / cnt[nz]).astype(np.float32)
    return out, rc


def _resample_mean_log1p(values: NDArray[np.float32], bins: int) -> NDArray[np.float64]:
    n_pos, n_w = values.shape
    v = values.astype(np.float64)
    cum = np.zeros((n_pos + 1, n_w), dtype=np.float64)
    np.cumsum(v, axis=0, out=cum[1:])
    step = n_pos / bins
    edges = np.arange(bins + 1, dtype=np.float64) * step
    lo = np.minimum(np.floor(edges).astype(np.int64), n_pos)
    frac = (edges - lo)[:, None]
    v_lo = np.where((lo < n_pos)[:, None], v[np.minimum(lo, n_pos - 1)], 0.0)
    interp = cum[lo] + frac * v_lo
    return np.log1p((interp[1:] - interp[:-1]) / step).T


def stacked_plots(
    fasta: PathInput,
    plots: Sequence[str],
    components: Sequence[str],
    periods: Sequence[float],
    gff: PathInput | None = None,
    representative_models: PathInput | None = None,
    regions: Sequence[str] = (),
    mapping: int = 0,
    rows: int = 1500,
    radius: int = 300,
    seed: int = 42,
    flank: int = 10,
    pixels: int = 1600,
) -> tuple[list[AbsPlot], list[RoiPlot]]:
    genome = _read_fasta(fasta)
    names = sorted(genome)
    name_to_id = {n: i for i, n in enumerate(names)}
    codes_orig = [genome[n] for n in names]
    lens = [len(c) for c in codes_orig]
    offs: list[int] = []
    off = 0
    for clen in lens:
        offs.append(off)
        off += clen

    rep_models: set[str] | None = None
    if representative_models is not None:
        rep_models = set()
        with _open_text(representative_models) as handle:
            for line in handle:
                t = line.strip()
                if t and not t.startswith("#"):
                    rep_models.add(t.split()[0])

    sg = (
        _parse_stacked_gff(gff, name_to_id, lens, offs, rep_models)
        if gff is not None
        else None
    )
    region_ivs = (
        _parse_region_specs(regions, name_to_id, lens) if "regions" in plots else None
    )
    hws = [max(round(p * 0.5), 1) for p in periods]
    n_w = len(hws)

    groups = (
        ("original", [p for p in plots if not p.endswith(("-mutated", "-shuffled"))]),
        ("mutated", [p for p in plots if p.endswith("-mutated")]),
        ("shuffled", [p for p in plots if p.endswith("-shuffled")]),
    )
    abs_out: list[AbsPlot] = []
    roi_out: list[RoiPlot] = []

    for mode, plot_group in groups:
        if not plot_group:
            continue
        if mode == "mutated":
            if sg is None:
                raise ValueError("Mutated plot requires GFF")
            rng = np.random.default_rng(seed)
            codes_cur = [c.copy() for c in codes_orig]
            for cid, site_list in sg[3].items():
                seq = codes_cur[cid]
                for idx in site_list:
                    cur = int(seq[idx])
                    if cur < 4:
                        pick = int(rng.integers(0, 3))
                        seq[idx] = pick + int(pick >= cur)
                    else:
                        seq[idx] = int(rng.integers(0, 4))
        elif mode == "shuffled":
            if sg is None:
                raise ValueError("Shuffled plot requires GFF")
            rng = np.random.default_rng(seed)
            codes_cur = [c.copy() for c in codes_orig]
            by_cid: dict[int, list[tuple[int, int]]] = defaultdict(list)
            for cid, lo, hi, _ in sg[0]["introns"]:
                s, e = max(0, lo - 1), min(lens[cid], hi)
                if e > s:
                    by_cid[cid].append((s, e))
            for cid, spans in by_cid.items():
                _shuffle_spans(codes_cur[cid], spans, rng)
        else:
            codes_cur = codes_orig

        for component in components:
            is_approx = component.startswith("approx")
            is_phase = component.endswith("phase")
            plus_mats = [
                _haar_dwt_scalogram(c, hws, is_approx, is_phase, mapping)
                for c in codes_cur
            ]
            minus_mats = (
                [
                    _haar_dwt_scalogram(_revcomp(c), hws, is_approx, True, mapping)
                    for c in codes_cur
                ]
                if is_phase
                else None
            )

            def push_abs(
                ivs: list[Interval],
                rel_dir: str,
                boundaries: tuple[int, ...],
                comp: str = component,
                pm: list[NDArray[np.float32]] = plus_mats,
                mm: list[NDArray[np.float32]] | None = minus_mats,
                ph: bool = is_phase,
            ) -> None:
                data, _ = _aggregate_boundaries(
                    ivs, lens, pm, mm, n_w, rows, radius, ph
                )
                for bi in boundaries:
                    abs_out.append(
                        AbsPlot(
                            rel_dir=rel_dir,
                            boundary="start" if bi == 0 else "end",
                            component=comp,
                            interval_count=len(ivs),
                            data=data[:, bi].copy(),
                        )
                    )

            for plot_name in plot_group:
                if "no-repeat" in plot_name and not (sg is not None and sg[1]):
                    continue
                rel_dir = f"{plot_name}/{component}"
                if plot_name == "regions":
                    assert region_ivs is not None
                    for cid, start, end, strand in region_ivs:
                        clen = lens[cid]
                        first = start - 1 if strand == 0 else clen - end
                        last = first + end - start + 1
                        up = min(flank, first)
                        down = min(flank, clen - last)
                        s_idx, e_idx = first - up, last + down
                        view_span = e_idx - s_idx
                        if view_span > 100_000:
                            raise ValueError(
                                "Region exceeds 100,000 bp (including flanks)"
                            )
                        if strand == 0:
                            vals = plus_mats[cid][s_idx:e_idx]
                        elif minus_mats is not None:
                            vals = minus_mats[cid][s_idx:e_idx]
                        else:
                            vals = plus_mats[cid][clen - e_idx : clen - s_idx][::-1]
                        panel = _resample_mean_log1p(vals, min(pixels, view_span))
                        matching_exons: list[list[tuple[int, int]]] = []
                        if sg is not None:
                            for tx in sg[4]:
                                proj = sorted(
                                    {
                                        (
                                            max(
                                                0,
                                                (es - 1 if strand == 0 else clen - ee)
                                                - s_idx,
                                            ),
                                            min(
                                                view_span,
                                                (ee if strand == 0 else clen - es + 1)
                                                - s_idx,
                                            ),
                                        )
                                        for ecid, es, ee, est in tx
                                        if ecid == cid and est == strand
                                    }
                                )
                                proj = [(x0, x1) for x0, x1 in proj if x1 > x0]
                                if proj:
                                    matching_exons.append(proj)
                        roi_out.append(
                            RoiPlot(
                                rel_dir=rel_dir,
                                component=component,
                                contig=names[cid],
                                start=start,
                                end=end,
                                strand="+" if strand == 0 else "-",
                                upstream_flank=up,
                                downstream_flank=down,
                                body_end=up + last - first,
                                view_span=view_span,
                                panel=panel,
                                matching_exons=matching_exons,
                            )
                        )
                    continue

                if sg is None:
                    raise ValueError("Plot requires GFF")
                exon_sets, has_rep, excl_map, _, _ = sg
                if plot_name == "first-last-exons":
                    fe, le = exon_sets["first-last-start"], exon_sets["first-last-end"]
                    if not fe or not le:
                        raise ValueError(
                            "No multi-exon features found for first-last-exons"
                        )
                    push_abs(fe, rel_dir, (0,))
                    push_abs(le, rel_dir, (1,))
                    continue

                group = plot_name.removesuffix("-mutated").removesuffix("-shuffled")
                repeat_free = group.endswith("-no-repeat")
                base_group = group.removesuffix("-no-repeat")
                is_aggt = plot_name.startswith("control-aggt")
                is_gtag = plot_name.startswith("control-gtag")
                reps = (1, 2) if (is_aggt or is_gtag) else (0,)
                length_offset = int(base_group.endswith("-p1"))
                for rep in reps:
                    rep_dir = (
                        f"{rel_dir}/replicate-{rep}"
                        if (is_aggt or is_gtag)
                        else rel_dir
                    )
                    if is_gtag:
                        sel = _sample_controls(
                            exon_sets,
                            has_rep,
                            excl_map,
                            lens,
                            offs,
                            codes_orig,
                            seed + rep - 1,
                            False,
                            0,
                            repeat_free,
                            True,
                        )
                    elif is_aggt:
                        sel = _sample_controls(
                            exon_sets,
                            has_rep,
                            excl_map,
                            lens,
                            offs,
                            codes_orig,
                            seed + length_offset * 2 + rep - 1,
                            True,
                            length_offset,
                            repeat_free,
                            False,
                        )
                    elif base_group == "control":
                        sel = _sample_controls(
                            exon_sets,
                            has_rep,
                            excl_map,
                            lens,
                            offs,
                            codes_orig,
                            seed,
                            False,
                            0,
                            repeat_free,
                            False,
                        )
                    else:
                        if group not in exon_sets:
                            raise ValueError(f"Unknown plot group: {group}")
                        sel = exon_sets[group]
                    if not sel:
                        raise ValueError(f"No {group} features found")
                    push_abs(sel, rep_dir, (0, 1))

    return abs_out, roi_out
