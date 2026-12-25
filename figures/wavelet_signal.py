from __future__ import annotations

import gzip
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from os import PathLike
from typing import IO, Literal, TypeAlias, cast
from urllib.parse import unquote

import numpy as np
from numpy.typing import NDArray

PathInput: TypeAlias = str | PathLike[str]
ComplexMapping: TypeAlias = Literal["MK", "WS", "RY"]

DEFAULT_SCALES: tuple[int, ...] = (3, 4, 5, 6, 16, 64)
DEFAULT_CYCLES: tuple[int, ...] = (0, 1, 2)

LUT = np.full(256, 4, np.uint8)
for _code, _val in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3), strict=True):
    LUT[_code] = _val
COMPLEMENT = np.array([3, 2, 1, 0, 4], np.uint8)

COMPLEX_TABLES: dict[ComplexMapping, NDArray[np.complex128]] = {
    "MK": np.array([1.0, -1.0, 1.0j, -1.0j, 0.0], dtype=np.complex128),
    "WS": np.array([1.0, -1.0j, 1.0j, -1.0, 0.0], dtype=np.complex128),
    "RY": np.array([1.0, 1.0j, -1.0, -1.0j, 0.0], dtype=np.complex128),
}
ORTHO_BASE = np.array(
    [
        [1.0 / math.sqrt(2.0), 0.0, 0.5],
        [0.0, 1.0 / math.sqrt(2.0), -0.5],
        [0.0, -1.0 / math.sqrt(2.0), -0.5],
        [-1.0 / math.sqrt(2.0), 0.0, 0.5],
        [0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def parse_scales(raw: str) -> tuple[int, ...]:
    parts = [item.strip() for item in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"Invalid scales: {raw}")
    return tuple(int(p) for p in parts)


def parse_cycles(raw: str) -> tuple[int, ...]:
    parts = [item.strip() for item in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"Invalid cycles: {raw}")
    return tuple(int(p) for p in parts)


def cycle_wavelet(w: int, cycles: int = 1) -> NDArray[np.complex128]:
    if w < 2:
        raise ValueError(f"scale must be >= 2: {w}")
    if cycles < 0 or cycles > w // 2:
        raise ValueError(f"cycle {cycles} out of range 0..{w // 2} for scale {w}")
    if cycles == 0:
        return np.full(w, 1.0 / math.sqrt(float(w)), dtype=np.complex128)
    n = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    carrier = np.exp(-1j * 2.0 * np.pi * float(cycles) * n / float(w))
    mean = complex(np.mean(carrier))
    psi = carrier - mean
    norm = float(np.linalg.norm(psi))
    if norm <= 0.0:
        raise ValueError(f"wavelet has zero norm at scale {w}, cycle {cycles}")
    return (psi / norm).astype(np.complex128)


@dataclass(frozen=True)
class WaveletSpec:
    scales: tuple[int, ...] = DEFAULT_SCALES
    cycles: tuple[int, ...] = DEFAULT_CYCLES
    mapping: ComplexMapping | None = None

    def max_window(self) -> int:
        if not self.scales:
            return 0
        return max(self.scales)

    def valid_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (w, m) for w in self.scales for m in self.cycles if 0 <= m <= w // 2
        )

    def validate(self) -> None:
        if not self.scales:
            raise ValueError("scales must be non-empty")
        for w in self.scales:
            if w < 3:
                raise ValueError(f"scale must be >= 3: {w}")
        if not self.cycles:
            raise ValueError("cycles must be non-empty")
        for m in self.cycles:
            if m < 0:
                raise ValueError(f"cycle must be >= 0: {m}")
        pairs = self.valid_pairs()
        if not pairs:
            raise ValueError(
                "no valid (scale, cycle) pair satisfies cycle <= scale // 2"
            )
        for w, m in pairs:
            cycle_wavelet(w, m)

    def n_channels(self) -> int:
        return 3 if self.mapping is None else 1

    def feature_dim(self) -> int:
        self.validate()
        return len(self.valid_pairs()) * self.n_channels() * 2

    def component_layout(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        self.validate()
        n_ch = self.n_channels()
        scale_pos = {w: idx for idx, w in enumerate(self.scales)}
        s_list: list[int] = []
        c_list: list[int] = []
        p_list: list[int] = []
        for w, _m in self.valid_pairs():
            si = scale_pos[w]
            for ch in range(n_ch):
                for part in (0, 1):
                    s_list.append(si)
                    c_list.append(ch)
                    p_list.append(part)
        return (
            np.asarray(s_list, dtype=np.int64),
            np.asarray(c_list, dtype=np.int64),
            np.asarray(p_list, dtype=np.int64),
        )


DEFAULT_WAVELET_SPEC = WaveletSpec()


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


def normalize_mapping(mapping: str | None) -> ComplexMapping | None:
    if mapping is None or mapping.lower() == "ortho":
        return None
    key = mapping.upper()
    if key == "MK":
        return "MK"
    if key == "WS":
        return "WS"
    if key == "RY":
        return "RY"
    raise ValueError(f"Unknown mapping: {mapping}")


def open_text(path: PathInput) -> IO[str]:
    p = str(path)
    return cast(
        IO[str],
        (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8"),
    )


def map_table(mapping: ComplexMapping) -> NDArray[np.complex128]:
    key = normalize_mapping(mapping)
    if key is None:
        raise ValueError(f"Unknown complex mapping: {mapping}")
    return COMPLEX_TABLES[key]


def encode_dna(seq: str) -> tuple[str, NDArray[np.uint8]]:
    clean = seq.strip().upper()
    if not clean:
        raise ValueError("Sequence must be non-empty")
    for ch in clean:
        if ch not in "ACGTN":
            raise ValueError(f"Unsupported nucleotide character: {ch}")
    return clean, LUT[np.frombuffer(clean.encode("ascii"), np.uint8)]


def map_signal(
    seq: str, mapping: ComplexMapping = "MK"
) -> tuple[str, NDArray[np.complex128]]:
    clean, codes = encode_dna(seq)
    return clean, map_table(mapping)[codes]


def revcomp(codes: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return COMPLEMENT[codes[::-1]]


def extract_centered_windows(
    codes: NDArray[np.uint8],
    targets: Sequence[int] | NDArray[np.int64],
    window_len: int,
) -> NDArray[np.uint8]:
    if window_len < 3:
        raise ValueError(f"window_len must be >= 3: {window_len}")
    t = np.atleast_1d(np.asarray(targets, dtype=np.int64))
    if len(t) == 0:
        return np.empty((0, window_len), dtype=np.uint8)
    center = window_len // 2 - 1
    offs = np.arange(window_len, dtype=np.int64) - center
    pos = t[:, None] + offs[None, :]
    valid = (pos >= 0) & (pos < len(codes))
    if len(codes) == 0:
        return np.full((len(t), window_len), 4, dtype=np.uint8)
    clipped = np.clip(pos, 0, len(codes) - 1)
    return np.where(valid, codes[clipped], np.uint8(4)).astype(np.uint8)


def wavelet_features(
    codes: NDArray[np.uint8],
    targets: Sequence[int] | NDArray[np.int64],
    spec: WaveletSpec = DEFAULT_WAVELET_SPEC,
) -> NDArray[np.float32]:
    spec.validate()
    t = np.asarray(targets, dtype=np.int64)
    dim = spec.feature_dim()
    if len(t) == 0:
        return np.empty((0, dim), dtype=np.float32)
    max_w = spec.max_window()
    win = extract_centered_windows(codes, t, max_w)
    if spec.mapping is not None:
        sig = map_table(spec.mapping)[win][:, :, None]
    else:
        sig = ORTHO_BASE[win]
    blocks: list[NDArray[np.float64]] = []
    n_samples = len(t)
    n_ch = spec.n_channels()
    for w, m in spec.valid_pairs():
        off = (max_w - w) // 2
        sub = sig[:, off : off + w, :]
        psi = cycle_wavelet(w, m)
        coeff = np.tensordot(sub, psi.conj(), axes=([1], [0]))
        ri = np.stack((coeff.real, coeff.imag), axis=-1).reshape(n_samples, n_ch * 2)
        blocks.append(ri)
    return np.hstack(blocks).astype(np.float32)


def read_fasta(path: PathInput) -> dict[str, NDArray[np.uint8]]:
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

    with open_text(path) as handle:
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


def parse_attrs(text: str) -> dict[str, str]:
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


def parse_cds_transcripts(
    gff: PathInput,
) -> dict[str, list[tuple[int, list[tuple[int, int]]]]]:
    txs: dict[str, tuple[str, int, list[tuple[int, int]]]] = {}
    with open_text(gff) as handle:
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
            for p in parse_attrs(cols[8]).get("Parent", "").split(","):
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


def merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted(spans)
    out = [ordered[0]]
    for s, e in ordered[1:]:
        if s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def shuffle_spans(
    seq: NDArray[np.uint8], spans: list[tuple[int, int]], rng: np.random.Generator
) -> None:
    for s, e in merge_spans(spans):
        sub = seq[s:e]
        valid = np.flatnonzero(sub < 4)
        if len(valid) > 1:
            sub[valid] = rng.permutation(sub[valid])


def collect_cds_sites(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    by_contig: dict[str, list[tuple[int, list[tuple[int, int]]]]],
) -> tuple[
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
]:
    plus_donors: list[tuple[int, int, int]] = []
    plus_acceptors: list[tuple[int, int, int]] = []
    minus_donors: list[tuple[int, int, int]] = []
    minus_acceptors: list[tuple[int, int, int]] = []
    for cid, contig in enumerate(names):
        txs = by_contig.get(contig)
        if not txs:
            continue
        n = len(genome[contig])
        if n < 2:
            continue
        pd_sets: tuple[set[int], set[int]] = (set(), set())
        pa_sets: tuple[set[int], set[int]] = (set(), set())
        for strand, cds in txs:
            for a, b in pairwise(cds):
                e0, s1 = a[1], b[0]
                if s1 - e0 < 2 or s1 > n:
                    continue
                if strand == 0:
                    pd_sets[0].add(e0)
                    pa_sets[0].add(s1 - 2)
                else:
                    pd_sets[1].add(n - s1)
                    pa_sets[1].add(n - e0 - 2)
        for pos in sorted(pd_sets[0]):
            plus_donors.append((cid, 0, pos))
        for pos in sorted(pa_sets[0]):
            plus_acceptors.append((cid, 0, pos))
        for pos in sorted(pd_sets[1]):
            minus_donors.append((cid, 1, pos))
        for pos in sorted(pa_sets[1]):
            minus_acceptors.append((cid, 1, pos))
    return plus_donors, plus_acceptors, minus_donors, minus_acceptors


def sample_background_sites(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    excluded: set[tuple[int, int, int]],
    strand: int,
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int]]:
    if count <= 0:
        return []
    lengths = np.array(
        [max(0, len(genome[name]) - 1) for name in names], dtype=np.int64
    )
    total_avail = int(np.sum(lengths))
    if total_avail == 0:
        return []
    if total_avail <= max(count * 8, 4096):
        pool: list[tuple[int, int, int]] = []
        for cid, span in enumerate(lengths):
            for pos in range(int(span)):
                item = (cid, strand, pos)
                if item not in excluded:
                    pool.append(item)
        if not pool:
            return []
        take = min(count, len(pool))
        idxs = rng.choice(len(pool), size=take, replace=False)
        return [pool[int(i)] for i in idxs]
    cum = np.cumsum(lengths)
    chosen: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set(excluded)
    max_draws = max(count * 16, 1024)
    draws = 0
    while len(chosen) < count and draws < max_draws:
        need = count - len(chosen)
        batch = rng.integers(0, total_avail, size=max(need * 2, 64))
        draws += len(batch)
        cids = np.searchsorted(cum, batch, side="right")
        starts = np.where(cids > 0, cum[cids - 1], 0)
        positions = batch - starts
        for cid_v, pos_v in zip(cids, positions, strict=True):
            item = (int(cid_v), strand, int(pos_v))
            if item not in seen:
                seen.add(item)
                chosen.append(item)
                if len(chosen) == count:
                    break
    return chosen


def split_indices(
    total: int, fit_n: int, eval_n: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    if total == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    perm = rng.permutation(total)
    nf = min(total, fit_n)
    ne = min(total - nf, eval_n) if eval_n > 0 else 0
    return perm[:nf], perm[nf : nf + ne]


def extract_site_requests(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    reqs: Sequence[tuple[int, int, int, int]],
    spec: WaveletSpec,
) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
    dim = spec.feature_dim()
    if not reqs:
        return np.empty((0, dim), dtype=np.float32), np.empty(0, dtype=np.int8)
    grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for cid, s, pos, lbl in reqs:
        grouped[(cid, s)].append((pos, lbl))
    xs: list[NDArray[np.float32]] = []
    ys: list[NDArray[np.int8]] = []
    for (cid, s), pts in sorted(grouped.items()):
        fwd = genome[names[cid]]
        tx = fwd if s == 0 else revcomp(fwd)
        arr = np.asarray([p for p, _ in pts], dtype=np.int64)
        xs.append(wavelet_features(tx, arr, spec=spec))
        ys.append(np.asarray([lbl for _, lbl in pts], dtype=np.int8))
    return np.vstack(xs), np.concatenate(ys)


def _select_fit_eval(
    plus_items: Sequence[tuple[int, int, int]],
    minus_items: Sequence[tuple[int, int, int]],
    fit_samples: int,
    eval_samples: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    if eval_samples <= 0:
        fi, _ = split_indices(len(plus_items), fit_samples, 0, rng)
        return [plus_items[int(i)] for i in fi], []
    if minus_items:
        fi, _ = split_indices(len(plus_items), fit_samples, 0, rng)
        ei, _ = split_indices(len(minus_items), eval_samples, 0, rng)
        return [plus_items[int(i)] for i in fi], [minus_items[int(i)] for i in ei]
    fi, ei = split_indices(len(plus_items), fit_samples, eval_samples, rng)
    return [plus_items[int(i)] for i in fi], [plus_items[int(i)] for i in ei]


def load_ss_3class(
    fasta: PathInput,
    gff: PathInput,
    fit_samples: int = 2000,
    eval_samples: int = 0,
    seed: int = 0,
    spec: WaveletSpec = DEFAULT_WAVELET_SPEC,
    shuffle_introns: bool = False,
) -> SplitData:
    genome = read_fasta(fasta)
    by_contig = parse_cds_transcripts(gff)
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
            shuffle_spans(seq, spans, rng)
    names = sorted(genome)
    pd, pa, md, ma = collect_cds_sites(names, genome, by_contig)
    rng_s = np.random.default_rng(seed)
    d_fit, d_eval = _select_fit_eval(pd, md, fit_samples, eval_samples, rng_s)
    a_fit, a_eval = _select_fit_eval(pa, ma, fit_samples, eval_samples, rng_s)
    plus_excl = set(pd) | set(pa)
    minus_excl = set(md) | set(ma)
    bg_fit = sample_background_sites(names, genome, plus_excl, 0, fit_samples, rng_s)
    if eval_samples <= 0:
        bg_eval: list[tuple[int, int, int]] = []
    elif md or ma:
        bg_eval = sample_background_sites(
            names, genome, minus_excl, 1, eval_samples, rng_s
        )
    else:
        bg_eval = sample_background_sites(
            names, genome, plus_excl | set(bg_fit), 0, eval_samples, rng_s
        )
    fit_reqs = (
        [(c, s, p, 0) for c, s, p in d_fit]
        + [(c, s, p, 1) for c, s, p in a_fit]
        + [(c, s, p, 2) for c, s, p in bg_fit]
    )
    eval_reqs = (
        [(c, s, p, 0) for c, s, p in d_eval]
        + [(c, s, p, 1) for c, s, p in a_eval]
        + [(c, s, p, 2) for c, s, p in bg_eval]
    )
    xf, yf = extract_site_requests(names, genome, fit_reqs, spec)
    xe, ye = extract_site_requests(names, genome, eval_reqs, spec)
    return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)


def load_ss_binary(
    fasta: PathInput,
    gff: PathInput,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
    spec: WaveletSpec = DEFAULT_WAVELET_SPEC,
) -> BinarySiteData:
    genome = read_fasta(fasta)
    by_contig = parse_cds_transcripts(gff)
    names = sorted(genome)
    pd, pa, md, ma = collect_cds_sites(names, genome, by_contig)
    rng = np.random.default_rng(seed)
    plus_excl = set(pd) | set(pa)
    minus_excl = set(md) | set(ma)

    def build(
        plus_pos: Sequence[tuple[int, int, int]],
        minus_pos: Sequence[tuple[int, int, int]],
    ) -> SplitData:
        p_fit, p_eval = _select_fit_eval(
            plus_pos, minus_pos, fit_samples, eval_samples, rng
        )
        n_fit = sample_background_sites(names, genome, plus_excl, 0, fit_samples, rng)
        if eval_samples <= 0:
            n_eval: list[tuple[int, int, int]] = []
        elif minus_pos:
            n_eval = sample_background_sites(
                names, genome, minus_excl, 1, eval_samples, rng
            )
        else:
            n_eval = sample_background_sites(
                names, genome, plus_excl | set(n_fit), 0, eval_samples, rng
            )
        fit_reqs = [(c, s, p, 1) for c, s, p in p_fit] + [
            (c, s, p, 0) for c, s, p in n_fit
        ]
        eval_reqs = [(c, s, p, 1) for c, s, p in p_eval] + [
            (c, s, p, 0) for c, s, p in n_eval
        ]
        xf, yf = extract_site_requests(names, genome, fit_reqs, spec)
        xe, ye = extract_site_requests(names, genome, eval_reqs, spec)
        return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)

    return BinarySiteData(donor=build(pd, md), acceptor=build(pa, ma))
