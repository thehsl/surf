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
Site: TypeAlias = tuple[int, int, int]

ALL_MAPPINGS: tuple[ComplexMapping, ...] = ("MK", "WS", "RY")
DEFAULT_SCALES: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
DEFAULT_CYCLES: tuple[int, ...] = (0, 1, 2)

LUT = np.full(256, 4, np.uint8)
for _ch, _val in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3), strict=True):
    LUT[_ch] = _val
COMPLEMENT = np.array([3, 2, 1, 0, 4], np.uint8)

COMPLEX_TABLES: dict[ComplexMapping, NDArray[np.complex128]] = {
    "MK": np.array([1.0, 1.0j, -1.0, -1.0j, 0.0], dtype=np.complex128),
    "WS": np.array([1.0, -1.0j, -1.0, 1.0j, 0.0], dtype=np.complex128),
    "RY": np.array([1.0, -1.0, 1.0j, -1.0j, 0.0], dtype=np.complex128),
}


def parse_ints(raw: str) -> tuple[int, ...]:
    parts = [item.strip() for item in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"Invalid integer list: {raw}")
    return tuple(int(p) for p in parts)


def normalize_mapping(mapping: str) -> ComplexMapping:
    key = mapping.upper()
    if key in COMPLEX_TABLES:
        return cast(ComplexMapping, key)
    raise ValueError(f"Unknown mapping: {mapping}")


def map_table(mapping: ComplexMapping) -> NDArray[np.complex128]:
    return COMPLEX_TABLES[normalize_mapping(mapping)]


def open_text(path: PathInput) -> IO[str]:
    p = str(path)
    return cast(
        IO[str], (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8")
    )


def encode_dna(seq: str) -> tuple[str, NDArray[np.uint8]]:
    clean = seq.strip().upper()
    if not clean or any(ch not in "ACGTN" for ch in clean):
        raise ValueError(f"Invalid DNA sequence: {seq!r}")
    return clean, LUT[np.frombuffer(clean.encode("ascii"), np.uint8)]


def map_signal(
    seq: str, mapping: ComplexMapping = "WS"
) -> tuple[str, NDArray[np.complex128]]:
    clean, codes = encode_dna(seq)
    return clean, map_table(mapping)[codes]


def revcomp(codes: NDArray[np.uint8]) -> NDArray[np.uint8]:
    return COMPLEMENT[codes[::-1]]


def cycle_wavelet(w: int, cycles: int = 1) -> NDArray[np.complex128]:
    if w < 3:
        raise ValueError(f"scale must be >= 3: {w}")
    if cycles < 0 or cycles > w // 2:
        raise ValueError(f"cycle {cycles} out of range 0..{w // 2} for scale {w}")
    n = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    return (
        np.exp(-1j * 2.0 * np.pi * float(cycles) * n / float(w)) / math.sqrt(float(w))
    ).astype(np.complex128)


@dataclass(frozen=True)
class WaveletConfig:
    scales: tuple[int, ...] = DEFAULT_SCALES
    cycles: tuple[int, ...] = DEFAULT_CYCLES

    def max_window(self) -> int:
        return max(self.scales, default=0)

    def valid_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (w, m) for w in self.scales for m in self.cycles if 0 <= m <= w // 2
        )

    def validate(self) -> None:
        if not self.scales or not self.cycles:
            raise ValueError("scales and cycles must be non-empty")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("scales must not contain duplicates")
        if len(set(self.cycles)) != len(self.cycles):
            raise ValueError("cycles must not contain duplicates")
        if any(w < 3 for w in self.scales):
            raise ValueError("scale must be >= 3")
        if any(m < 0 for m in self.cycles):
            raise ValueError("cycle must be >= 0")
        if not self.valid_pairs():
            raise ValueError(
                "no valid (scale, cycle) pair satisfies cycle <= scale // 2"
            )

    def dim(self) -> int:
        self.validate()
        return len(self.valid_pairs()) * 2 * len(ALL_MAPPINGS)

    def component_layout(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        self.validate()
        scale_pos = {w: idx for idx, w in enumerate(self.scales)}
        arr = np.asarray(
            [
                (scale_pos[w], mi, part)
                for mi in range(len(ALL_MAPPINGS))
                for w, _ in self.valid_pairs()
                for part in (0, 1)
            ],
            dtype=np.int64,
        )
        return arr[:, 0], arr[:, 1], arr[:, 2]


DEFAULT_WAVELET_CONFIG = WaveletConfig()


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
    if len(codes) == 0:
        return np.full((len(t), window_len), 4, dtype=np.uint8)
    pos = t[:, None] + (np.arange(window_len, dtype=np.int64) - (window_len - 1) // 2)
    valid = (pos >= 0) & (pos < len(codes))
    return np.where(valid, codes[np.clip(pos, 0, len(codes) - 1)], np.uint8(4)).astype(
        np.uint8
    )


def wavelet_features(
    codes: NDArray[np.uint8],
    targets: Sequence[int] | NDArray[np.int64],
    cfg: WaveletConfig = DEFAULT_WAVELET_CONFIG,
) -> NDArray[np.float32]:
    cfg.validate()
    t = np.asarray(targets, dtype=np.int64)
    if len(t) == 0:
        return np.empty((0, cfg.dim()), dtype=np.float32)
    max_w = cfg.max_window()
    max_left = (max_w - 1) // 2
    win = extract_centered_windows(codes, t, max_w)
    kernels = [
        (w, max_left - (w - 1) // 2, cycle_wavelet(w, m).conj())
        for w, m in cfg.valid_pairs()
    ]
    blocks = [
        np.stack((c.real, c.imag), axis=-1)
        for mapping in ALL_MAPPINGS
        for sig in (map_table(mapping)[win],)
        for w, off, k in kernels
        for c in (sig[:, off : off + w] @ k,)
    ]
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
        name, buf = None, bytearray()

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


def merge_spans(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def read_gff_exons(
    gff: PathInput,
    name_to_id: dict[str, int],
    lens: Sequence[int],
    repeat_types: Sequence[str] = (),
) -> tuple[
    list[tuple[int, int, int, int]],
    dict[tuple[int, str, int], list[tuple[int, int]]],
    list[tuple[int, int, int]],
]:
    skip: set[str] = set()
    raw_exons: list[tuple[tuple[int, int, int, int], list[str]]] = []
    txs: dict[tuple[int, str, int], list[tuple[int, int]]] = defaultdict(list)
    repeats: list[tuple[int, int, int]] = []
    rep_set = set(repeat_types)
    with open_text(gff) as handle:
        for line in handle:
            if line.startswith("##FASTA"):
                break
            t = line.rstrip("\r\n")
            if not t or t.startswith("#"):
                continue
            cols = t.split("\t")
            if len(cols) != 9:
                continue
            ftype = cols[2]
            if ftype in ("gene", "pseudogene"):
                item_id = parse_attrs(cols[8]).get("ID", "").strip()
                if item_id:
                    skip.add(item_id)
                continue
            cid = name_to_id.get(cols[0])
            if cid is None:
                continue
            if ftype in rep_set:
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
            parents = [
                p.strip()
                for p in parse_attrs(cols[8]).get("Parent", "").split(",")
                if p.strip()
            ]
            raw_exons.append(((cid, s, e, strand), parents))
            for p in parents:
                txs[(cid, p, strand)].append((s, e))
    exons = list(
        {
            iv
            for iv, parents in raw_exons
            if not parents or any(p not in skip for p in parents)
        }
    )
    merged_txs = {
        k: merge_spans(v) for k, v in txs.items() if k[1] not in skip and len(v) >= 2
    }
    return exons, merged_txs, repeats


def read_splice_sites(
    gff: PathInput,
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
) -> tuple[list[Site], list[Site], list[Site], list[Site]]:
    lens = [len(genome[n]) for n in names]
    _, txs, _ = read_gff_exons(gff, {n: i for i, n in enumerate(names)}, lens)
    sets: list[set[Site]] = [set(), set(), set(), set()]
    for (cid, _, strand), spans in txs.items():
        n = lens[cid]
        for (_, a_end), (b_start, _) in pairwise(spans):
            if b_start < a_end + 3 or b_start - 1 > n:
                continue
            if strand == 0:
                sets[0].add((cid, 0, a_end))
                sets[1].add((cid, 0, b_start - 3))
            else:
                sets[2].add((cid, 1, n - (b_start - 1)))
                sets[3].add((cid, 1, n - a_end - 2))
    return sorted(sets[0]), sorted(sets[1]), sorted(sets[2]), sorted(sets[3])


def sample_background_sites(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    excluded: set[Site],
    strand: int,
    count: int,
    rng: np.random.Generator,
) -> list[Site]:
    lengths = np.array([max(0, len(genome[n]) - 1) for n in names], dtype=np.int64)
    total = int(np.sum(lengths))
    if count <= 0 or total == 0:
        return []
    if total <= max(count * 8, 4096):
        pool = [
            (cid, strand, pos)
            for cid, span in enumerate(lengths)
            for pos in range(int(span))
            if (cid, strand, pos) not in excluded
        ]
        if not pool:
            return []
        return [
            pool[int(i)]
            for i in rng.choice(len(pool), size=min(count, len(pool)), replace=False)
        ]
    cum = np.cumsum(lengths)
    chosen, seen, draws, limit = [], set(excluded), 0, max(count * 16, 1024)
    while len(chosen) < count and draws < limit:
        batch = rng.integers(0, total, size=max((count - len(chosen)) * 2, 64))
        draws += len(batch)
        cids = np.searchsorted(cum, batch, side="right")
        starts = np.where(cids > 0, cum[cids - 1], 0)
        for cid_v, pos_v in zip(cids, batch - starts, strict=True):
            item = (int(cid_v), strand, int(pos_v))
            if item not in seen:
                seen.add(item)
                chosen.append(item)
                if len(chosen) == count:
                    break
    return chosen


def _split_fit_eval(
    plus_items: Sequence[Site],
    minus_items: Sequence[Site],
    fit_n: int,
    eval_n: int,
    rng: np.random.Generator,
) -> tuple[list[Site], list[Site]]:
    def take(items: Sequence[Site], n: int) -> list[Site]:
        return [
            items[int(i)] for i in rng.permutation(len(items))[: min(len(items), n)]
        ]

    if eval_n <= 0:
        return take(plus_items, fit_n), []
    if minus_items:
        return take(plus_items, fit_n), take(minus_items, eval_n)
    perm = rng.permutation(len(plus_items))
    nf = min(len(plus_items), fit_n)
    ne = min(len(plus_items) - nf, eval_n)
    return (
        [plus_items[int(i)] for i in perm[:nf]],
        [plus_items[int(i)] for i in perm[nf : nf + ne]],
    )


def extract_site_requests(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    reqs: Sequence[tuple[int, int, int, int]],
    cfg: WaveletConfig,
) -> tuple[NDArray[np.float32], NDArray[np.int8]]:
    if not reqs:
        return np.empty((0, cfg.dim()), dtype=np.float32), np.empty(0, dtype=np.int8)
    grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for cid, s, pos, lbl in reqs:
        grouped[(cid, s)].append((pos, lbl))
    xs, ys = [], []
    for (cid, s), pts in sorted(grouped.items()):
        tx = genome[names[cid]] if s == 0 else revcomp(genome[names[cid]])
        xs.append(wavelet_features(tx, [p for p, _ in pts], cfg=cfg))
        ys.append(np.asarray([lbl for _, lbl in pts], dtype=np.int8))
    return np.vstack(xs), np.concatenate(ys)


def _sample_bg_pair(
    names: Sequence[str],
    genome: dict[str, NDArray[np.uint8]],
    plus_excl: set[Site],
    minus_excl: set[Site],
    use_minus: bool,
    fit_n: int,
    eval_n: int,
    rng: np.random.Generator,
) -> tuple[list[Site], list[Site]]:
    bg_fit = sample_background_sites(names, genome, plus_excl, 0, fit_n, rng)
    if eval_n <= 0:
        return bg_fit, []
    excl, strand = (minus_excl, 1) if use_minus else (plus_excl | set(bg_fit), 0)
    return bg_fit, sample_background_sites(names, genome, excl, strand, eval_n, rng)


def load_ss_3class(
    fasta: PathInput,
    gff: PathInput,
    fit_samples: int = 2000,
    eval_samples: int = 0,
    seed: int = 0,
    cfg: WaveletConfig = DEFAULT_WAVELET_CONFIG,
) -> SplitData:
    genome = read_fasta(fasta)
    names = sorted(genome)
    pd, pa, md, ma = read_splice_sites(gff, names, genome)
    rng = np.random.default_rng(seed)
    d_fit, d_eval = _split_fit_eval(pd, md, fit_samples, eval_samples, rng)
    a_fit, a_eval = _split_fit_eval(pa, ma, fit_samples, eval_samples, rng)
    bg_fit, bg_eval = _sample_bg_pair(
        names,
        genome,
        set(pd) | set(pa),
        set(md) | set(ma),
        bool(md or ma),
        fit_samples,
        eval_samples,
        rng,
    )
    xf, yf = extract_site_requests(
        names,
        genome,
        [(*s, 0) for s in d_fit] + [(*s, 1) for s in a_fit] + [(*s, 2) for s in bg_fit],
        cfg,
    )
    xe, ye = extract_site_requests(
        names,
        genome,
        [(*s, 0) for s in d_eval]
        + [(*s, 1) for s in a_eval]
        + [(*s, 2) for s in bg_eval],
        cfg,
    )
    return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)


def load_ss_binary(
    fasta: PathInput,
    gff: PathInput,
    fit_samples: int = 5000,
    eval_samples: int = 5000,
    seed: int = 0,
    cfg: WaveletConfig = DEFAULT_WAVELET_CONFIG,
) -> BinarySiteData:
    genome = read_fasta(fasta)
    names = sorted(genome)
    pd, pa, md, ma = read_splice_sites(gff, names, genome)
    rng = np.random.default_rng(seed)
    plus_excl, minus_excl = set(pd) | set(pa), set(md) | set(ma)

    def build(p_pos: Sequence[Site], m_pos: Sequence[Site]) -> SplitData:
        p_fit, p_eval = _split_fit_eval(p_pos, m_pos, fit_samples, eval_samples, rng)
        n_fit, n_eval = _sample_bg_pair(
            names,
            genome,
            plus_excl,
            minus_excl,
            bool(m_pos),
            fit_samples,
            eval_samples,
            rng,
        )
        xf, yf = extract_site_requests(
            names, genome, [(*s, 1) for s in p_fit] + [(*s, 0) for s in n_fit], cfg
        )
        xe, ye = extract_site_requests(
            names, genome, [(*s, 1) for s in p_eval] + [(*s, 0) for s in n_eval], cfg
        )
        return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)

    return BinarySiteData(donor=build(pd, md), acceptor=build(pa, ma))
