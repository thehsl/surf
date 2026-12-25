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

DEFAULT_SCALES: tuple[int, ...] = (4, 8, 16, 32, 64, 128)
DEFAULT_WINDOW_FN: str = "boxcar"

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


def one_cycle_wavelet(
    w: int, window_fn: str = DEFAULT_WINDOW_FN
) -> NDArray[np.complex128]:
    if w < 2:
        raise ValueError(f"scale must be >= 2: {w}")
    n = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    carrier = np.exp(-1j * 2.0 * np.pi * n / float(w))
    key = window_fn.strip().lower()
    if key == "boxcar":
        win = np.ones(w, dtype=np.float64)
    elif key == "hann":
        win = np.hanning(w).astype(np.float64)
    else:
        raise ValueError(f"Unknown window function: {window_fn}")
    win_sum = float(np.sum(win))
    if win_sum <= 0.0:
        raise ValueError(f"window '{window_fn}' has zero sum at scale {w}")
    mean = complex(np.sum(win * carrier)) / win_sum
    psi = win * (carrier - mean)
    norm = float(np.linalg.norm(psi))
    if norm <= 0.0:
        raise ValueError(f"wavelet has zero norm at scale {w} for '{window_fn}'")
    return (psi / norm).astype(np.complex128)


@dataclass(frozen=True)
class WaveletSpec:
    scales: tuple[int, ...] = DEFAULT_SCALES
    window_fn: str = DEFAULT_WINDOW_FN
    mapping: ComplexMapping | None = None
    mask_site: bool = True

    def max_window(self) -> int:
        if not self.scales:
            return 0
        return max(self.scales)

    def validate(self) -> None:
        if not self.scales:
            raise ValueError("scales must be non-empty")
        for w in self.scales:
            one_cycle_wavelet(w, self.window_fn)

    def n_channels(self) -> int:
        return 3 if self.mapping is None else 1

    def feature_dim(self) -> int:
        self.validate()
        return len(self.scales) * self.n_channels() * 2

    def component_layout(
        self,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        self.validate()
        s_grid, c_grid, p_grid = np.meshgrid(
            np.arange(len(self.scales), dtype=np.int64),
            np.arange(self.n_channels(), dtype=np.int64),
            np.arange(2, dtype=np.int64),
            indexing="ij",
        )
        return s_grid.ravel(), c_grid.ravel(), p_grid.ravel()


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
    mask_site: bool = True,
) -> NDArray[np.uint8]:
    if window_len < 2:
        raise ValueError(f"window_len must be >= 2: {window_len}")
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
    out = np.where(valid, codes[clipped], np.uint8(4)).astype(np.uint8)
    if mask_site:
        out[:, center : center + 2] = np.uint8(4)
    return out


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
    win = extract_centered_windows(codes, t, max_w, mask_site=spec.mask_site)
    if spec.mapping is not None:
        sig = map_table(spec.mapping)[win][:, :, None]
    else:
        sig = ORTHO_BASE[win]
    blocks: list[NDArray[np.float64]] = []
    n_samples = len(t)
    n_ch = spec.n_channels()
    for w in spec.scales:
        off = (max_w - w) // 2
        sub = sig[:, off : off + w, :]
        psi = one_cycle_wavelet(w, spec.window_fn)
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
        for s_idx, seq in ((0, fwd), (1, revcomp(fwd))):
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


def load_ss_4class(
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
    dp, dn, ap, an = collect_cds_sites(names, genome, by_contig)
    rng_s = np.random.default_rng(seed)
    fit_reqs: list[tuple[int, int, int, int]] = []
    eval_reqs: list[tuple[int, int, int, int]] = []
    for items, cls_id, shift in ((dp, 0, 0), (dn, 2, 0), (ap, 1, 1), (an, 3, 1)):
        fi, ei = split_indices(len(items), fit_samples, eval_samples, rng_s)
        fit_reqs.extend(
            (items[int(i)][0], items[int(i)][1], items[int(i)][2] - shift, cls_id)
            for i in fi
        )
        eval_reqs.extend(
            (items[int(i)][0], items[int(i)][1], items[int(i)][2] - shift, cls_id)
            for i in ei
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
    dp, dn, ap, an = collect_cds_sites(names, genome, by_contig)
    rng = np.random.default_rng(seed)

    def build(
        pos: list[tuple[int, int, int]],
        neg: list[tuple[int, int, int]],
        shift: int,
    ) -> SplitData:
        pf, pe = split_indices(len(pos), fit_samples, eval_samples, rng)
        nf, ne = split_indices(len(neg), fit_samples, eval_samples, rng)
        fit_reqs = [
            (pos[int(i)][0], pos[int(i)][1], pos[int(i)][2] - shift, 1) for i in pf
        ] + [(neg[int(i)][0], neg[int(i)][1], neg[int(i)][2] - shift, 0) for i in nf]
        eval_reqs = [
            (pos[int(i)][0], pos[int(i)][1], pos[int(i)][2] - shift, 1) for i in pe
        ] + [(neg[int(i)][0], neg[int(i)][1], neg[int(i)][2] - shift, 0) for i in ne]
        xf, yf = extract_site_requests(names, genome, fit_reqs, spec)
        xe, ye = extract_site_requests(names, genome, eval_reqs, spec)
        return SplitData(x_fit=xf, y_fit=yf, x_eval=xe, y_eval=ye)

    return BinarySiteData(donor=build(dp, dn, 0), acceptor=build(ap, an, 1))
