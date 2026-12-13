from __future__ import annotations

import gzip
import math
from itertools import permutations
from pathlib import Path
from typing import IO, cast

import numpy as np
from numba import njit

LUT = np.full(256, 4, np.uint8)
for _code, _value in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3), strict=True):
    LUT[_code] = _value
COMPLEMENT = np.array([3, 2, 1, 0, 4], np.uint8)

HAAR_HALF_WIDTHS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
ROOTS = np.array([1.0, 1.0j, -1.0, -1.0j], np.complex128)
MAPPINGS = np.zeros((5, 6), np.complex128)
for _col, _perm in enumerate(permutations((1, 2, 3))):
    MAPPINGS[0, _col] = ROOTS[0]
    MAPPINGS[1, _col] = ROOTS[_perm[0]]
    MAPPINGS[2, _col] = ROOTS[_perm[1]]
    MAPPINGS[3, _col] = ROOTS[_perm[2]]


def open_text(path: str | Path, mode: str = "rt") -> IO[str]:
    path = str(path)
    return cast(
        IO[str],
        (gzip.open if path.endswith(".gz") else open)(path, mode, encoding="utf-8"),
    )


def read_fasta(path: str | Path) -> dict[str, np.ndarray]:
    records: dict[str, np.ndarray] = {}
    name: str | None = None
    bases = bytearray()

    def finish() -> None:
        nonlocal bases
        if not bases:
            raise ValueError(f"{path}: empty FASTA record {name!r}")
        assert name is not None
        records[name] = LUT[np.frombuffer(bases, np.uint8)]
        bases = bytearray()

    with open_text(path) as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    finish()
                header = line[1:].split(maxsplit=1)
                if not header or header[0] in records:
                    raise ValueError(
                        f"{path}:{line_number}: missing or duplicate FASTA ID"
                    )
                name = header[0]
            elif line:
                if name is None:
                    raise ValueError(f"{path}:{line_number}: expected a FASTA header")
                bases.extend("".join(line.split()).encode("ascii", errors="replace"))
    if name is None:
        raise ValueError(f"{path}: no FASTA records")
    finish()
    return records


def build_haar_dwt_wavelet(half_width: int) -> np.ndarray:
    h = half_width
    q = max(1, h // 2)
    r = h + q - 1
    t = np.arange(-r, r + 1, dtype=np.int64)
    val = 1.0 / math.sqrt(4.0 * h)
    re = np.where((t >= -h) & (t < 0), val, np.where((t >= 0) & (t < h), -val, 0.0))
    im = np.where((t >= -h + q) & (t < q), val, np.where((t >= q) & (t < h + q), -val, 0.0))
    return (re + 1j * im).astype(np.complex128)


def build_haar_dwt_scaling(half_width: int) -> np.ndarray:
    h = half_width
    q = max(1, h // 2)
    r = h + q - 1
    t = np.arange(-r, r + 1, dtype=np.int64)
    val = 1.0 / math.sqrt(4.0 * h)
    re = np.where((t >= -h) & (t < h), val, 0.0)
    im = np.where((t >= -h + q) & (t < h + q), val, 0.0)
    return (re + 1j * im).astype(np.complex128)


def haar_dwt_scalogram(
    signal: np.ndarray,
    levels: int = 5,
    component: str = "detail",
    half_widths: tuple[int, ...] | None = None,
    mode: str = "energy",
) -> np.ndarray:
    n = len(signal)
    if half_widths is None:
        hws = tuple(1 << j for j in range(levels))
    else:
        hws = tuple(half_widths)
    max_s = max(2 * h for h in hws)
    n_base = ((n + max_s - 1) // max_s) * max_s
    sig = np.zeros(n_base + max_s, dtype=np.complex128)
    sig[:n] = signal

    inv_s2 = 1.0 / math.sqrt(2.0)
    is_dyadic = all(h == (1 << j) for j, h in enumerate(hws))
    tree_a_app: list[np.ndarray] = [sig]
    tree_a_det: list[np.ndarray] = []
    if is_dyadic:
        a_cur = sig
        for _ in range(len(hws)):
            even = a_cur[0::2]
            odd = a_cur[1::2]
            tree_a_app.append((even + odd) * inv_s2)
            tree_a_det.append((even - odd) * inv_s2)
            a_cur = tree_a_app[-1]

    out = np.empty((n, len(hws)), dtype=np.float32)
    for j, h in enumerate(hws):
        s = 2 * h
        q = max(1, h // 2)
        n_blocks = n_base // s
        val = 1.0 / math.sqrt(float(s))

        if is_dyadic:
            ca = (
                tree_a_app[j + 1][:n_blocks]
                if component == "approx"
                else tree_a_det[j][:n_blocks]
            )
            if j == 0:
                b_even = sig[1 : 1 + 2 * n_blocks : 2]
                b_odd = sig[2 : 2 + 2 * n_blocks : 2]
                cb = (
                    (b_even + b_odd) * inv_s2
                    if component == "approx"
                    else (b_even - b_odd) * inv_s2
                )
            else:
                b0 = tree_a_app[j - 1]
                b1 = (
                    b0[1 : 1 + 4 * n_blocks : 2] + b0[2 : 2 + 4 * n_blocks : 2]
                ) * inv_s2
                cb = (
                    (b1[0::2] + b1[1::2]) * inv_s2
                    if component == "approx"
                    else (b1[0::2] - b1[1::2]) * inv_s2
                )
        else:
            seg_a = sig[: n_blocks * s].reshape(n_blocks, s)
            seg_b = sig[q : q + n_blocks * s].reshape(n_blocks, s)
            if component == "approx":
                ca = seg_a.sum(axis=1) * val
                cb = seg_b.sum(axis=1) * val
            else:
                ca = (seg_a[:, :h].sum(axis=1) - seg_a[:, h:].sum(axis=1)) * val
                cb = (seg_b[:, :h].sum(axis=1) - seg_b[:, h:].sum(axis=1)) * val

        w = (ca + 1j * cb) * inv_s2
        w_re = np.real(w)
        w_im = np.imag(w)
        energy_dec = w_re * w_re + w_im * w_im
        if mode == "phase":
            val_dec = np.where(
                energy_dec > 1e-12, np.arctan2(w_im, w_re), np.nan
            ).astype(np.float32)
        elif mode == "energy":
            val_dec = energy_dec.astype(np.float32)
        else:
            raise ValueError(f"Unsupported haar_dwt_scalogram mode: {mode!r}")
        out[:, j] = np.repeat(val_dec, s)[:n]
    return out


@njit
def compute_ind(codes: np.ndarray, max_dist: int = 0) -> np.ndarray:
    n = codes.shape[0]
    out = np.full(n, np.nan, dtype=np.float32)
    last = np.full(4, -1, dtype=np.int64)
    for i in range(n):
        b = codes[i]
        if b < 4:
            prev = last[b]
            if prev != -1:
                d = i - prev
                if max_dist <= 0 or d <= max_dist:
                    out[i] = np.float32(d)
            last[b] = i

    last[:] = -1
    for i in range(n - 1, -1, -1):
        b = codes[i]
        if b < 4:
            nxt = last[b]
            if nxt != -1:
                d = nxt - i
                if max_dist <= 0 or d <= max_dist:
                    cur = out[i]
                    if np.isnan(cur) or d < cur:
                        out[i] = np.float32(d)
            last[b] = i
    return out


@njit
def _motif_mask(sequence: np.ndarray, motifs: np.ndarray, lengths: np.ndarray):
    n = sequence.shape[0]
    mask = np.zeros(n, dtype=np.bool_)
    for row in range(motifs.shape[0]):
        k = lengths[row]
        for start in range(n - k + 1):
            hit = True
            for offset in range(k):
                if sequence[start + offset] != motifs[row, offset]:
                    hit = False
                    break
            if hit:
                mask[start] = True
    return mask


__all__ = [
    "COMPLEMENT",
    "HAAR_HALF_WIDTHS",
    "LUT",
    "MAPPINGS",
    "ROOTS",
    "_motif_mask",
    "build_haar_dwt_scaling",
    "build_haar_dwt_wavelet",
    "compute_ind",
    "haar_dwt_scalogram",
    "open_text",
    "read_fasta",
]
