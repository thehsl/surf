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
ORTHO_HAAR_HALF_WIDTHS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
INDEP_MAPS: tuple[int, int, int] = (0, 2, 4)
ORTHO_HAAR_OPS = np.array(
    [
        (-64, 0, 0, 64, 1),
        (-64, 0, 0, 64, -1),
        (-64, -32, -32, 0, -1),
        (-32, -16, -16, 0, -1),
        (-16, -8, -8, 0, -1),
        (-8, -4, -4, 0, -1),
        (-4, -2, -2, 0, -1),
        (-4, -3, -3, -2, -1),
        (-2, -1, -1, 0, -1),
        (0, 32, 32, 64, -1),
        (0, 16, 16, 32, -1),
        (0, 8, 8, 16, -1),
        (0, 4, 4, 8, -1),
        (0, 2, 2, 4, -1),
        (0, 1, 1, 2, -1),
        (2, 3, 3, 4, -1),
    ],
    dtype=np.int64,
)
ORTHO_HAAR_WAVELET_SPECS: tuple[tuple[int, str], ...] = tuple(
    (int((a1 - a0 + b1 - b0) // 2), "approx" if sign > 0 else "detail")
    for a0, a1, b0, b1, sign in ORTHO_HAAR_OPS
)
ORTHO_HAAR_FEAT_DIM: int = 3 * len(ORTHO_HAAR_WAVELET_SPECS)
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


def build_haar_dwt_detail(half_width: int) -> np.ndarray:
    h = half_width
    q = max(1, h // 2)
    r = h + q - 1
    t = np.arange(-r, r + 1, dtype=np.int64)
    val = 1.0 / math.sqrt(4.0 * h)
    re = np.where((t >= -h) & (t < 0), val, np.where((t >= 0) & (t < h), -val, 0.0))
    im = np.where(
        (t >= -h + q) & (t < q), val, np.where((t >= q) & (t < h + q), -val, 0.0)
    )
    return (re + 1j * im).astype(np.complex128)


def build_haar_dwt_approx(half_width: int) -> np.ndarray:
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


@njit
def _put_complex_ortho3(
    w: np.ndarray,
    norm: float,
    maps_re: np.ndarray,
    maps_im: np.ndarray,
    out: np.ndarray,
    row: int,
    base: int,
) -> None:
    z0_re = 0.0
    z1_re = 0.0
    z2_re = 0.0
    z2_im = 0.0
    for b in range(4):
        wb = w[b]
        z0_re += maps_re[b, 0] * wb
        z1_re += maps_re[b, 1] * wb
        z2_re += maps_re[b, 2] * wb
        z2_im += maps_im[b, 2] * wb
    inv_s2 = 1.0 / math.sqrt(2.0)
    out[row, base] = z2_re * inv_s2 * norm
    out[row, base + 1] = -z2_im * inv_s2 * norm
    out[row, base + 2] = (z0_re + z1_re - z2_re) * 0.5 * norm


@njit
def _extract_ortho_haar_numba(
    seq: np.ndarray,
    dinuc_starts: np.ndarray,
    ops: np.ndarray,
    maps_re: np.ndarray,
    maps_im: np.ndarray,
    extra_half_width: int,
) -> np.ndarray:
    n = seq.shape[0]
    m = dinuc_starts.shape[0]
    dim = 54 if extra_half_width > 0 else 48
    out = np.empty((m, dim), dtype=np.float32)
    cs = np.zeros((129, 4), dtype=np.int32)
    w = np.empty(4, dtype=np.float64)
    el = np.empty(4, dtype=np.float64)
    er = np.empty(4, dtype=np.float64)
    s_ext = 1.0 / math.sqrt(2.0 * extra_half_width) if extra_half_width > 0 else 0.0

    for i in range(m):
        p0 = int(dinuc_starts[i])
        for k in range(128):
            pos = p0 - 64 + k if k < 64 else p0 + 2 + (k - 64)
            for b in range(4):
                cs[k + 1, b] = cs[k, b]
            if 0 <= pos < n:
                code = seq[pos]
                if code < 4:
                    cs[k + 1, code] += 1
        for wi in range(ops.shape[0]):
            a0 = int(ops[wi, 0]) + 64
            a1 = int(ops[wi, 1]) + 64
            b0 = int(ops[wi, 2]) + 64
            b1 = int(ops[wi, 3]) + 64
            sign = float(ops[wi, 4])
            norm = 1.0 / math.sqrt(float((a1 - a0) + (b1 - b0)))
            for b in range(4):
                w[b] = float(cs[a1, b] - cs[a0, b]) + sign * float(
                    cs[b1, b] - cs[b0, b]
                )
            _put_complex_ortho3(w, norm, maps_re, maps_im, out, i, wi * 3)
        if extra_half_width > 0:
            for b in range(4):
                el[b] = 0.0
                er[b] = 0.0
            for pos in range(max(0, p0 - extra_half_width), max(0, min(p0, n))):
                code = seq[pos]
                if code < 4:
                    el[code] += 1.0
            for pos in range(
                max(0, min(p0 + 2, n)), max(0, min(p0 + 2 + extra_half_width, n))
            ):
                code = seq[pos]
                if code < 4:
                    er[code] += 1.0
            for b in range(4):
                w[b] = el[b] + er[b]
            _put_complex_ortho3(w, s_ext, maps_re, maps_im, out, i, 48)
            for b in range(4):
                w[b] = el[b] - er[b]
            _put_complex_ortho3(w, s_ext, maps_re, maps_im, out, i, 51)
    return out


def extract_ortho_haar_features(
    seq: np.ndarray,
    dinuc_starts: np.ndarray,
    extra_half_width: int = 0,
) -> np.ndarray:
    dim = ORTHO_HAAR_FEAT_DIM + (6 if extra_half_width > 0 else 0)
    if len(dinuc_starts) == 0:
        return np.empty((0, dim), dtype=np.float32)
    maps3 = MAPPINGS[:4, INDEP_MAPS]
    return _extract_ortho_haar_numba(
        seq,
        np.asarray(dinuc_starts, dtype=np.int64),
        ORTHO_HAAR_OPS,
        np.ascontiguousarray(maps3.real, dtype=np.float64),
        np.ascontiguousarray(maps3.imag, dtype=np.float64),
        int(extra_half_width),
    )


__all__ = [
    "COMPLEMENT",
    "HAAR_HALF_WIDTHS",
    "INDEP_MAPS",
    "LUT",
    "MAPPINGS",
    "ORTHO_HAAR_FEAT_DIM",
    "ORTHO_HAAR_HALF_WIDTHS",
    "ORTHO_HAAR_WAVELET_SPECS",
    "ROOTS",
    "_motif_mask",
    "build_haar_dwt_approx",
    "build_haar_dwt_detail",
    "extract_ortho_haar_features",
    "haar_dwt_scalogram",
    "open_text",
    "read_fasta",
]
