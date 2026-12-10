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

PERIODS: tuple[float, ...] = (2, 3)
MORLET_PERIODS: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0)
HAAR_HALF_WIDTHS: tuple[int, ...] = (2, 4, 8, 16, 32)
W0 = 6.0
MORLET_LIMIT = 8.0
NODES = np.array(
    [
        0.09501250983763744,
        0.2816035507792589,
        0.4580167776572274,
        0.6178762444026438,
        0.7554044083550030,
        0.8656312023878318,
        0.9445750230732324,
        0.9894009349916499,
    ]
)
WEIGHTS = np.array(
    [
        0.1894506104550685,
        0.1826034150449236,
        0.1691565193950025,
        0.1495959888165767,
        0.1246289712555339,
        0.0951585116824928,
        0.0622535239386479,
        0.0271524594117541,
    ]
)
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


def next_fast_len(target: int) -> int:
    if target <= 1:
        return 1
    best = 1 << (target - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            n = p35
            while n < target:
                n <<= 1
            best = min(best, n)
            p35 *= 3
        p5 *= 5
    return best


def revcomp(codes: np.ndarray) -> np.ndarray:
    return COMPLEMENT[codes[::-1]]


def morlet_integral(lower: float, upper: float, w0: float = W0) -> complex:
    lower, upper = max(lower, -MORLET_LIMIT), min(upper, MORLET_LIMIT)
    if lower >= upper:
        return 0.0
    squared = w0 * w0
    norm_squared = -math.expm1(-squared) + 2.0 * math.exp(-0.75 * squared) * math.expm1(
        -0.25 * squared
    )
    norm = 1.0 / math.sqrt(math.sqrt(math.pi) * norm_squared)
    correction = math.exp(-0.5 * squared)
    segments = math.ceil((upper - lower) * 2.0)
    step = (upper - lower) / segments
    integral = 0.0
    for segment in range(segments):
        middle = lower + (segment + 0.5) * step
        left = middle - NODES * step / 2.0
        right = middle + NODES * step / 2.0
        integral += (
            WEIGHTS
            * (step / 2.0)
            * (
                np.exp(-0.5 * left**2) * (np.exp(-1j * w0 * left) - correction)
                + np.exp(-0.5 * right**2) * (np.exp(-1j * w0 * right) - correction)
            )
        ).sum()
    return norm * integral


def build_kernel(
    period: float, w0: float = W0, radius: int | None = None
) -> np.ndarray:
    dilation = period * w0 / (2 * math.pi)
    natural = math.ceil(MORLET_LIMIT * dilation + 0.5)
    if radius is not None:
        natural = min(natural, radius)
    kernel = np.zeros(2 * natural + 1, np.complex128)
    for tap in range(len(kernel)):
        displacement = tap - natural
        kernel[tap] = math.sqrt(dilation) * morlet_integral(
            (displacement - 0.5) / dilation, (displacement + 0.5) / dilation, w0
        )
    return kernel


def build_haar_kernel(half_width: int) -> np.ndarray:
    r = max(4 * half_width, 16)
    length = 2 * r + 1
    t = np.arange(-r, r + 1, dtype=np.int64)
    re = np.zeros(length, dtype=np.float64)
    re[(t >= -half_width) & (t < 0)] = 1.0
    re[(t > 0) & (t <= half_width)] = -1.0

    nz = np.flatnonzero(re)
    diff = np.arange(length, dtype=np.int64)[:, None] - nz[None, :]
    odd = (diff != 0) & ((diff & 1) != 0)
    im = (2.0 / math.pi) * np.where(odd, re[nz][None, :] / np.where(odd, diff, 1), 0.0).sum(axis=1)

    re -= re.mean()
    im -= im.mean()
    kernel = re + 1j * im
    norm = float(np.linalg.norm(kernel))
    if norm > 0.0:
        kernel /= norm
    return kernel


class CwtFeatureBank:
    def __init__(
        self,
        sequence: np.ndarray,
        periods: tuple[float, ...] = PERIODS,
        w0: float = W0,
        radius: int | None = None,
        chunk: int = 100_000,
    ):
        self.codes = sequence
        self.length = len(sequence)
        self.reverse_codes = revcomp(sequence)
        self.chunk = chunk
        kernels = [
            (len(kernel) // 2, kernel)
            for period in periods
            for kernel in [build_kernel(period, w0, radius)]
        ]
        self.max_radius = max(radius for radius, _ in kernels)
        self.channels = 12 * len(kernels)
        self.n_fft = next_fast_len(chunk + 4 * self.max_radius)
        self.kernel_ffts = [
            (radius, np.asarray(np.fft.fft(kernel, n=self.n_fft), np.complex128))
            for radius, kernel in kernels
        ]

    def _gather_sorted(self, codes: np.ndarray, positions: np.ndarray) -> np.ndarray:
        features = np.empty((len(positions), self.channels), np.float32)
        if not len(positions):
            return features
        order = np.argsort(positions, kind="stable")
        sorted_positions = positions[order]
        first = (int(sorted_positions[0]) // self.chunk) * self.chunk
        last = (int(sorted_positions[-1]) // self.chunk) * self.chunk
        for start in range(first, last + 1, self.chunk):
            end = start + self.chunk
            lo = np.searchsorted(sorted_positions, start, side="left")
            hi = np.searchsorted(sorted_positions, end, side="left")
            if lo == hi:
                continue
            chunk_positions, rows = sorted_positions[lo:hi], order[lo:hi]
            seg_start = start - self.max_radius
            segment = np.full(end - start + 2 * self.max_radius, 4, np.uint8)
            valid_start = max(seg_start, 0)
            valid_end = min(end + self.max_radius, self.length)
            if valid_start < valid_end:
                segment[valid_start - seg_start : valid_end - seg_start] = codes[
                    valid_start:valid_end
                ]
            signal_fft = np.asarray(
                np.fft.fft(MAPPINGS[segment], n=self.n_fft, axis=0), np.complex128
            )
            for kernel_index, (radius, kernel_fft) in enumerate(self.kernel_ffts):
                conv = np.asarray(
                    np.fft.ifft(signal_fft * kernel_fft[:, None], axis=0),
                    np.complex128,
                )
                responses = conv[(chunk_positions - seg_start) + radius]
                features[rows, kernel_index * 12 : (kernel_index + 1) * 12] = np.hstack(
                    (responses.real, responses.imag)
                ).astype(np.float32)
        return features

    def gather(self, positions: np.ndarray, strands: np.ndarray) -> np.ndarray:
        positions = np.asarray(positions, np.int64)
        strands = np.asarray(strands)
        features = np.zeros((len(positions), self.channels), np.float32)
        overlaps = (positions >= -self.max_radius) & (
            positions < self.length + self.max_radius
        )
        for value, codes in ((0, self.codes), (1, self.reverse_codes)):
            mask = (strands == value) & overlaps
            if mask.any():
                oriented = positions[mask]
                if value == 1:
                    oriented = self.length - 1 - oriented
                features[mask] = self._gather_sorted(codes, oriented)
        return features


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


def cwt_features(
    bank: CwtFeatureBank,
    positions: np.ndarray,
    strands: np.ndarray,
    width: int = 1,
) -> np.ndarray:
    positions = np.asarray(positions, np.int64)
    strands = np.asarray(strands)
    if width > 1:
        step = np.where(strands == 0, 1, -1)
        return np.hstack(
            [bank.gather(positions + offset * step, strands) for offset in range(width)]
        )
    return bank.gather(positions, strands)


__all__ = [
    "COMPLEMENT",
    "HAAR_HALF_WIDTHS",
    "LUT",
    "MAPPINGS",
    "MORLET_LIMIT",
    "MORLET_PERIODS",
    "NODES",
    "PERIODS",
    "ROOTS",
    "W0",
    "WEIGHTS",
    "CwtFeatureBank",
    "_motif_mask",
    "build_haar_kernel",
    "build_kernel",
    "cwt_features",
    "morlet_integral",
    "next_fast_len",
    "open_text",
    "read_fasta",
    "revcomp",
]
