from __future__ import annotations

import numpy as np
from numba import njit


@njit
def compute_mind(codes: np.ndarray, max_dist: int = 0) -> np.ndarray:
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


__all__ = ["compute_mind"]


def _brute_force_mind(codes: np.ndarray, max_dist: int = 0) -> np.ndarray:
    n = len(codes)
    out = np.full(n, np.nan, dtype=np.float32)
    for i in range(n):
        b = codes[i]
        if b >= 4:
            continue
        best = n + 1
        for j in range(n):
            if j != i and codes[j] == b:
                best = min(best, abs(i - j))
        if best <= n and (max_dist <= 0 or best <= max_dist):
            out[i] = np.float32(best)
    return out


def _test_mind() -> None:
    from haar import COMPLEMENT, LUT

    def encode(seq: str) -> np.ndarray:
        return LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]

    assert len(compute_mind(np.empty(0, dtype=np.uint8))) == 0
    assert np.allclose(
        compute_mind(encode("ACGTA")),
        [4.0, np.nan, np.nan, np.nan, 4.0],
        equal_nan=True,
    )
    assert np.allclose(
        compute_mind(encode("AACTA")),
        [1.0, 1.0, np.nan, np.nan, 3.0],
        equal_nan=True,
    )
    assert np.allclose(
        compute_mind(encode("ANANA")),
        [2.0, np.nan, 2.0, np.nan, 2.0],
        equal_nan=True,
    )
    assert np.allclose(
        compute_mind(encode("ACGTA"), max_dist=3),
        [np.nan, np.nan, np.nan, np.nan, np.nan],
        equal_nan=True,
    )
    assert np.allclose(
        compute_mind(encode("AACTA"), max_dist=2),
        [1.0, 1.0, np.nan, np.nan, np.nan],
        equal_nan=True,
    )
    assert np.allclose(
        compute_mind(encode("AAATGTGTCC"), max_dist=3),
        [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0],
        equal_nan=True,
    )
    assert np.allclose(
        compute_mind(encode("ACATGATGTCC"), max_dist=0),
        [2.0, 8.0, 2.0, 3.0, 3.0, 3.0, 2.0, 3.0, 2.0, 1.0, 1.0],
        equal_nan=True,
    )

    rng = np.random.default_rng(0)
    for _ in range(20):
        seq = rng.integers(0, 5, size=80, dtype=np.uint8)
        got = compute_mind(seq)
        ref = _brute_force_mind(seq)
        assert np.allclose(got, ref, equal_nan=True)

        got_cap = compute_mind(seq, max_dist=5)
        ref_cap = _brute_force_mind(seq, max_dist=5)
        assert np.allclose(got_cap, ref_cap, equal_nan=True)

        rc = COMPLEMENT[seq[::-1]]
        assert np.allclose(compute_mind(rc), got[::-1], equal_nan=True)


if __name__ == "__main__":
    _test_mind()
    print("all mind tests passed")
