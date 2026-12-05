#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "figures"))

import cwt

TEST_CASES: tuple[tuple[float, float, int | None], ...] = (
    (2.0, 6.0, None),
    (3.0, 6.0, None),
    (6.0, 6.0, None),
    (12.0, 6.0, None),
    (3.0, 6.0, 10),
    (6.0, 6.0, 20),
)

TOL = 1e-14


def run_rust_kernels(
    cases: tuple[tuple[float, float, int | None], ...],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    surfboard_path = (ROOT / "surfboard").resolve()
    waveread_path = (ROOT / "waveread").resolve()
    case_lines = []
    for period, w0, radius in cases:
        r_expr = "None" if radius is None else f"Some({radius}usize)"
        case_lines.append(f"        ({period!r}_f64, {w0!r}_f64, {r_expr}),")
    cases_code = "\n".join(case_lines)

    main_rs = f"""\
fn dump(tag: &str, idx: usize, k: &[surfboard::cwt::Complex64]) {{
    println!("{{tag}} {{idx}} {{}}", k.len());
    for c in k {{
        println!("{{:.17e}} {{:.17e}}", c.re, c.im);
    }}
}}

fn main() {{
    let cases: &[(f64, f64, Option<usize>)] = &[
{cases_code}
    ];
    for (idx, &(period, w0, radius)) in cases.iter().enumerate() {{
        let sb = surfboard::cwt::build_kernel(period, w0, radius);
        let wr = waveread::cwt_engine::build_kernel(period, w0, radius);
        dump("SURFBOARD", idx, &sb);
        dump("WAVEREAD", idx, &wr);
    }}
}}
"""
    cargo_toml = f"""\
[package]
name = "wavelet_parity_harness"
version = "0.1.0"
edition = "2024"

[dependencies]
surfboard = {{ path = "{surfboard_path}" }}
waveread = {{ path = "{waveread_path}" }}
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "src").mkdir()
        (tmp_dir / "Cargo.toml").write_text(cargo_toml, encoding="utf-8")
        (tmp_dir / "src" / "main.rs").write_text(main_rs, encoding="utf-8")
        lockfile = waveread_path / "Cargo.lock"
        if lockfile.exists():
            (tmp_dir / "Cargo.lock").write_bytes(lockfile.read_bytes())

        result = subprocess.run(
            ["cargo", "run", "--offline", "--quiet", "--release"],
            cwd=tmp_dir,
            check=True,
            capture_output=True,
            text=True,
        )

    sb_kernels: list[np.ndarray] = []
    wr_kernels: list[np.ndarray] = []
    lines = iter(result.stdout.splitlines())
    for line in lines:
        if line.startswith(("SURFBOARD ", "WAVEREAD ")):
            tag, _, length_str = line.split()
            length = int(length_str)
            arr = np.empty(length, dtype=np.complex128)
            for i in range(length):
                re_s, im_s = next(lines).split()
                arr[i] = complex(float(re_s), float(im_s))
            if tag == "SURFBOARD":
                sb_kernels.append(arr)
            else:
                wr_kernels.append(arr)
    assert len(sb_kernels) == len(cases) and len(wr_kernels) == len(cases), (
        f"Expected {len(cases)} kernels each, got sb={len(sb_kernels)}, wr={len(wr_kernels)}"
    )
    return sb_kernels, wr_kernels


def main() -> None:
    sb_kernels, wr_kernels = run_rust_kernels(TEST_CASES)

    all_ok = True
    for (period, w0, radius), sb_k, wr_k in zip(
        TEST_CASES, sb_kernels, wr_kernels, strict=True
    ):
        py_k = cwt.build_kernel(period, w0, radius)
        if not (py_k.shape == sb_k.shape == wr_k.shape):
            print(
                f"[FAIL] period={period}, w0={w0}, radius={radius}: "
                f"shape mismatch py={py_k.shape} sb={sb_k.shape} wr={wr_k.shape}"
            )
            all_ok = False
            continue
        diff_sb = float(np.max(np.abs(py_k - sb_k)))
        diff_wr = float(np.max(np.abs(py_k - wr_k)))
        diff_rs = float(np.max(np.abs(sb_k - wr_k)))
        ok = diff_sb <= TOL and diff_wr <= TOL and diff_rs == 0.0
        status = "OK" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(
            f"[{status}] period={period:<4} w0={w0:<3} radius={radius!s:<4} "
            f"len={len(py_k):<4} py-sb={diff_sb:.3e} py-wr={diff_wr:.3e} sb-wr={diff_rs:.3e}"
        )

    if not all_ok:
        raise SystemExit(1)
    print(f"All {len(TEST_CASES)} wavelet parity checks passed (tol={TOL:.0e}).")


if __name__ == "__main__":
    main()
