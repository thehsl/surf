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

TEST_HALF_WIDTHS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
TOL = 1e-14


def run_rust_kernels(
    half_widths: tuple[int, ...],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    surfboard_path = (ROOT / "surfboard").resolve()
    waveread_path = (ROOT / "waveread").resolve()
    hw_code = ", ".join(f"{h}usize" for h in half_widths)

    main_rs = f"""\
fn dump(tag: &str, idx: usize, k: &[surfboard::cwt::Complex64]) {{
    println!("{{tag}} {{idx}} {{}}", k.len());
    for c in k {{
        println!("{{:.17e}} {{:.17e}}", c.re, c.im);
    }}
}}

fn main() {{
    let half_widths: &[usize] = &[{hw_code}];
    for (idx, &hw) in half_widths.iter().enumerate() {{
        let sb_psi = surfboard::cwt::build_haar_dwt_wavelet(hw);
        let sb_phi = surfboard::cwt::build_haar_dwt_scaling(hw);
        let wr_psi = waveread::cwt_engine::build_haar_kernel((2 * hw) as f64, None);
        dump("SB_PSI", idx, &sb_psi);
        dump("SB_PHI", idx, &sb_phi);
        dump("WR_PSI", idx, &wr_psi);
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

    sb_psi: list[np.ndarray] = []
    sb_phi: list[np.ndarray] = []
    wr_psi: list[np.ndarray] = []
    lines = iter(result.stdout.splitlines())
    for line in lines:
        if line.startswith(("SB_PSI ", "SB_PHI ", "WR_PSI ")):
            tag, _, length_str = line.split()
            length = int(length_str)
            arr = np.empty(length, dtype=np.complex128)
            for i in range(length):
                re_s, im_s = next(lines).split()
                arr[i] = complex(float(re_s), float(im_s))
            if tag == "SB_PSI":
                sb_psi.append(arr)
            elif tag == "SB_PHI":
                sb_phi.append(arr)
            else:
                wr_psi.append(arr)
    return sb_psi, sb_phi, wr_psi


def main() -> None:
    sb_psi_list, sb_phi_list, wr_psi_list = run_rust_kernels(TEST_HALF_WIDTHS)

    all_ok = True
    for hw, sb_psi, sb_phi, wr_psi in zip(
        TEST_HALF_WIDTHS, sb_psi_list, sb_phi_list, wr_psi_list, strict=True
    ):
        py_psi = cwt.build_haar_dwt_wavelet(hw)
        py_phi = cwt.build_haar_dwt_scaling(hw)
        diff_psi = float(np.max(np.abs(py_psi - sb_psi[::-1])))
        diff_phi = float(np.max(np.abs(py_phi - sb_phi[::-1])))
        diff_wr = float(np.max(np.abs(sb_psi - wr_psi)))
        ok = diff_psi <= TOL and diff_phi <= TOL and diff_wr == 0.0
        if not ok:
            all_ok = False
        status = "OK" if ok else "FAIL"
        print(
            f"[{status}] hw={hw:<3} len={len(py_psi):<3} "
            f"psi={diff_psi:.3e} phi={diff_phi:.3e} sb-wr={diff_wr:.3e}"
        )

    if not all_ok:
        raise SystemExit(1)
    print(f"All {len(TEST_HALF_WIDTHS)} Haar DWT parity checks passed (tol={TOL:.0e}).")


if __name__ == "__main__":
    main()
