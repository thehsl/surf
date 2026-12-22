#!/usr/bin/env python3

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "figures"))

import haar

TEST_HALF_WIDTHS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
TEST_SEQ = "ATGGCCGAATTCCGTACGTAACGTNNTTGGCCAAGTACGTACGTACGTTTAGGCTAACCGGTT" * 3
TOL = 1e-14
SCALOGRAM_TOL = 1e-5


def run_rust_parity(
    half_widths: tuple[int, ...],
    seq: str,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    dict[str, np.ndarray],
]:
    surfboard_path = (ROOT / "surfboard").resolve()
    waveread_path = (ROOT / "waveread").resolve()
    hw_code = ", ".join(f"{h}usize" for h in half_widths)

    main_rs = f"""\
use surfboard::haar::{{
    Complex64, HaarComponent, HaarMode, MAPPINGS, build_haar_dwt_approx, build_haar_dwt_detail,
    haar_dwt_scalogram,
}};
use surfboard::seq::LUT;
use waveread::haar_engine::{{
    HaarParams, HaarStrand, MappingMode, ValueMode, build_haar_kernel, compute_haar_grid,
}};

fn dump_complex(tag: &str, idx: usize, k: &[Complex64]) {{
    println!("{{tag}} {{idx}} {{}}", k.len());
    for c in k {{
        println!("{{:.17e}} {{:.17e}}", c.re, c.im);
    }}
}}

fn dump_f32(tag: &str, vals: &[f32]) {{
    println!("{{tag}} {{}}", vals.len());
    for &v in vals {{
        if v.is_nan() {{
            println!("nan");
        }} else {{
            println!("{{:.9e}}", v);
        }}
    }}
}}

fn main() {{
    let half_widths: &[usize] = &[{hw_code}];
    for (idx, &hw) in half_widths.iter().enumerate() {{
        let sb_psi = build_haar_dwt_detail(hw);
        let sb_phi = build_haar_dwt_approx(hw);
        let wr_psi = build_haar_kernel(hw, HaarComponent::Detail);
        let wr_phi = build_haar_kernel(hw, HaarComponent::Approx);
        dump_complex("SB_PSI", idx, &sb_psi);
        dump_complex("SB_PHI", idx, &sb_phi);
        dump_complex("WR_PSI", idx, &wr_psi);
        dump_complex("WR_PHI", idx, &wr_phi);
    }}

    let seq_bytes = b"{seq}";
    let codes: Vec<u8> = seq_bytes.iter().map(|&b| LUT[b as usize]).collect();
    let n = codes.len();
    let sig: Vec<Complex64> = codes.iter().map(|&c| MAPPINGS[c as usize][0]).collect();

    let cases = [
        ("detail_energy", HaarComponent::Detail, HaarMode::Energy, ValueMode::Energy),
        ("approx_energy", HaarComponent::Approx, HaarMode::Energy, ValueMode::Energy),
        ("detail_phase", HaarComponent::Detail, HaarMode::Phase, ValueMode::Phase),
        ("approx_phase", HaarComponent::Approx, HaarMode::Phase, ValueMode::Phase),
    ];

    for (name, comp, mode, vmode) in cases {{
        let sb = haar_dwt_scalogram(&sig, half_widths, comp, mode);
        dump_f32(&format!("SB_SC_{{name}}"), &sb);

        let params = HaarParams {{
            levels: half_widths.len(),
            component: comp,
            mapping: MappingMode::Canonical(0),
            value_mode: vmode,
            strand: HaarStrand::Forward,
            ..HaarParams::default()
        }};
        let wr = compute_haar_grid(&codes, 1.0, (n + 1) as f64, n, &params, false, None).unwrap();
        let mut wr_t = vec![0.0f32; n * half_widths.len()];
        for lvl in 0..half_widths.len() {{
            for pos in 0..n {{
                wr_t[pos * half_widths.len() + lvl] = wr.values[lvl * n + pos];
            }}
        }}
        dump_f32(&format!("WR_SC_{{name}}"), &wr_t);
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
    wr_phi: list[np.ndarray] = []
    scalograms: dict[str, np.ndarray] = {}
    lines = iter(result.stdout.splitlines())
    for line in lines:
        if line.startswith(("SB_PSI ", "SB_PHI ", "WR_PSI ", "WR_PHI ")):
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
            elif tag == "WR_PSI":
                wr_psi.append(arr)
            else:
                wr_phi.append(arr)
        elif line.startswith(("SB_SC_", "WR_SC_")):
            tag, length_str = line.split()
            length = int(length_str)
            arr = np.empty(length, dtype=np.float32)
            for i in range(length):
                tok = next(lines)
                arr[i] = np.nan if tok == "nan" else np.float32(float(tok))
            scalograms[tag] = arr.reshape(len(seq), len(half_widths))
    return sb_psi, sb_phi, wr_psi, wr_phi, scalograms


def max_diff_nan_aware(a: np.ndarray, b: np.ndarray) -> float:
    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    if not np.array_equal(nan_a, nan_b):
        return float("inf")
    valid = ~nan_a
    if not np.any(valid):
        return 0.0
    return float(np.max(np.abs(a[valid] - b[valid])))


def main() -> None:
    sb_psi_list, sb_phi_list, wr_psi_list, wr_phi_list, scalograms = run_rust_parity(
        TEST_HALF_WIDTHS, TEST_SEQ
    )

    all_ok = True
    for hw, sb_psi, sb_phi, wr_psi, wr_phi in zip(
        TEST_HALF_WIDTHS,
        sb_psi_list,
        sb_phi_list,
        wr_psi_list,
        wr_phi_list,
        strict=True,
    ):
        py_psi = haar.build_haar_dwt_detail(hw)
        py_phi = haar.build_haar_dwt_approx(hw)
        diff_psi = float(np.max(np.abs(py_psi - sb_psi)))
        diff_phi = float(np.max(np.abs(py_phi - sb_phi)))
        diff_wr_psi = float(np.max(np.abs(sb_psi - wr_psi)))
        diff_wr_phi = float(np.max(np.abs(sb_phi - wr_phi)))
        ok = (
            diff_psi <= TOL
            and diff_phi <= TOL
            and diff_wr_psi == 0.0
            and diff_wr_phi == 0.0
        )
        if not ok:
            all_ok = False
        status = "OK" if ok else "FAIL"
        print(
            f"[{status}] hw={hw:<3} len={len(py_psi):<3} "
            f"psi={diff_psi:.3e} phi={diff_phi:.3e} wr-psi={diff_wr_psi:.3e} wr-phi={diff_wr_phi:.3e}"
        )

    codes = haar.LUT[np.frombuffer(TEST_SEQ.encode("ascii"), dtype=np.uint8)]
    sig = haar.MAPPINGS[codes, 0]
    for name, comp, mode in [
        ("detail_energy", "detail", "energy"),
        ("approx_energy", "approx", "energy"),
        ("detail_phase", "detail", "phase"),
        ("approx_phase", "approx", "phase"),
    ]:
        py_sc = haar.haar_dwt_scalogram(
            sig, half_widths=TEST_HALF_WIDTHS, component=comp, mode=mode
        )
        sb_diff = max_diff_nan_aware(py_sc, scalograms[f"SB_SC_{name}"])
        wr_diff = max_diff_nan_aware(py_sc, scalograms[f"WR_SC_{name}"])
        ok = sb_diff <= SCALOGRAM_TOL and wr_diff <= SCALOGRAM_TOL
        if not ok:
            all_ok = False
        status = "OK" if ok else "FAIL"
        print(
            f"[{status}] scalogram={name:<14} sb-py={sb_diff:.3e} wr-py={wr_diff:.3e}"
        )

    if not all_ok:
        raise SystemExit(1)
    print(
        f"All {len(TEST_HALF_WIDTHS)} kernel + 4 scalogram Haar DWT parity checks passed."
    )


if __name__ == "__main__":
    main()
