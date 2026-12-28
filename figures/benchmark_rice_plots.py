#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _benchmark import DEFAULT_BENCHMARK_CSV, plot_pr_and_runtime

RICE_MODELS: tuple[tuple[str, str], ...] = (
    ("surf_chr12_self", "Surf (chr12)"),
    ("surf_no12_pred12", "Surf (no12)"),
    ("surf_all_pred12", "Surf (all)"),
    ("openspliceai", "OpenSpliceAI"),
    ("smsplice", "SMsplice"),
)


def plot_rice_benchmark(
    out_path: Path,
    csv_path: Path = DEFAULT_BENCHMARK_CSV,
) -> None:
    plot_pr_and_runtime(
        out_path,
        "rice",
        RICE_MODELS,
        csv_path=csv_path,
        pr_lim=(0.25, 1.02),
        f1_lim=(0.35, 0.70),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=DEFAULT_BENCHMARK_CSV)
    p.add_argument("-o", "--out", type=Path, default=Path("plots/benchmark_rice.svg"))
    args = p.parse_args()
    plot_rice_benchmark(args.out, csv_path=args.csv)


if __name__ == "__main__":
    main()
