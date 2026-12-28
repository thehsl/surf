#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _benchmark import DEFAULT_BENCHMARK_CSV, plot_pr_and_runtime

AT_MODELS: tuple[tuple[str, str], ...] = (
    ("surf_chr5_self", "Surf (chr5)"),
    ("surf_no5_pred5", "Surf (no5)"),
    ("surf_all_pred5", "Surf (all)"),
    ("openspliceai", "OpenSpliceAI"),
    ("smsplice", "SMsplice"),
)


def plot_arabidopsis_benchmark(
    out_path: Path,
    csv_path: Path = DEFAULT_BENCHMARK_CSV,
) -> None:
    plot_pr_and_runtime(
        out_path,
        "arabidopsis",
        AT_MODELS,
        csv_path=csv_path,
        pr_lim=(0.55, 1.02),
        f1_lim=(0.65, 0.85),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=DEFAULT_BENCHMARK_CSV)
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/benchmark_arabidopsis.svg")
    )
    args = p.parse_args()
    plot_arabidopsis_benchmark(args.out, csv_path=args.csv)


if __name__ == "__main__":
    main()
