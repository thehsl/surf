#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _benchmark import DEFAULT_BENCHMARK_CSV, plot_pr_and_runtime

HUMAN_MODELS: tuple[tuple[str, str], ...] = (
    ("surf_chr21_self", "Surf (chr21)"),
    ("surf_no21_pred21", "Surf (no21)"),
    ("surf_all_pred21", "Surf (all)"),
    ("alphagenome1", "AlphaG 1"),
    ("alphagenome2", "AlphaG 2"),
    ("spliceai1", "SpliceAI 1"),
    ("spliceai2", "SpliceAI 2"),
    ("smsplice", "SMsplice"),
)


def plot_human_benchmark(
    out_path: Path,
    csv_path: Path = DEFAULT_BENCHMARK_CSV,
) -> None:
    plot_pr_and_runtime(
        out_path, "human", HUMAN_MODELS, csv_path=csv_path, legend_cols=4
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=DEFAULT_BENCHMARK_CSV)
    p.add_argument("-o", "--out", type=Path, default=Path("plots/benchmark_human.svg"))
    args = p.parse_args()
    plot_human_benchmark(args.out, csv_path=args.csv)


if __name__ == "__main__":
    main()
