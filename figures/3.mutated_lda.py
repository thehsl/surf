#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import haar
from _plot import SPECIES_4, plot_4class_lda


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure3/lda_ss_shuffled.svg")
    )
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "-w", "--sizes", default=",".join(map(str, haar.DEFAULT_WAVELET_SIZES))
    )
    p.add_argument(
        "-m", "--mapping", choices=("ortho", "MK", "WS", "RY"), default="ortho"
    )
    args = p.parse_args()
    plot_4class_lda(
        SPECIES_4,
        args.out,
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
        sizes=haar.parse_sizes(args.sizes),
        mapping=haar.normalize_mapping(args.mapping),
        shuffle_introns=True,
    )


if __name__ == "__main__":
    main()
