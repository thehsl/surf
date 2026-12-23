#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _plot import SPECIES_4, plot_4class_lda


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o", "--out", type=Path, default=Path("plots/figure3/lda_ss_single_base.svg")
    )
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--extra-half-width", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    plot_4class_lda(
        SPECIES_4,
        args.out,
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
        extra_half_width=args.extra_half_width,
    )


if __name__ == "__main__":
    main()
