#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from _plot import SPECIES_4, add_wavelet_args, plot_4class_lda, spec_from_args


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", type=Path, default=Path("plots/lda_ss_shuffled.svg"))
    p.add_argument("--fit-samples", type=int, default=2000)
    p.add_argument("--eval-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    add_wavelet_args(p)
    args = p.parse_args()
    plot_4class_lda(
        SPECIES_4[:3],
        args.out,
        fit_samples=args.fit_samples,
        eval_samples=args.eval_samples,
        seed=args.seed,
        spec=spec_from_args(args),
        shuffle_introns=True,
    )


if __name__ == "__main__":
    main()
