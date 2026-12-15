# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure trained NES wavefunctions on independent chains in double precision."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_excited.mixture import FrozenBlock, Mixture, collect, uncertainty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ground", type=Path)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--batch", type=int, default=1536)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7820)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    mix = Mixture(
        FrozenBlock.load(args.block),
        FrozenBlock.load(args.ground) if args.ground else None,
    )
    settings = {k: v for k, v in vars(args).items() if isinstance(v, int)}
    stats, basis = collect(mix, **settings)
    estimates, fit_se, check_se = uncertainty(stats, multiplet=mix.multiplet)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.output,
        stats=stats,
        basis=basis,
        multiplet=mix.multiplet,
        estimates=estimates,
        fit_se=fit_se,
        check_se=check_se,
        seed=args.seed,
        groups=args.groups,
        draws=args.draws,
        batch=args.batch,
        warmup=args.warmup,
        steps=args.steps,
    )
    print("E0, gaps, length, velocity, residuals in rows")
    print("estimate, fit SE, validation SE, total SE")
    print(np.column_stack((estimates, fit_se, check_se, np.hypot(fit_se, check_se))))


if __name__ == "__main__":
    main()
