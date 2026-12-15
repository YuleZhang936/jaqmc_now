# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check the frozen two-electron NES eigenvectors on independent atomic grids."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_excited.mixture import (
    FrozenBlock,
    Mixture,
    atomic_integrals,
    observables,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground", type=Path)
    parser.add_argument("polar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--orders", type=int, nargs=2, default=[24, 30])
    args = parser.parse_args()
    if args.orders[0] >= args.orders[1]:
        parser.error("Validation requires a finer grid")
    jax.config.update("jax_enable_x64", True)
    mix = Mixture(FrozenBlock.load(args.polar), FrozenBlock.load(args.ground))
    fit, validation = atomic_integrals(mix, tuple(args.orders))
    estimates = observables(fit, validation, multiplet=True)
    drift = estimates - observables(fit, fit, multiplet=True)
    print("E0, gaps, length, velocity, residuals in rows")
    print("estimate and change on refinement")
    print(np.column_stack((estimates, drift)))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        args.output,
        fit=fit,
        validation=validation,
        orders=args.orders,
        estimates=estimates,
        drift=drift,
    )


if __name__ == "__main__":
    main()
