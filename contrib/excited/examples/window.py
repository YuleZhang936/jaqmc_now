# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Run a two-electron internal eigenvalue experiment with no reference data."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from jaqmc_contrib_excited.singlet import Hidden, solve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shift", type=float, required=True, help="Total energy in Ha")
    parser.add_argument("--charge", type=float, default=2)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[12, 13, 14])
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--radial", type=int, default=20)
    parser.add_argument("--order", type=int, default=30)
    parser.add_argument("--validation-order", type=int, default=36)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        start = perf_counter()
        hidden = Hidden.initialize(args.charge, args.width, seed, args.radial)
        result, ground, states = solve(
            hidden,
            args.shift,
            args.count,
            seed=seed,
            order=args.order,
            validation_order=args.validation_order,
        )
        elapsed = perf_counter() - start
        print(f"seed={seed} seconds={elapsed:.2f}", result, flush=True)
        np.savez(
            args.output / f"seed-{seed}.npz",
            allow_pickle=False,
            seed=seed,
            shift=args.shift,
            order=args.order,
            validation_order=args.validation_order,
            elapsed=elapsed,
            ground_weights=ground,
            state_weights=states,
            **asdict(hidden),
            **asdict(result),
        )


if __name__ == "__main__":
    main()
