# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Integrate a stored NES ensemble on independently scrambled Sobol grids."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_excited.checkpoint import Ensemble
from jaqmc_contrib_excited.subspace import diagonalize, measure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--power", type=int, default=18)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7612)
    args = parser.parse_args()
    if args.groups < 3 or args.batch < 1 or 2**args.power % args.batch:
        parser.error("Need >= 3 groups with batch dividing the sample count")
    jax.config.update("jax_enable_x64", True)
    net = Ensemble(args.checkpoint)
    integrate = net.integrator()
    print(args.checkpoint, net.count, net.penalty, jax.devices())
    matrices = []
    names = ("overlap", "hamiltonian", "action_norm", "dipole", "gradient")
    for seed in range(args.seed, args.seed + args.groups):
        coords, density = net.samples(args.power, seed)
        batches = []
        for start in range(0, len(coords), args.batch):
            batch = slice(start, start + args.batch)
            batches.append(jax.device_get(integrate(coords[batch], density[batch])))
        fields = [np.sum(b, axis=0) / len(coords) for b in zip(*batches, strict=True)]
        if not all(np.isfinite(f).all() for f in fields):
            raise FloatingPointError(f"Nonfinite fields for seed {seed}")
        matrices.append(fields)
        print(seed, diagonalize(*fields[:2]).energies)
    data = {
        k: np.stack(v) for k, v in zip(names, zip(*matrices, strict=True), strict=True)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        allow_pickle=False,
        **data,
        seed=args.seed,
        power=args.power,
        checkpoint=str(args.checkpoint),
        spin_penalty=net.penalty,
    )
    split = args.groups // 2
    fit = diagonalize(*(data[k][:split].mean(0) for k in names[:2]))
    validation = measure(fit.vectors, *(v[split:].mean(0) for v in data.values()))
    print("Fit", fit.energies)
    print("Validation", validation)
    print("Gaps", validation.energies[1:] - validation.energies[0])


if __name__ == "__main__":
    main()
