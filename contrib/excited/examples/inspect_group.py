# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay a validation group to localize contributions to a physical residual."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_excited.mixture import (
    FrozenBlock,
    Mixture,
    configurations,
    fitted_states,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--ground", type=Path)
    parser.add_argument("--root", type=int, required=True, help="Ground is 0")
    parser.add_argument(
        "--group", type=int, required=True, help="One-based group number"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    mix = Mixture(
        FrozenBlock.load(args.block),
        FrozenBlock.load(args.ground) if args.ground else None,
    )
    with np.load(args.evaluation, allow_pickle=False) as data:
        stats = data["stats"]
        basis = data["basis"]
        estimates = data["estimates"]
        settings = {
            key: int(data[key]) for key in ("seed", "batch", "draws", "warmup", "steps")
        }
    mid = len(stats) // 2
    if not mid < args.group <= len(stats) or not 0 <= args.root < mix.size:
        parser.error("Choose a validation group and an available state")
    vector = fitted_states(stats[:mid].mean(0))[:, args.root]
    energy = estimates[0] + (estimates[args.root] if args.root else 0.0)
    s, h, h2 = stats[args.group - 1, :3]
    expected = vector @ (h2 - 2 * energy * h + energy**2 * s) @ vector

    @jax.jit
    def squared(x: jax.Array, transform: jax.Array) -> jax.Array:
        psi, hpsi, _ = jax.vmap(mix.fields)(x)
        psi, hpsi = psi @ transform, hpsi @ transform
        residual = (hpsi - energy * psi) @ vector
        return (residual**2).sum(1) / (psi**2).sum((1, 2))

    batches = configurations(
        mix, first=args.group - 1, groups=1, frozen_basis=basis, **settings
    )
    scores = []
    worst = -1.0
    for draw, (x, transform) in enumerate(batches):
        row = np.asarray(squared(x, transform))
        scores.append(row)
        idx = int(np.argmax(row))
        if row[idx] > worst:
            worst = row[idx]
            maximum = (draw, idx)
            point = np.asarray(x[idx])
    weights = np.stack(scores)
    if not np.isclose(weights.mean(), expected, rtol=1e-6, atol=1.0e-10):
        raise RuntimeError("Replay mismatch. Check the model, precision and hardware.")
    i, k = np.triu_indices(len(point), 1)
    distance = np.linalg.norm(point[i] - point[k], axis=-1)
    closest = distance.argmin()
    print("Largest contribution at zero-based (draw, walker)", maximum)
    print("Fraction of group squared residual", worst / weights.sum())
    print(
        "Closest pair and distance in bohr", i[closest], k[closest], distance[closest]
    )
    print("Electron positions in bohr", point)


if __name__ == "__main__":
    main()
