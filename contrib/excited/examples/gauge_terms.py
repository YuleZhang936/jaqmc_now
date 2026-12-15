# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolve the length and velocity discrepancy of a polar molecular block."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_excited.mixture import (
    FrozenBlock,
    Mixture,
    configurations,
    fitted_states,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground", type=Path)
    parser.add_argument("polar", type=Path)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    mix = Mixture(FrozenBlock.load(args.polar), FrozenBlock.load(args.ground))
    if mix.multiplet:
        parser.error("This diagnostic uses one molecular polarization")
    with np.load(args.evaluation, allow_pickle=False) as data:
        stats = data["stats"]
        basis = data["basis"]
        y = data["estimates"]
        settings = {
            k: int(data[k]) for k in ("seed", "batch", "draws", "warmup", "steps")
        }
    mid = len(stats) // 2
    v = fitted_states(stats[:mid].mean(0))
    v = v / np.sqrt(np.diag(v.T @ stats[mid:, 0].mean(0) @ v))
    gaps = y[1 : mix.size]
    energies = y[0] + np.r_[0.0, gaps]

    @jax.jit
    def terms(x: jax.Array, transform: jax.Array) -> jax.Array:
        psi, hpsi, grad = jax.vmap(mix.fields)(x)
        values = psi[:, 0] @ transform
        density = (values**2).sum(1, keepdims=True)
        states = values @ v
        residual = hpsi[:, 0] @ transform @ v - states * energies
        derivative = grad[:, 0, 2] @ transform @ v
        z = (x[:, :, 2] - mix.block.model.center[2]).sum(1, keepdims=True)
        bra = states[:, :1] / density
        ket = states[:, 1:]
        return jnp.stack(
            [
                jnp.mean(arr, axis=0)
                for arr in (
                    gaps * bra * z * ket,
                    bra * derivative[:, 1:],
                    bra * z * residual[:, 1:],
                    -residual[:, :1] * z * ket / density,
                )
            ]
        )

    batches = configurations(
        mix, first=mid, groups=len(stats) - mid, frozen_basis=basis, **settings
    )
    rows = (
        np.array([terms(x, b) for x, b in batches])
        .reshape(len(stats) - mid, settings["draws"], 4, -1)
        .mean(1)
    )
    scale = rows[:, 0].mean(0)
    length = 2 / 3 * scale**2 / gaps
    if not np.allclose(length, y[mix.size : 2 * mix.size - 1], rtol=1e-6, atol=1.0e-10):
        raise RuntimeError("Replayed transition differs from the original measurement")
    if np.any(np.abs(scale) < 1.0e-12):
        raise ValueError("Relative comparison requires nonzero transition moments")
    # [D,H] = total derivative. The residual terms involve action on each side.
    print("Rows give the gauge difference and the excited and ground terms")
    pieces = rows[:, 1:].copy()
    pieces[:, 0] -= rows[:, 0]
    print(pieces.mean(0) / scale)
    print("Conditional sampling SE with fixed vectors, gaps and scale")
    print(pieces.std(0, ddof=1) / np.sqrt(len(pieces)) / np.abs(scale))


if __name__ == "__main__":
    main()
