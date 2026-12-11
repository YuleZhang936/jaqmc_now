# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the two stages on the enumerable 16-site periodic ring."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaqmc_contrib_lit.frequency import (
    band_loss,
    projected_space,
    rational_coefficients,
    simpson_grid,
)
from jaqmc_contrib_lit.frequency_run import measurements


def run(count: int, seeds: tuple[int, ...], steps: int) -> list[tuple]:
    shift = np.roll(np.eye(16), 1, axis=1)
    a = 0.9 * np.eye(16) - 0.055 * (shift + shift.T)
    source = np.eye(16)[:, :1]
    grid, q = simpson_grid(0.75, 1.05, 0.003)
    z = jnp.asarray(grid + 0.003j)

    hamiltonian = jnp.asarray(a)
    quadrature = jnp.asarray(q)

    def loss(p: tuple) -> jax.Array:
        w, g, poles = p
        b = jnp.column_stack((source, jnp.tanh(w)))
        return band_loss(g, poles, b, hamiltonian @ b, z, quadrature)

    rates = (0.01, 0.01, 0.001)
    opts = [
        optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.001)) for lr in rates
    ]

    def evolve(p: tuple) -> tuple:
        states = tuple(o.init(x) for o, x in zip(opts, p, strict=True))

        def step(i: int, carry: tuple) -> tuple:
            params, states = carry
            grads = jax.grad(loss)(params)
            updates, states = zip(
                *(
                    o.update(d, s, x)
                    for o, d, s, x in zip(opts, grads, states, params, strict=True)
                ),
                strict=True,
            )
            return optax.apply_updates(params, updates), states

        return jax.lax.fori_loop(0, steps, step, (p, states))[0]

    evolve = jax.jit(evolve)
    full = np.linspace(0.75, 1.05, 1201) + 0.003j
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p = (
            rng.normal(0, 0.2, (16, count)),
            rng.normal(0, 1e-3 / np.sqrt(32), (count + 1, 32, 1)),
            np.linspace(0.75, 1.05, 32),
        )
        w, g, poles = evolve(p)
        b = np.column_stack((source, np.tanh(w)))
        model = projected_space(b, a @ b, source[:, 0], 1, 1e-10)
        c = model.vectors @ model.amplitudes(full)
        y, rg, _ = measurements(b, a @ b, source[:, 0], c, full)
        _, rt, _ = measurements(
            b,
            a @ b,
            source[:, 0],
            np.asarray(rational_coefficients(g, poles, jnp.asarray(full))),
            full,
        )
        # The reference is evaluated only after training and refitting.
        ref = (
            abs(
                np.linalg.solve(
                    a - full[:, None, None] * np.eye(16),
                    np.broadcast_to(source, (len(full), 16, 1)),
                )
            )
            ** 2
        ).sum(1)
        rows.append(
            (
                count,
                seed,
                float(loss((w, g, poles))),
                float(rt.max()),
                float(rg.max()),
                float(abs(y / ref - 1).max()),
            )
        )
        print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    with jax.enable_x64(), args.output.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "functions",
                "seed",
                "band_loss",
                "rational_max_residual",
                "galerkin_max_residual",
                "max_relative_spectrum_error",
            )
        )
        for count in (4, 8):
            writer.writerows(run(count, (38, 39, 40, 41, 42), args.steps))
            f.flush()
