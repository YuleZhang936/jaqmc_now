# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Integrate signed units, contact slopes and shape derivatives in a common metric."""

import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.exchange import action, environments
from jaqmc_contrib_lit.network import CoulombHamiltonian
from partition_solve import unpack


def evaluator(
    folder: Path, weights: np.ndarray
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Return all signed tangent fields and actions on a batch."""
    with np.load(folder / "0.npz") as d:
        net = CoulombHamiltonian(
            tuple(d["spins"]),
            jnp.asarray(d["atoms"]),
            jnp.asarray(d["charges"]),
            float(d["zero"]),
        )
    env = environments(net, 2, learn_slopes=True)
    param = jnp.asarray(weights)
    return jax.jit(jax.vmap(lambda x: action(net, env, x, param)))


def measure(tag: str, folder: Path, trained: Path, output: Path) -> None:
    """Measure paired readout alternatives with exactly the same parent rows."""
    start = perf_counter()
    with np.load(trained) as fit, np.load(folder / "parent.npz") as base:
        for key in ("tag", "seed", "digests"):
            np.testing.assert_equal(fit[key], base[key])
        np.testing.assert_equal(fit["tag"], tag)
        hashes = fit["digests"]
        width = len(base["c"])
        choices = {key: fit[key] for key in ("trained", "initial")}
        seed = int(fit["seed"])
    output.mkdir(parents=True, exist_ok=True)
    for label, weights in choices.items():
        batch = evaluator(folder, weights)
        for i, digest in enumerate(hashes):
            with np.load(folder / f"{i}.npz") as d:
                np.testing.assert_equal(d["digest"], digest)
                np.testing.assert_equal(d["stream"], 631)
                x, weight, v, w = d["x"], d["weight"], d["v"], d["w"]
            for j in range(0, len(x), 1024):
                sl = slice(j, j + 1024)
                q, h = batch(jnp.asarray(x[sl]))
                u = weight[sl, None]
                block = np.column_stack(
                    (v[sl], u * np.asarray(q), w[sl], u * np.asarray(h))
                )
                if i == 0 and j == 0:
                    total = np.zeros((block.shape[1],) * 2)
                total += block.T @ block
            print(tag, label, i, total.shape, perf_counter() - start, flush=True)
        grams = unpack(total)
        np.testing.assert_(np.isfinite(grams).all())
        np.savez(
            output / f"{label}.npz",
            tag=tag,
            seed=seed,
            digests=hashes,
            width=width,
            grams=grams / grams[0, 1, 1],
            weights=weights,
            seconds=perf_counter() - start,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("input", "trained", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.input, args.trained, args.output)
