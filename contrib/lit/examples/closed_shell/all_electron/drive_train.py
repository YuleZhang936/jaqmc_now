# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Learn shared nonlinear pair functions from the previous response residual."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.driven_layer import train
from jaqmc_contrib_lit.exchange import initialize
from jaqmc_contrib_lit.network import CoulombHamiltonian


def run(tag: str, folder: Path, output: Path) -> None:
    """Optimize against a grid of full residuals with two resonant shifts emphasized."""
    start = perf_counter()
    with np.load(folder / "parent.npz") as d:
        np.testing.assert_equal(d["tag"], tag)
        np.testing.assert_equal(d["stream"], 631)
        seed = int(d["seed"])
        z = d["z"]
        grid = np.arange(0, len(z), 2)
        above = grid[z.real[grid] >= d["threshold"]]
        poles = grid[abs(z.real[grid, None] - d["energy"]).argmin(0)]
        indices = np.r_[
            poles,
            grid[np.linspace(0, len(grid) - 1, 8, dtype=int)],
            above[np.linspace(0, len(above) - 1, 8, dtype=int)],
        ]
        importance = np.r_[8, 8, np.ones(16)]
        c = d["c"][:, indices]
        hashes = d["digests"]
    rows = []
    for i, digest in enumerate(hashes):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(d["digest"], digest)
            v = d["v"]
            r = d["w"] @ c - z[indices] * (v @ c) - v[:, :1]
            rows.append((d["x"], d["weight"], r))
            charges = d["charges"]
            net = CoulombHamiltonian(
                tuple(d["spins"]),
                jnp.asarray(d["atoms"]),
                jnp.asarray(charges),
                float(d["zero"]),
            )
    x, weight, residual = (np.concatenate(a) for a in zip(*rows, strict=True))
    sq = abs(residual) ** 2
    density = (sq / sq.sum(0)) @ (importance / importance.sum())
    prob = 0.5 * (density + 1 / len(density))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(653,)))
    idx = rng.choice(len(prob), size=6144, p=prob)
    adjust = 1 / np.sqrt(prob[idx] * len(idx))
    units = initialize(charges, seed + 659, 32 if len(charges) == 1 else 20)
    initial = np.pad(units, ((0, 4 * len(charges) + 6), (0, 0)))
    print(tag, len(x), len(np.unique(idx)), perf_counter() - start, flush=True)
    trained, history = train(
        net,
        2,
        initial,
        x[idx],
        weight[idx] * adjust,
        residual[idx] * adjust[:, None],
        z[indices],
        importance,
        penalty=0.25,
        steps=160,
    )
    np.testing.assert_(np.isfinite(history).all() and history[-1] < history[0])
    print(tag, len(history), history[[0, -1]], perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=net.shift,
        initial=initial,
        trained=trained,
        history=history,
        digests=hashes,
        indices=indices,
        importance=importance,
        idx=idx,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        run(args.tag, args.input, args.output)
