# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Optimize nonlinear ionic exponents with an analytic readout at every step."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import initialize, train


def run(tag: str, folder: Path, output: Path) -> None:
    """Learn the nonlinear units on a subset of four ionic training groups."""
    start = perf_counter()
    rows = []
    hashes = []
    for i in range(4):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["stream"], 593)
            hashes.append(str(d["digest"]))
            rows.append((d["x"][:2048], d["weight"][:2048], d["v"][:2048, 0]))
            seed = int(d["seed"])
            charges = d["charges"]
            net = CoulombHamiltonian(
                tuple(d["spins"]),
                jnp.asarray(d["atoms"]),
                jnp.asarray(charges),
                float(d["zero"]),
            )
    width = 64 if len(charges) == 1 else 48
    weights = initialize(charges, seed + 587, width)
    x, weight, target = (np.concatenate(a) for a in zip(*rows, strict=True))
    learned, history = train(net, weights, x, weight, target, steps=200)
    print(tag, history.shape, history[[0, -1]], perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=net.shift,
        initial=weights,
        trained=learned,
        history=history,
        digests=hashes,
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
