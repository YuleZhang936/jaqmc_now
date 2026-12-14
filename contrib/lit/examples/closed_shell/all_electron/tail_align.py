# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Align two ionic wavefunctions before taking their small signed difference."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.sampling import batched
from tail_ion import fields


def align(tag: str, source: Path, fit: Path, output: Path) -> None:
    """Match normalization on the original ion fit stream and check a separate one."""
    start = perf_counter()
    with (
        np.load(source / "0.npz") as sample,
        np.load(fit) as new,
        np.load(DATA / f"{tag}_scatter_fit.npz") as old,
        np.load(DATA / f"{tag}_scatter_held.npz") as held,
    ):
        for key in ("tag", "seed", "zero"):
            np.testing.assert_equal(old[key], new[key])
            np.testing.assert_equal(old[key], sample[key])
        np.testing.assert_equal(old["tag"], tag)
        seed = int(old["seed"])
        net = CoulombHamiltonian(
            tuple(sample["spins"]),
            jnp.asarray(sample["atoms"]),
            jnp.asarray(sample["charges"]),
            float(new["zero"]),
        )
        i, j = old["choice"]
        np.testing.assert_equal(old["params"][i], new["params"])
        coeff = old["coeff"][i, :, j]
        core = coeff[:3]
        ion = fields(net, new["params"], int(new["degree"]))
        choice = int(new["choice"])
        c = new["coeff"][:, choice]
        both = jnp.asarray(
            np.column_stack((np.pad(coeff[3:], (0, len(c) - len(coeff) + 3)), c))
        )
        hashes = np.r_[old["digests"][:8], held["digests"]]
        expected = held["moments"][:, i, :3, j]
        np.testing.assert_equal(len(set(np.r_[hashes, new["digests"]])), 36)

    @jax.jit
    @jax.vmap
    def evaluate(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        u, w = ion(x)
        return u @ both, w @ both

    moments = []
    for idx, num in enumerate((*range(8), *range(12, 20))):
        with np.load(source / f"{num}.npz") as sample:
            x = sample["x"]
            np.testing.assert_equal(
                hashes[idx], hashlib.sha256(x.tobytes()).hexdigest()
            )
            v, h = batched(evaluate, x, 1024)
            v[:, 0] += sample["v"] @ core
            h[:, 0] += sample["w"] @ core
            weight = sample["weight"][:, None]
            v *= weight
            h *= weight
            moments.append(np.stack((v.T @ v, v.T @ h, h.T @ h)))
    grams = np.stack(moments)
    np.testing.assert_allclose(grams[8:, :, 0, 0], expected, rtol=2e-7, atol=1e-8)
    s = grams[:8, 0].mean(0)
    scale = s[0, 1] / s[1, 1]
    ss, _, k = grams[8:].mean(0)
    print(
        tag,
        scale,
        np.sqrt(k.diagonal() / ss.diagonal()),
        perf_counter() - start,
        flush=True,
    )
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        choice=choice,
        digests=hashes,
        grams=grams,
        scale=scale,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("source", "fit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        align(args.tag, args.source, args.fit, args.output)
