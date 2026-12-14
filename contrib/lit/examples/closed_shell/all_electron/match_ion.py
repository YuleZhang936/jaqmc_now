# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compute a direct open channel by integrating the learned ionic density."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.channel_matching import separated_channel
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import environments


def integrate(tag: str, folder: Path, output: Path) -> None:
    """Evaluate density multipoles on the old training draws without neutral samples."""
    start = perf_counter()
    with (
        np.load(folder / "0.npz") as sample,
        np.load(DATA / f"{tag}_scatter_fit.npz") as fit,
        np.load(DATA / f"{tag}.npz") as parent,
        np.load(DATA / f"{tag}_scatter.npz") as base,
    ):
        seed = int(base["seed"])
        np.testing.assert_equal(fit["seed"], seed)
        np.testing.assert_equal(fit["choice"], base["ion"])
        j, k = fit["choice"]
        w = jnp.asarray(fit["params"][j])
        c = fit["coeff"][j, :, k]
        neural = jnp.asarray(c[3:])
        charges = sample["charges"]
        atoms = sample["atoms"]
        ion = CoulombHamiltonian(
            tuple(sample["spins"]),
            jnp.asarray(atoms),
            jnp.asarray(charges),
            float(fit["zero"]),
        )
        norm, shift = fit["moments"][:, j, :2, k].mean(0)
        energy = ion.shift - float(base["zero"]) + shift / norm
        hashes = fit["digests"][:8]
        cutoff = 1.55 * float(parent["ion_radius"])
    features = environments(ion)

    def value(x: jax.Array) -> jax.Array:
        log, h, factor = features(x)
        return (factor.T @ jnp.exp(log[:, None] + h @ w)).ravel() @ neural

    evaluate = jax.jit(jax.vmap(value))
    draws = []
    squares = []
    for i, digest in enumerate(hashes):
        with np.load(folder / f"{i}.npz") as sample:
            x = sample["x"]
            np.testing.assert_equal(hashlib.sha256(x.tobytes()).hexdigest(), digest)
            np.testing.assert_equal(sample["stream"], 593)
            u = np.concatenate([np.asarray(evaluate(a)) for a in np.split(x, 16)])
            draws.append(x)
            squares.append(((u + sample["v"] @ c[:3]) * sample["weight"]) ** 2)
    sites = np.vstack((atoms, np.vstack(draws).reshape(-1, 3))) - np.average(
        atoms, axis=0, weights=charges
    )
    prob = np.concatenate(squares)
    weights = np.r_[-charges, np.repeat(prob / prob.sum(), ion.ne)]
    np.testing.assert_allclose(weights.sum(), ion.ne - charges.sum(), atol=1e-10)
    # Each removal contributes one direct product with the same spectator norm.
    scale = (ion.ne + 1) * norm
    channel = scale * separated_channel(
        sites,
        weights,
        energy,
        maximum=1 if len(atoms) == 1 else 3,
        count=128,
        cutoff=cutoff,
        gate=8.0,
        exterior=23.0,
    )
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        digests=hashes,
        energy=energy,
        scale=scale,
        channel=channel,
        seconds=perf_counter() - start,
    )
    print(tag, energy, scale, channel.shape, perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        integrate(args.tag, args.input, args.output)
