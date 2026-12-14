# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check frozen ion coefficients when multiple electrons can be diffuse."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from ion_modes import ion_basis
from jaqmc_contrib_lit.ion_contacts import sample_ion
from jaqmc_contrib_lit.sampling import batched
from tail_ion import fields


def stress(tag: str, fit: Path, output: Path) -> None:
    """Measure the action with an independent, more diffuse contact mixture."""
    start = perf_counter()
    net, _, seed = ion_basis(tag)
    with np.load(fit) as d:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["tag"], tag)
        evaluate = fields(net, d["params"], int(d["degree"]))
        coeff = jnp.asarray(d["coeff"])
        choice = int(d["choice"])
        previous = d["digests"]

    @jax.jit
    @jax.vmap
    def measured(y: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, h = evaluate(y)
        return v @ coeff, h @ coeff

    hashes = []
    data = []
    splits = []
    for i in range(8):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(719, i)))
        x, logq = sample_ion(net, rng, 16384, diffuse=0.25)
        hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
        v, h = batched(measured, x, 1024)
        weights = np.exp(-0.5 * logq[:, None]) / np.sqrt(len(x))
        v *= weights
        h *= weights
        data.append(np.stack(((v * v).sum(0), (v * h).sum(0), (h * h).sum(0))))
        core = np.asarray(net.atoms)[np.asarray(net.charges).argmax()]
        second = np.sort(np.linalg.norm(x - core, axis=2), axis=1)[:, -2]
        frac = h[:, choice] ** 2
        splits.append([frac[second > 2].sum(), np.sort(frac)[-10:].sum()])
    np.testing.assert_equal(len(set(np.r_[hashes, previous])), len(previous) + 8)
    s, _, k = np.mean(data, axis=0)
    print(tag, choice, np.sqrt(k / s), perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        choice=choice,
        digests=hashes,
        moments=data,
        splits=splits,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        stress(args.tag, args.fit, args.output)
