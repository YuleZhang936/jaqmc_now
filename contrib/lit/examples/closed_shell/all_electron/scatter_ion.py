# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Cache the old open ion and shifted action for a separate training experiment."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from ion_modes import ion_basis
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched


def measure(tag: str, output: Path) -> None:
    """Measure the ionic parent on independent fit, selection and test groups."""
    start = perf_counter()
    h, basis, seed = ion_basis(tag)
    with np.load(DATA / f"{tag}_ion_modes.npz") as d:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["zero"], h.shift)
        coeff = jnp.asarray(d["scalar_delta"])

    def readout(x: jax.Array) -> jax.Array:
        s, _ = basis(x)
        return jnp.stack((s[0], s[0] - s[1], s @ coeff))

    batch = jax.jit(jax.vmap(lambda x: h.action(readout, x)))
    count = 16384
    output.mkdir(exist_ok=True, parents=True)
    for i in range(20):
        stream = 593 if i < 8 else (599 if i < 12 else 601)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream, i)))
        x, logq = molecular_sobol(h, rng, count)
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        v, w = batched(batch, x, 512)
        np.savez(
            output / f"{i}.npz",
            tag=tag,
            seed=seed,
            zero=h.shift,
            spins=h.spins,
            atoms=h.atoms,
            charges=h.charges,
            x=x,
            weight=np.exp(-0.5 * logq) / np.sqrt(count),
            v=v,
            w=w,
            index=i,
            stream=stream,
            digest=digest,
            seconds=perf_counter() - start,
        )
        print(tag, stream, i, perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.output)
