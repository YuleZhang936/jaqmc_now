# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fit a compact vector leg on the neural dication, averaging Cartesian axes."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA, HERE
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.ionic_motion import core_vectors
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
)
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian


def fit(groups: np.ndarray) -> np.ndarray:
    """Return the compact and core-relaxed vector readouts from fitting groups."""
    s, t, k = groups.mean(0)
    vectors = []
    for model in nested_projections(s, t, 1, 1e-7, (5, len(s))):
        n = len(model.vectors)
        ritz = action_ordered_projection(model, t[:n, :n], k[:n, :n])
        c = np.pad(ritz.vectors[:, 0], (0, len(s) - n))
        vectors.append(c)
    return np.column_stack(vectors)


def measure(tag: str, output: Path) -> None:
    """Fit and remeasure scalar radial coefficients shared by the three axes."""
    start = perf_counter()
    checkpoint = HERE / "checkpoints" / (tag.split("_")[0] + "_dication")
    core = load_ground(GroundStateConfig(checkpoint_path=str(checkpoint)))
    with np.load(DATA / f"{tag}.npz") as neutral:
        zero = float(neutral["ion_energy"])
        seed = int(neutral["seed"])
    up, down = core.system.electron_spins
    np.testing.assert_equal(up, down)
    ion = CoulombHamiltonian((up + 1, down), core.data.atoms, core.data.charges, zero)
    center = jnp.average(ion.atoms, weights=ion.charges, axis=0)
    idx = np.arange(ion.ne)
    rows = jnp.asarray([idx[idx != i] for i in range(up + 1)])
    signs = jnp.asarray((-1) ** np.arange(up + 1))

    def fields(x: jax.Array) -> jax.Array:
        minors = signs * jax.vmap(core.amplitude)(x[rows])
        relative = x - center
        vectors = core_vectors(relative[: up + 1], relative[rows])
        return jnp.einsum("p,pij->ij", minors, vectors)

    @jax.jit
    def gram(x: jax.Array, weights: jax.Array) -> jax.Array:
        v, h = jax.vmap(lambda y: ion.action(fields, y))(x)
        m = weights[:, None, None] * jnp.concatenate((v, h), axis=-1)
        matrix = m.reshape(-1, m.shape[-1])
        return matrix.T @ matrix / 3

    count = 32768
    groups = []
    digests = []
    for stream in (419, 421):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream,)))
        for _ in range(4):
            x, logq = molecular_sobol(ion, rng, count)
            digests.append(hashlib.sha256(x.tobytes()).hexdigest())
            weights = np.exp(-logq / 2) / np.sqrt(count)
            matrix = np.zeros((210, 210))
            for i in range(0, count, 512):
                part = slice(i, i + 512)
                matrix += np.asarray(
                    gram(jnp.asarray(x[part]), jnp.asarray(weights[part]))
                )
            n = len(matrix) // 2
            groups.append(np.stack((matrix[:n, :n], matrix[:n, n:], matrix[n:, n:])))
        print(tag, stream, perf_counter() - start, flush=True)
    np.testing.assert_equal(len(set(digests)), 8)
    all_groups = np.stack(groups)
    c = fit(all_groups[:4])
    result = (c * (all_groups @ c)).sum(2)
    mass, energy, squared = result[4:].mean(0)
    print(
        tag, energy / mass, np.sqrt(squared / mass - (energy / mass) ** 2), flush=True
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=zero,
        count=count,
        digests=digests,
        coefficients=c,
        moments=result,
        seconds=perf_counter() - start,
        training=all_groups[:4].mean(0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.output)
