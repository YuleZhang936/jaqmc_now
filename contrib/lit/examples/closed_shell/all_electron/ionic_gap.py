# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the isolated ionic p channel of a two-electron expansion."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from atomic_lines import HARTREE_CM
from audit import DATA, HERE
from audit_local import means, se
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
)
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian


def measure(output: Path, count: int) -> None:
    """Measure axial ionic variations relative to the cation checkpoint."""
    core = load_ground(
        GroundStateConfig(checkpoint_path=str(HERE / "checkpoints/be_dication"))
    )
    with np.load(DATA / "be.npz") as neutral:
        zero = float(neutral["ion_energy"])
    ion = CoulombHamiltonian((2, 1), core.data.atoms, core.data.charges, zero)
    rows = jnp.array([[1, 2], [0, 2]])

    def fields(x: jax.Array) -> jax.Array:
        minor = jax.vmap(core.amplitude)(x[rows]) * jnp.array([1.0, -1.0])
        r = x - ion.atoms[0]
        a = r[:2]
        radius = jnp.linalg.norm(a, axis=1)
        p = jnp.exp(-radius[:, None] * 2.0 ** jnp.arange(-3, 2))
        z = a[:, 2]
        d = jnp.linalg.norm(a[:, None] - r[rows], axis=2)
        corr = jnp.exp(-d[:, :, None] * 2.0 ** jnp.arange(-1, 4))
        axial = z[:, None, None] * corr
        induced = r[rows, 2, None] * corr
        modes = jnp.column_stack((z, axial.reshape(2, -1), induced.reshape(2, -1)))
        return ((minor[:, None] * modes).T @ p).ravel()

    @jax.jit
    def gram(x: jax.Array, w: jax.Array) -> jax.Array:
        v, h = jax.vmap(lambda y: ion.action(fields, y))(x)
        f = w[:, None] * jnp.concatenate((v, h), axis=1)
        return f.T @ f

    groups = []
    seeds = (3842, 8453)
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(409,)))
        sample = []
        for i in range(12):
            x, logq = molecular_sobol(ion, rng, count)
            w = np.exp(-logq / 2) / np.sqrt(count)
            matrix = np.asarray(
                sum(
                    np.asarray(
                        gram(jnp.asarray(x[j : j + 256]), jnp.asarray(w[j : j + 256]))
                    )
                    for j in range(0, count, 256)
                )
            )
            n = len(matrix) // 2
            sample.append(np.stack((matrix[:n, :n], matrix[:n, n:], matrix[n:, n:])))
            print(seed, i, flush=True)
        groups.append(sample)
    np.savez_compressed(output, groups=groups, seeds=seeds, count=count, zero=zero)


def report(source: Path) -> None:
    """Compare fresh Rayleigh quotients to the Be II fine-structure centroid."""
    reference = (31928.744 + 2 * 31935.320) / (3 * HARTREE_CM)
    with np.load(source) as results:
        for seed, groups in zip(results["seeds"], results["groups"], strict=True):
            fit = groups[:4].mean(0)
            check = means(groups[4:])
            baseline = None
            for model in nested_projections(fit[0], fit[1], 1, 1e-7, (5, 55, 105)):
                n = len(model.vectors)
                t, k = fit[1:, :n, :n]
                ritz = action_ordered_projection(model, t, k)
                c = ritz.vectors[:, 0]
                mass, first, second = (c @ check[:, :, :n, :n] @ c).T
                gap = first / mass
                sd = np.sqrt(second / mass - gap**2)
                error = (gap - reference) * 1000
                if baseline is None:
                    baseline = error
                delta = error - baseline
                print(
                    seed,
                    n,
                    "fit",
                    ritz.energy[0],
                    "gap",
                    gap[0],
                    "error mHa",
                    error[0],
                    se(error),
                    "change mHa",
                    delta[0],
                    se(delta),
                    "sd",
                    sd[0],
                    se(sd),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--source", type=Path, default=DATA / "ionic_gap.npz")
    parser.add_argument("--count", type=int, default=8192)
    args = parser.parse_args()
    with jax.enable_x64():
        if args.generate:
            measure(args.source, args.count)
        report(args.source)
