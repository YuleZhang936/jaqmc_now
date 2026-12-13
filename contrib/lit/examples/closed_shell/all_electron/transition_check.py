# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the length and commutator matrix elements on fresh configurations."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.correction_fields import CorrectionFields
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def check(tag: str, folder: Path, output: Path) -> None:
    """Measure projected errors of four frozen real vectors and two responses."""
    with np.load(folder / f"{tag}_growth.npz") as d:
        seed = int(d["seed"])
        previous = str(d["eval_pool_sha256"])
        prefix = f"step_{int(d['rounds'])}"
        e = d[f"{prefix}_energies"]
        idx = np.flatnonzero(e >= d["omega"][0])[:2]
        energies = np.r_[e[idx], d[f"{prefix}_snapshot_energy"]]
        z = d["omega"][d[f"{prefix}_peaks"]] + 1j * d["eta"]
        response = d[f"{prefix}_coefficients"]
        coeff = np.column_stack(
            (
                d[f"{prefix}_pole_vectors"],
                d[f"{prefix}_snapshot_vectors"],
                response.real,
                response.imag,
            )
        )
    parent = restore(tag, True)
    fields = CorrectionFields(parent, seed + 423)
    c = jnp.asarray(coeff)

    def projected(x: jax.Array) -> jax.Array:
        v = fields.values(x)
        return jnp.concatenate((v[:2], v[1:] @ c))

    def evaluate(x: jax.Array) -> jax.Array:
        v, w = parent.net.action(projected, x)
        dipole = parent.pair.center[2] - x[:, 2].sum()
        return jnp.concatenate((v, w, jnp.array([dipole * w[0]])))

    batch = jax.jit(jax.vmap(evaluate))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(197,)))
    digest = hashlib.sha256()
    groups, defects = [], []
    for i in range(5):
        x, logq = molecular_sobol(
            parent.net,
            rng,
            65536,
            branches=parent.ion.branches,
            paired=True,
            contacts=True,
        )
        digest.update(x.tobytes())
        (rows,) = batched(batch, x, 512)
        weight = np.exp(-logq / 2)
        rows *= (weight / np.linalg.norm(rows[:, 0] * weight))[:, None]
        groups.append(rows.T @ rows)
        # The direct complex residual is squared before any summation.
        v, w = rows[:, :10], rows[:, 10:20]
        u = v[:, 6:8] + 1j * v[:, 8:10]
        a = w[:, 6:8] + 1j * w[:, 8:10]
        defects.append((abs(a - u * z - v[:, 1:2]) ** 2).sum(0))
        print(tag, i, np.sqrt(defects[-1] / groups[-1][1, 1]), flush=True)
    np.testing.assert_(digest.hexdigest() != previous)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        gram=groups,
        defect=defects,
        energies=energies,
        z=z,
        eval_pool_sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        check(args.tag, args.source, args.output)
