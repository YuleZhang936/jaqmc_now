# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Direct real-space recheck of frozen first-peak coefficients."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.packet_regions import EDGES, residual_regions
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def check(tag: str, source: Path, out: Path) -> None:
    """Measure the defect by distance and the singlet spin defect on fresh draws."""
    fields = restore(tag, True)
    with np.load(source / f"{tag}_relaxed_contact.npz") as d:
        seed = int(d["seed"])
        methods = ["fixed_projected", "ionic_relaxed", "coupled_relaxed"]
        n = int(d["ends"][-1])
        z = d["omega"][[d[f"{method}_peaks"][0] for method in methods]] + 1j * d["eta"]
        coeff = np.zeros((n, len(methods)), complex)
        for i, method in enumerate(methods):
            vector = d[f"{method}_coefficients"][:, 0]
            coeff[: len(vector), i] = vector
    c = jnp.asarray(coeff)

    # Form only the selected response amplitudes before spin exchanges.
    def amplitude(x: jax.Array) -> jax.Array:
        return fields.values(x)[1:] @ c

    def evaluate(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        v, w = fields.net.action(fields.values, x)
        response = v[1:] @ c
        spin = fields.net.spin_squared(amplitude, x, response)

        # Repeat the common source to measure all methods on the same rows.
        def compact_fields(raw: jax.Array, value: jax.Array) -> jax.Array:
            return jnp.concatenate(
                (raw[:1], jnp.repeat(raw[1], len(z)), value.real, value.imag)
            )

        return compact_fields(v, response), compact_fields(w, w[1:] @ c), spin

    batch = jax.jit(jax.vmap(evaluate))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(85,)))
    digest = hashlib.sha256()
    groups = []
    spin_norm = []
    compact = np.vstack(
        (np.zeros((len(z), len(z))), np.eye(len(z)), 1j * np.eye(len(z)))
    )
    for i in range(5):
        x, logq = molecular_sobol(
            fields.net,
            rng,
            65536,
            branches=fields.ion.branches,
            paired=True,
            contacts=True,
        )
        digest.update(x.tobytes())
        v, w, spin = batched(batch, x, 512)
        weight = np.exp(-logq / 2)
        weight /= np.linalg.norm(weight * v[:, 0])
        v *= weight[:, None]
        w *= weight[:, None]
        spin_norm.append((abs(spin * weight[:, None]) ** 2).sum(0))
        groups.append(
            residual_regions(x, np.asarray(fields.net.atoms), v, w, compact, z)
        )
        print(tag, i, groups[-1][:, 0].sum(1)[:, :2], flush=True)
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        out,
        tag=tag,
        seed=seed,
        methods=methods,
        coefficients=coeff,
        z=z,
        eval_pool_sha256=digest.hexdigest(),
        spin_norm_squared=spin_norm,
        region_sums_by_group=groups,
        region_distance_edges=EDGES,
    )


def main() -> None:
    """Check one saved response without refitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        check(args.tag, args.source, args.output)


if __name__ == "__main__":
    main()
