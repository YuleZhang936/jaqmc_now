# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Reintegrate the frozen neural span with coupled partial waves."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.multipoles import axial_waves, coupled_waves, pair_waves
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from relax_ions import restore
from symmetry import solution


def measure(tag: str, checkpoint: Path, folder: Path, *, pairs: bool = False) -> None:
    """Replay fitting rows and measure both spaces on fresh scrambles."""
    start = perf_counter()
    parent = restore(tag, True)
    net, ion = parent.net, parent.ion
    base, seed, zero, _ = solution(
        parent, tag, DATA, checkpoint, controlled=True, full_basis=True
    )
    with np.load(DATA / f"{tag}_dipole_local.npz") as local:
        size = int(local["local_ends"][-1])
        digests = local["digests"]
    molecular = len(net.atoms) > 1

    def fields(x: jax.Array) -> jax.Array:
        if pairs:
            r = x - ion.center
            pair = parent.pair
            core = pair.signs * jax.vmap(pair.spectator.amplitude)(x[pair.rows])
            blocks = [base(x)]
            if molecular:
                blocks.append(
                    axial_waves(r, ion.spectators(x), 2, ion.k, ion.radius, 5)
                )
            blocks.append(pair_waves(r, pair.active, core, 2))
            return jnp.concatenate(blocks)
        extra = coupled_waves(
            x - ion.center, ion.spectators(x), 2, ion.k, ion.radius, molecular=molecular
        )
        return jnp.concatenate((base(x), extra))

    @jax.jit
    def block(x: jax.Array, weights: jax.Array) -> jax.Array:
        v, w = jax.vmap(lambda y: net.action(fields, y))(x)
        v *= weights[:, None]
        w = w * weights[:, None] + (net.shift - zero) * v
        y = jnp.concatenate((v, w), axis=1)
        return y.T @ y

    folder.mkdir(parents=True, exist_ok=True)
    validation = 401 if pairs else 397
    for stream, count, indices in (
        (353, 131072, range(4)),
        (validation, 65536, range(4, 12)),
    ):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream,)))
        digest = hashlib.sha256()
        for i in indices:
            x, logq = molecular_sobol(
                net,
                rng,
                count,
                branches=ion.branches,
                paired=True,
                contacts=True,
                spectator_mix=0.5 / max(net.ne - 2, 1),
            )
            digest.update(x.tobytes())
            if i < 4:
                np.testing.assert_equal(digest.hexdigest(), digests[i])
            else:
                np.testing.assert_(digest.hexdigest() not in digests)
            weights = np.exp(-logq / 2) / np.sqrt(count)
            gram = None
            for j in range(0, count, 1024):
                chunk = slice(j, j + 1024)
                b = block(jnp.asarray(x[chunk]), jnp.asarray(weights[chunk]))
                gram = b if gram is None else gram + b
            matrix = np.asarray(gram)
            n = len(matrix) // 2
            a = (
                np.stack(
                    (matrix[1:n, 1:n], matrix[1:n, n + 1 :], matrix[n + 1 :, n + 1 :])
                )
                / matrix[0, 0]
            )
            np.testing.assert_equal(
                n - 1,
                size + (2 if pairs else 1) * (240 + 2 * len(ion.k) * int(molecular)),
            )
            np.testing.assert_(np.isfinite(a).all())
            np.savez(
                folder / f"{i}.npz",
                tag=tag,
                seed=seed,
                stream=stream,
                count=count,
                digest=digest.hexdigest(),
                zero=zero,
                size=size,
                s=a[0],
                t=a[1],
                k=a[2],
                seconds=perf_counter() - start,
            )
            print(
                tag,
                i,
                n - 1,
                digest.hexdigest(),
                a[0, 0, 0],
                perf_counter() - start,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Add axial g and h waves and vary two active electrons.",
    )
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.checkpoint, args.out, pairs=args.pairs)
