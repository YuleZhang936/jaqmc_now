# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the compressed parent and cache derivatives on broad quadrature."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.product_response import action_with_gradients
from jaqmc_contrib_lit.sampling import batched
from joint_fields import build_fields
from relax_ions import restore


def frozen_fields(
    p: RelaxedFields, tag: str, source: Path, checkpoint: Path
) -> tuple[
    Callable[[jax.Array], jax.Array], int, np.ndarray, np.ndarray, np.ndarray, str
]:
    """Restore signed parent fields shared by integration and symmetry checks.

    Returns:
        Evaluator, seed, energy zeros, prefix sizes, two complex shifts and the
        hash of the previous evaluation pool.
    """
    fields, seed, zeros, ends = build_fields(p, tag, source, checkpoint)
    with np.load(source / f"{tag}_joint.npz") as d:
        np.testing.assert_equal(seed, int(d["seed"]))
        np.testing.assert_equal(ends, d["ends"])
        np.testing.assert_allclose(zeros, d["zeros"], rtol=0, atol=1e-12)
        offset = float(d["offsets"][1])
        z = d["omega"][d["refined_hidden_peaks"]] + 1j * d["eta"]
        probes = d["refined_hidden_coefficients"]
        poles = d["refined_hidden_pole_vectors"]
        added = [d[f"refined_step_{i}_corrections"] for i in range(2)]
        coeff = jnp.asarray(
            np.column_stack(
                (
                    poles,
                    probes.real,
                    probes.imag,
                    *(v for c in added for v in (c.real, c.imag)),
                )
            )
        )
        previous = str(d["eval_pool_sha256"])

    def frozen(x: jax.Array) -> jax.Array:
        v = fields(x)
        b = v[3:].at[0].add(offset * v[2])
        projected = b @ coeff
        return jnp.concatenate((v[2:3], projected[:6], b[: ends[-1]], projected[6:]))

    return frozen, seed, zeros, ends, z, previous


def cache(
    tag: str, source: Path, checkpoint: Path, folder: Path, *, fresh: bool = False
) -> None:
    """Keep the old span, its two fitted lines and the previous peak solutions."""
    p = restore(tag, True)
    net = p.net
    frozen, seed, zeros, ends, z, previous = frozen_fields(p, tag, source, checkpoint)
    batch = jax.jit(jax.vmap(lambda x: action_with_gradients(net, frozen, x, 7)))
    mix = 0.5 / max(net.ne - 2, 1)
    folder.mkdir(exist_ok=True, parents=True)
    # The second experiment separates moment estimation from an untouched
    # evaluation pool. Reserve the original two streams for exact replays.
    streams = (353, 359) if fresh else (311, 313)
    split, total = (4, 12) if fresh else (2, 7)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=streams[:1]))
    digest = hashlib.sha256()
    for i in range(total):
        if i == split:
            digest = hashlib.sha256()
            rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=streams[1:])
            )
        x, logq = molecular_sobol(
            net,
            rng,
            131072 if fresh or i < split else 65536,
            branches=p.ion.branches,
            paired=True,
            contacts=True,
            spectator_mix=mix,
        )
        digest.update(x.tobytes())
        v, w, grad = batched(batch, x, 512)
        factor = np.exp(-logq / 2)
        factor /= np.linalg.norm(v[:, 0] * factor)
        v *= factor[:, None]
        grad *= factor[:, None, None]
        w *= factor[:, None]
        w += (zeros[0] - zeros[1]) * v
        np.savez(
            folder / f"{i}.npz",
            tag=tag,
            seed=seed,
            stream=streams[int(i >= split)],
            zeros=zeros,
            atoms=net.atoms,
            charges=net.charges,
            spins=net.spins,
            mix=mix,
            z=z,
            ends=np.r_[ends, v.shape[1] - 7],
            digest=digest.hexdigest(),
            x=x,
            logq=logq,
            v=v,
            w=w,
            grad=grad,
        )
        if fresh:
            print(tag, i, v.shape, digest.hexdigest(), flush=True)
        else:
            u = v[:, 3:5] + 1j * v[:, 5:7]
            a = w[:, 3:5] + 1j * w[:, 5:7]
            sq = abs(a - u * z - v[:, 7:8]) ** 2
            rho = np.sqrt(sq.sum(0) / (v[:, 7] ** 2).sum())
            print(
                tag,
                i,
                v.shape,
                rho,
                sq.max(0) / sq.sum(0),
                digest.hexdigest(),
                flush=True,
            )
    np.testing.assert_(digest.hexdigest() != previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Reserve four new moment groups and eight validation groups.",
    )
    args = parser.parse_args()
    with jax.enable_x64():
        cache(args.tag, args.source, args.checkpoint, args.out, fresh=args.fresh)
