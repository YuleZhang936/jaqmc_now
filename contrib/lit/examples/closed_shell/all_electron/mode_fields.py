# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Cache derivatives of the resonant modes and values of the whole response."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from channel_fields import expand
from jaqmc_contrib_lit.dipole_symmetry import dipole_image
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.product_response import action_with_gradients
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore
from symmetry import solution


def cache(
    tag: str,
    checkpoint: Path,
    span: Path,
    output: Path,
    *,
    pairs: bool = False,
    pair_stream: int = 467,
    count: int = 32768,
) -> None:
    """Evaluate frozen signed columns on independent fitting and test scrambles."""
    start = perf_counter()
    parent = restore(tag, True)
    net = parent.net
    base, seed, zero, _ = solution(
        parent, tag, DATA, checkpoint, controlled=True, full_basis=True
    )
    full, _ = expand(base, parent, tag, seed, False, DATA / f"{tag}_leg.npz")
    with np.load(span) as archive:
        np.testing.assert_equal(seed, archive["seed"])
        np.testing.assert_equal(tag, archive["tag"])
        np.testing.assert_allclose(zero, archive["zero"], rtol=0, atol=1e-12)
        columns = jnp.asarray(archive["fields"])

    def compact(x: jax.Array) -> jax.Array:
        y = full(x)
        return jnp.concatenate((y[:2], y[1:] @ columns))

    batch = jax.jit(jax.vmap(lambda x: action_with_gradients(net, compact, x, 4)))
    output.mkdir(parents=True, exist_ok=True)
    for i in range(8 if pairs else 12):
        stream = pair_stream if pairs else (443 if i < 4 else 449)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream, i)))
        x, logq = molecular_sobol(
            net,
            rng,
            count,
            branches=parent.ion.branches,
            paired=True,
            contacts=True,
            spectator_mix=0.5 / max(net.ne - 2, 1),
        )
        angular = np.ones(count)
        if pairs:
            rotation = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=(pair_stream + 2, i))
            )
            y, angular = dipole_image(x, np.asarray(net.atoms), net.spins, rotation)
            x = np.vstack((x, y))
            logq = np.tile(logq, 2)
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        v, w, g = batched(batch, x, 512)
        weight = np.exp(-0.5 * logq)
        if pairs:
            weight /= np.sqrt(count)
        else:
            weight /= np.linalg.norm(weight * v[:, 0])
        v *= weight[:, None]
        w *= weight[:, None]
        w += (net.shift - zero) * v
        g *= weight[:, None, None]
        np.testing.assert_(
            np.isfinite(v).all() and np.isfinite(w).all() and np.isfinite(g).all()
        )
        np.savez(
            output / f"{i}.npz",
            x=x,
            v=v,
            w=w,
            grad=g,
            angular=angular,
            atoms=net.atoms,
            charges=net.charges,
            spins=net.spins,
            tag=tag,
            seed=seed,
            digest=digest,
            stream=stream,
            zero=zero,
            index=i,
            seconds=perf_counter() - start,
        )
        print(
            tag,
            i,
            v.shape,
            np.linalg.norm(v[:, :4], axis=0),
            perf_counter() - start,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--span", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", action="store_true")
    parser.add_argument("--pair-stream", type=int, default=467)
    parser.add_argument("--count", type=int, default=32768)
    args = parser.parse_args()
    with jax.enable_x64():
        cache(
            args.tag,
            args.checkpoint,
            args.span,
            args.output,
            pairs=args.pairs,
            pair_stream=args.pair_stream,
            count=args.count,
        )
