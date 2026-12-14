# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Couple the cation correction to smooth outgoing partial waves."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields
from jaqmc_contrib_lit.multipoles import axial_waves
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore
from spectator_fit import readout
from symmetry import solution


def outgoing_field(
    parent: RelaxedFields, tag: str, seed: int, profile: Path
) -> Callable[[jax.Array], jax.Array]:
    """Return the signed correction coupled to the parent radial grid."""
    net, ion = parent.net, parent.ion
    with np.load(profile) as d:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["tag"], tag)
        np.testing.assert_allclose(d["zero"], ion.energy, atol=1e-10)
        delta = jnp.asarray(d["coefficients"][:, 1] - d["coefficients"][:, 0])

    def correction(x: jax.Array) -> jax.Array:
        cation = jax.vmap(lambda y: readout(parent.cation, y) @ delta)(x[ion.rows])
        r = x - ion.center
        distance = jnp.sqrt(1 + (r * r).sum(1))
        gate = -jnp.expm1(-((distance / 8.0) ** 4))
        signed = ion.signs * cation * gate
        window = jnp.maximum(0, 1 - (distance / ion.radius) ** 8) ** 3
        radial = (signed * window / distance)[:, None] * jnp.sin(
            distance[:, None] * ion.k
        )
        p = (r[:, 2] / distance) @ radial
        if len(net.atoms) == 1:
            return p
        return jnp.concatenate(
            (radial.sum(0), p, axial_waves(r, signed, 2, ion.k, ion.radius, 3))
        )

    return correction


def measure(
    tag: str, checkpoint: Path, source: Path, profile: Path, output: Path
) -> None:
    """Measure the extra channels on the same unrotated fit and test samples."""
    start = perf_counter()
    parent = restore(tag, True)
    net, ion = parent.net, parent.ion
    base, seed, zero, _ = solution(
        parent, tag, DATA, checkpoint, controlled=True, full_basis=True
    )
    neutral = jax.jit(jax.vmap(lambda x: base(x)[0]))
    correction = outgoing_field(parent, tag, seed, profile)
    batch = jax.jit(jax.vmap(lambda x: net.action(correction, x)))
    output.mkdir(exist_ok=True, parents=True)
    for i in range(12):
        stream = 443 if i < 4 else 449
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream, i)))
        x, logq = molecular_sobol(
            net,
            rng,
            32768,
            branches=ion.branches,
            paired=True,
            contacts=True,
            spectator_mix=0.5 / max(net.ne - 2, 1),
        )
        digest = hashlib.sha256(x.tobytes()).hexdigest()
        with np.load(source / f"{i}.npz") as d:
            np.testing.assert_equal(d["digest"], digest)
            np.testing.assert_equal(d["stream"], stream)
            np.testing.assert_equal(d["zero"], zero)
            v, w = d["v"], d["w"]
        # Recover the common scale from a small signed neutral batch.
        # Fit one scalar to the whole block without dividing by amplitudes.
        weight = np.exp(-0.5 * logq)
        ref = weight[:256] * np.asarray(neutral(jnp.asarray(x[:256])))
        scale = ref @ v[:256, 0] / (ref @ ref)
        np.testing.assert_allclose(ref * scale, v[:256, 0], rtol=1e-6, atol=1e-10)
        u, h = batched(batch, x, 512)
        u *= (weight * scale)[:, None]
        h *= (weight * scale)[:, None]
        h += (net.shift - zero) * u
        rows = np.column_stack((v[:, 1:], u, w[:, 1:], h))
        gram = rows.T @ rows
        m = len(gram) // 2
        moments = np.stack((gram[:m, :m], gram[:m, m:], gram[m:, m:]))
        np.testing.assert_(np.isfinite(moments).all())
        np.savez(
            output / f"{i}.npz",
            tag=tag,
            seed=seed,
            stream=stream,
            index=i,
            zero=zero,
            moments=moments,
            digest=digest,
            seconds=perf_counter() - start,
        )
        print(tag, i, m, perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.checkpoint, args.input, args.profile, args.output)
