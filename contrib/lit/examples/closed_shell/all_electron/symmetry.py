# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Project the complete signed peak solutions onto two commuting symmetries."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields
from jaqmc_contrib_lit.local_response import pair_exponents
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from product_fields import frozen_fields
from relax_ions import restore


def solution(
    parent: RelaxedFields,
    tag: str,
    source: Path,
    checkpoint: Path,
    *,
    controlled: bool = False,
    full_basis: bool = False,
) -> tuple[Callable[[jax.Array], jax.Array], int, float, np.ndarray]:
    """Restore the signed local solution before differentiating any factors.

    Returns:
        Evaluator for the ground, source, two pole functions, real and
        imaginary responses, seed, energy zero and complex shifts. The
        controlled run prepends the three previous fields for divergences.
        With ``full_basis``, return the neutral and all response columns
        starting with the source, before contraction with the solutions.
    """
    base, seed, zeros, _, _, _ = frozen_fields(parent, tag, DATA, checkpoint)
    net = parent.net
    neutral = 1 if controlled else 2
    label = f"{tag}_dipole" if controlled else tag
    name = "controlled" if controlled else "directional"
    with (
        np.load(DATA / f"{tag}_product.npz") as d,
        np.load(DATA / f"{tag}_source_probe.npz") as probe,
        np.load(source / f"{label}_local.npz") as local,
    ):
        np.testing.assert_equal(local["seed"], seed)
        np.testing.assert_allclose(local["zeros"], zeros, rtol=0, atol=1e-12)
        zero = zeros[1] + float(local["shift"])
        center = float(d["center"])
        offset = float(local["offset"])
        weights = jnp.asarray(d["trained"])
        scales = jnp.asarray(d["scales"])
        ground = jnp.asarray(probe["coefficients"][neutral].reshape(3, -1))
        peaks = local[f"{name}_peaks"]
        z = local["omega"][peaks] + 1j * local["eta"]
        c = local[f"{name}_coefficients"]
        columns = jnp.asarray(
            np.column_stack((local[f"{name}_pole_vectors"], c.real, c.imag))
        )
    i, j = np.tril_indices(net.ne, -1)
    unlike = (i < net.spins[0]) != (j < net.spins[0])
    pairs = []
    for a, charge in enumerate(np.asarray(net.charges)):
        for same in (False, True):
            keep = unlike != same
            if np.any(keep):
                first = np.r_[i[keep], j[keep]]
                second = np.r_[j[keep], i[keep]]
                rates, mask = pair_exponents(float(charge), same)
                pairs.append((a, first, second, jnp.asarray(rates), mask))

    def evaluate(x: jax.Array) -> jax.Array:
        v = base(x)
        dipole = center - x[:, 2].sum()
        q = x[:, None] - net.atoms
        r = jnp.linalg.norm(q, axis=-1)
        distances = jnp.linalg.norm(x[i] - x[j], axis=1)
        rates = 2.0 ** jnp.arange(-3, 3)
        features = [jnp.exp(-(r * net.charges)[..., None] * rates).sum(0).ravel()]
        for keep in (unlike, ~unlike):
            if np.any(keep):
                features.append(jnp.exp(-2 * distances[keep, None] * rates).sum(0))
        f = jnp.concatenate((*features, jnp.ones(1)))
        hidden = jnp.sin(f @ weights)
        dense = jnp.concatenate(
            (jnp.ones((3, 1)), jnp.tile(f[:-1], (3, 1)), hidden), axis=1
        )
        g = jnp.sum(
            ground * dense * jnp.stack((v[0], dipole * v[1], dipole * v[2]))[:, None]
        )
        phi = (dipole + offset) * g
        u = v[5:7] / scales[1:]
        scalar = []
        vector = []
        for a, p, b, exponents, mask in pairs:
            d = jnp.linalg.norm(x[p] - x[b], axis=1)
            basis = jnp.exp(-jnp.stack((r[p, a], r[b, a], d), axis=1) @ exponents)
            scalar.append(jnp.outer(u, basis[:, mask].sum(0)).ravel())
            vector.append((v[0] / scales[0]) * (q[p, a, 2] @ basis))
        fields = jnp.concatenate(
            (phi[None], v[8:], (u[:, None] * dense[1:, 1:]).ravel(), *scalar, *vector)
        )
        if full_basis:
            return jnp.concatenate((g[None], fields))
        result = jnp.concatenate((jnp.stack((g, phi)), fields @ columns))
        return jnp.concatenate((v[:3], result)) if controlled else result

    return evaluate, seed, zero, z


def measure(tag: str, source: Path, checkpoint: Path, output: Path) -> None:
    """Store all signed cross moments for block exchange and an axial half-turn.

    Raises:
        ValueError: Nuclei are off the polarization axis or spins are unbalanced.
    """
    parent = restore(tag, True)
    net = parent.net
    if net.spins[0] != net.spins[1] or np.any(np.asarray(net.atoms)[:, :2]):
        raise ValueError("Expected a closed shell with nuclei on the z axis")
    fields, seed, zero, z = solution(parent, tag, source, checkpoint)
    batch = jax.jit(jax.vmap(lambda x: net.action(fields, x)))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(373,)))
    groups = []
    count = 32768
    digest = hashlib.sha256()
    for i in range(8):
        x, logq = molecular_sobol(
            net,
            rng,
            count,
            branches=parent.ion.branches,
            paired=True,
            contacts=True,
            spectator_mix=0.5 / max(1, net.ne - 2),
        )
        digest.update(x.tobytes())
        factor = np.exp(-logq[:, None] / 2) / np.sqrt(count)
        rotated = x * np.array([-1.0, -1.0, 1.0])
        block = []
        for coords in (
            x,
            np.roll(x, net.spins[0], axis=1),
            rotated,
            np.roll(rotated, net.spins[0], axis=1),
        ):
            v, w = batched(batch, coords, 512)
            w += (net.shift - zero) * v
            block.append(np.column_stack((v, w)) * factor)
        rows = np.column_stack(block)
        groups.append(rows.T @ rows)
        print(tag, i, digest.hexdigest(), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=zero,
        z=z,
        count=count,
        stream=373,
        eval_pool_sha256=digest.hexdigest(),
        groups=groups,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.source, args.checkpoint, args.output)
