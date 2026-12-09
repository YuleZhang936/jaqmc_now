# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compact many-electron functions and their full Cartesian Laplacian."""

from collections.abc import Callable
from math import comb

import jax
import jax.numpy as jnp
import numpy as np


def _last_column_cofactors(block: jax.Array) -> jax.Array:
    """Signed minors for replacing an occupied orbital.

    Returns:
        One cofactor per hidden unit and same-spin electron.
    """
    width, spins, _ = block.shape
    if spins == 1:
        return jnp.ones((width, 1))
    if spins == 2:
        return jnp.stack((-block[:, 1, 0], block[:, 0, 0]), axis=-1)
    minors = [
        (-1) ** (spins - 1 - i)
        * jnp.linalg.det(block[:, [j for j in range(spins) if j != i], :-1])
        for i in range(spins)
    ]
    return jnp.stack(minors, axis=-1)


def neural_fields(
    amplitude: Callable,
    nuclei: np.ndarray,
    origin: np.ndarray,
    ne: int,
    radius: float,
    width: int,
    seed: int,
    charges: np.ndarray,
    axes: tuple[int, ...],
) -> Callable:
    """Build one frozen bank of permutation-equivariant radial features per axis.

    Returns:
        A batched evaluator of ground amplitudes, compact functions and Laplacians.
    """
    rng = np.random.default_rng(seed)
    # A random exponential hidden layer on active/spectator nuclear and pair distances.
    rates = jnp.array(
        np.exp(rng.uniform(np.log(0.025), np.log(2.5), (2 * len(nuclei) + 1, width)))
    )
    atoms = jnp.array(nuclei)
    center = jnp.array(origin)
    directions = jnp.eye(ne * 3).reshape(-1, ne, 3)
    indices = jnp.array(axes)

    spins = ne // 2
    # Each exponential unit has occupied spectator orbitals and an independently
    # ranged active orbital. Opposite spin removals form a singlet response.
    # Lengths are independent of all frequency and target-spectrum information.
    widths = jnp.array(
        np.exp(rng.uniform(np.log(0.04), np.log(3.6), (width, spins + 1, len(nuclei))))
        * charges
        / (len(nuclei) * 2)
    )
    screening = jnp.array(
        np.exp(rng.uniform(-1.3, 1.3, (width, spins + 1, len(nuclei))))
    )
    pair_width = jnp.array(rng.uniform(-0.32, 0.8, width)) * jnp.min(
        widths, axis=(1, 2)
    )
    pair_screen = jnp.array(np.exp(rng.uniform(-1.3, 1.3, width)))
    charge = jnp.array(charges)
    gated = min(12, width)
    degree = 8
    powers = jnp.arange(degree + 1)
    binomial = jnp.array([comb(degree, j) for j in range(degree + 1)])
    columns = 2 * width + gated * degree
    ei, ej = np.tril_indices(ne, -1)
    cusp_pair = jnp.array(np.where(ei // spins == ej // spins, 0.25, 0.5))

    def determinant(m: jax.Array) -> jax.Array:
        if spins == 1:
            return m[..., 0, 0]
        if spins == 2:
            return m[..., 0, 0] * m[..., 1, 1] - m[..., 0, 1] * m[..., 1, 0]
        return jnp.linalg.det(m)

    def features(x: jax.Array) -> jax.Array:
        rel = x - center
        radial = jnp.linalg.norm(rel, axis=-1)
        distances = jnp.linalg.norm(x[:, None] - atoms, axis=-1)
        eye = jnp.eye(ne)
        distances_pair = jnp.sqrt(
            jnp.sum((x[:, None] - x[None, :]) ** 2, axis=-1) + eye
        ) * (1 - eye)
        inputs = jnp.column_stack(
            (
                distances,
                (distances.sum(0) - distances) / (ne - 1),
                distances_pair.sum(1) / (ne - 1),
            )
        )
        hidden = jnp.exp(-inputs @ rates)
        t = jnp.clip(2 * radial / radius - 1, 0, 1)
        cutoff = jnp.prod((1 - t) ** 3 * (1 + 3 * t + 6 * t * t))
        return cutoff * (rel[:, indices].T @ hidden)

    def correlated(x: jax.Array, weight: jax.Array) -> jax.Array:
        rel = x - center
        radial = jnp.linalg.norm(rel, axis=-1)
        t = jnp.clip(2 * radial / radius - 1, 0, 1)
        cutoff = jnp.prod((1 - t) ** 3 * (1 + 3 * t + 6 * t * t))
        d = jnp.linalg.norm(x[:, None] - atoms, axis=-1)[None, :, None, :]
        u = 1 / (1 + screening[:, None] * d)
        orbitals = jnp.exp((-charge * d * u - widths[:, None] * d * (1 - u)).sum(-1))
        r = jnp.linalg.norm(x[ei] - x[ej], axis=-1)
        v = 1 / (1 + pair_screen[:, None] * r)
        jastrow = jnp.exp(
            (cusp_pair * r * v - pair_width[:, None] * r * (1 - v)).sum(1) + weight
        )
        # Antisymmetric spatial determinants in each fixed-spin block.
        up, down = orbitals[:, :spins, :spins], orbitals[:, spins:, :spins]
        cu, cd = determinant(up), determinant(down)

        # Expand the determinant along the active orbital. Each term can then
        # have its own smooth radial readout while retaining exchange symmetry.
        active = jnp.concatenate(
            (
                _last_column_cofactors(up) * cd[:, None],
                _last_column_cofactors(down) * cu[:, None],
            ),
            axis=1,
        )
        active *= (jastrow * cutoff)[:, None] * orbitals[:, :, -1]
        t = radial[:, None] / radius
        # One Bernstein polynomial is redundant with the ungated term.
        gates = (binomial * t**powers * (1 - t) ** (degree - powers))[:, 1:]
        components = rel[:, indices]
        base = components.T @ active.T
        local = jnp.einsum("ia,wi,ip->awp", components, active[:gated], gates)
        return jnp.concatenate((base, local.reshape(len(axes), -1)), axis=1)

    def row(x: jax.Array, weight: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def inner(y: jax.Array) -> jax.Array:
            return jnp.concatenate(
                (amplitude(y, weight) * features(y), correlated(y, weight)), axis=-1
            )

        def second(d: jax.Array) -> jax.Array:
            return jax.jvp(lambda y: jax.jvp(inner, (y,), (d,))[1], (x,), (d,))[1]

        lap = jax.lax.fori_loop(
            0,
            len(directions),
            lambda i, s: s + second(directions[i]),
            jnp.zeros((len(axes), columns), dtype=x.dtype),
        )
        return amplitude(x, weight), inner(x), lap

    return jax.jit(jax.vmap(row))
