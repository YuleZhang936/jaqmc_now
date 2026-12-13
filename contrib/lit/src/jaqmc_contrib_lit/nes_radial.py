# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Correlated opposite-spin replacements for frozen molecular determinants."""

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc_contrib_lit.network import determinant


def last_row_cofactors(block: jax.Array) -> jax.Array:
    """Return signed minors of the last orbital, including at determinant nodes."""
    n = len(block)
    if n == 1:
        return jnp.ones(1, dtype=block.dtype)
    indices = np.arange(n)
    omit = np.array([indices[indices != i] for i in indices])
    minors = jnp.moveaxis(block[:-1, omit], 1, 0)
    return jnp.asarray((-1) ** (n - 1 + indices)) * determinant(minors)


def molecular_powers(core: float, order: int) -> tuple[jax.Array, jax.Array]:
    """Return ground and response tuples for multicenter radial products."""
    # (a, b, n, m, k, outer_power, h, v) specify the two exponents, powers of mean
    # distances and pair distance, distance variances and vector choice.
    even = [
        (a, core, n, m, 0, 0, h, 0)
        for a in (core, core / 2)
        for n in range(2, order + 3)
        for m, h in ((0, 0), (1, 0), (0, 1))
    ]
    ionic = [(m, 0) for m in range(order + 1)]
    ionic.extend((m, 1) for m in range(order - 1))
    if order >= 3:
        ionic.append((0, 2))
    odd = [
        (2 * core / 2**j, core, n, m, 0, 0, h, 0)
        for j in range(6)
        for n in range(order + 2)
        for m, h in ionic
    ]
    for v in (0, 1):
        for n in range(order + 1):
            for m in range(order + 1 - n):
                for k in range(order + 1 - n - m):
                    for outer_power, h in ((0, 0), (1, 0), (0, 1)):
                        if n + m + k + 2 * (outer_power + h) <= order:
                            odd.append((core, core, n, m, k, outer_power, h, v))
    return jnp.asarray(even), jnp.asarray(list(dict.fromkeys(odd)))


class RadialComplement:
    """Charge-centered pair products multiplied by the spectator minors."""

    def __init__(
        self, atoms: jax.Array, charges: jax.Array, spins: tuple[int, int], order: int
    ) -> None:
        self.atoms = atoms
        self.weights = charges / charges.sum()
        self.center = self.weights @ atoms
        up, down = spins
        i, j = np.indices((up, down)).reshape(2, -1)
        self.i = jnp.asarray(np.r_[i, j + up])
        self.j = jnp.asarray(np.r_[j + up, i])
        core = float(self.weights @ charges)
        if len(atoms) > 1:
            self.even, self.odd = molecular_powers(core, order)
            return
        rates = [core / 2**j for j in range(6)]
        self.even = jnp.asarray(
            [(a, core, n, 0, 0) for a in rates[1:3] for n in range(2, order + 2)]
        )
        odd = [(a, core, n, 0, 0) for a in rates for n in range(order + 2)]
        for a, b in ((core / 2, core), (core, core / 2), (core / 4, core)):
            for degree in range(1, order + 1):
                for n in range(degree + 1):
                    for m in range(degree - n + 1):
                        odd.append((a, b, n, m, degree - n - m))
        self.odd = jnp.asarray(list(dict.fromkeys(odd)))

    def evaluate(
        self, x: jax.Array, minors: jax.Array, axes: jax.Array | None = None
    ) -> jax.Array:
        """Return scalar or Cartesian pair replacements summed over spin assignments."""
        powers = self.even if axes is None else self.odd
        a, b, n, m, k = powers[:, :5].T
        d = jnp.linalg.norm(x[:, None] - self.atoms, axis=2)
        mean = (d @ self.weights)[:, None]
        outer, inner = a * mean[self.i], b * mean[self.j]
        u = jnp.linalg.norm(x[self.i] - x[self.j], axis=1)[:, None]
        f = jnp.exp(-outer - inner) * outer**n * inner**m * u**k
        f *= jnp.tile(minors, 2)[:, None]
        if len(self.atoms) > 1:
            outer_power, h, vector = powers[:, 5:].T
            spread = ((d - mean) ** 2 @ self.weights)[:, None]
            f *= jnp.where(outer_power == 1, spread[self.i], 1.0)
            t = spread[self.j]
            f *= jnp.where(h == 1, t, jnp.where(h == 2, t**2, 1.0))
        if axes is None:
            return f.sum(0)
        cartesian = (x - self.center)[self.i][:, axes].T @ f
        if len(self.atoms) > 1:
            moment = ((d - mean) * self.weights) @ (self.atoms - self.center)
            angular = moment[self.i][:, axes].T @ f
            cartesian = jnp.where(vector == 0, cartesian, angular)
        return cartesian.ravel()
