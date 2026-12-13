# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Correlated radial complements for two-electron atomic NES response."""

import jax
import jax.numpy as jnp


class RadialComplement:
    """Symmetric even tail corrections and odd dipole channels about one nucleus."""

    def __init__(self, charge: float, order: int) -> None:
        core = charge
        rates = [core / 2**j for j in range(6)]
        # A quadratic zero keeps the tail correction flat at the origin.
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

    @staticmethod
    def products(y: jax.Array, powers: jax.Array) -> jax.Array:
        """Return products for both assignments of the diffuse and core electron."""
        a, b, n, m, k = powers.T
        r = jnp.linalg.norm(y, axis=1)[:, None]
        u = jnp.linalg.norm(y[0] - y[1])
        outer, inner = a * r, b * r[::-1]
        return jnp.exp(-outer - inner) * outer**n * inner**m * u**k

    def ground(self, y: jax.Array) -> jax.Array:
        return self.products(y, self.even).sum(0)

    def response(self, y: jax.Array, axes: jax.Array) -> jax.Array:
        return (y[:, axes].T @ self.products(y, self.odd)).ravel()
