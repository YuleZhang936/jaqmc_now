# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare weighted divergence controls against derivatives before weighting."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.divergence import divergences


def test_signed_divergences() -> None:
    atoms = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    charges = np.array([3.0, 1.0])
    x = np.random.default_rng(92).normal(size=(3, 2, 3))
    x[0, 0, 0] = x[0, 1, 0]
    weights = np.array([0.1, 3.0, 0.8])

    def fields(y: jax.Array) -> jax.Array:
        return jnp.exp(-0.3 * jnp.sum(y**2)) * jnp.stack(
            (y[0, 0] - y[1, 0], y[0, 2] - y[1, 2])
        )

    def vectors(y: jax.Array) -> jax.Array:
        v = fields(y)
        products = jnp.outer(v, v)[np.tril_indices(2)]
        blocks = []
        for a, charge in enumerate(charges):
            q = y - atoms[a]
            rates = charge * 2.0 ** np.arange(-4, 4)
            if a == 0:
                rates = np.r_[0.0, rates]
            f = jnp.exp(-jnp.linalg.norm(q, axis=1)[:, None] * rates)
            for b in (jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0]), q.shape), q):
                for factor in (f, q[:, 2:] * f):
                    blocks.append(
                        jnp.einsum("ij,ir,k->rkij", b, factor, products).reshape(
                            -1, y.size
                        )
                    )
        return jnp.concatenate(blocks)

    with jax.enable_x64():
        v = np.asarray(jax.vmap(fields)(jnp.asarray(x)))
        g = (
            np.asarray(jax.vmap(jax.jacfwd(fields))(x))
            .reshape(len(x), 2, -1)
            .transpose(0, 2, 1)
        )
        jac = jax.vmap(jax.jacfwd(vectors))(x)
        expected = np.trace(np.asarray(jac).reshape(len(x), -1, 6, 6), axis1=2, axis2=3)
        result = divergences(
            x, atoms, charges, v * weights[:, None], g * weights[:, None, None], 2
        )
        np.testing.assert_allclose(
            result, expected * weights[:, None] ** 2, atol=1e-12, rtol=1e-11
        )
