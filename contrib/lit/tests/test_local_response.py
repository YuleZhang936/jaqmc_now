# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check local scalar and vector corrections on signed electronic fields."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.local_response import local_products, pair_exponents
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.product_response import action_with_gradients


def test_local_products_match_direct_laplacian_and_exchange() -> None:
    rng = np.random.default_rng(55)
    x = rng.normal(size=(8, 4, 3))
    atoms = np.array([[0.0, 0.0, -1.5], [0.0, 0.0, 1.5]])
    charges = np.array([3.0, 1.0])
    x[0, 0] = x[0, 3] + [1e-4, 0, 0]
    x[1, 1] = atoms[1] + [0, 1e-4, 0]
    x[2, 0, 0] = x[2, 1, 0]
    axis = 2
    with jax.enable_x64():
        h = CoulombHamiltonian((2, 2), jnp.asarray(atoms), jnp.asarray(charges), -8.0)

        def anchor(y: jax.Array) -> jax.Array:
            g = (
                (y[0, 0] - y[1, 0])
                * (y[2, 1] - y[3, 1])
                * jnp.exp(-0.1 * (y * y).sum())
            )
            return g * jnp.stack(
                (jnp.ones(()), y[:, axis].sum(), (y[:, axis] ** 3).sum())
            )

        def direct(y: jax.Array) -> jax.Array:
            base = anchor(y)
            i, j = np.where(~np.eye(4, dtype=bool))
            scalars = []
            vectors = []
            for atom, z in zip(atoms, charges, strict=True):
                q = y - atom
                r = jnp.linalg.norm(q, axis=1)
                for same in (False, True):
                    keep = ((i < 2) == (j < 2)) == same
                    a, b = i[keep], j[keep]
                    d = jnp.linalg.norm(y[a] - y[b], axis=1)
                    rates, mask = pair_exponents(float(z), same)
                    value = jnp.exp(-jnp.stack((r[a], r[b], d), axis=1) @ rates)
                    scalars.append(jnp.outer(base[1:], value[:, mask].sum(0)).ravel())
                    vectors.append(base[0] * (q[a, axis] @ value))
            return jnp.concatenate((*scalars, *vectors))

        fields = jax.jit(jax.vmap(lambda y: action_with_gradients(h, anchor, y, 3)))
        v, w, g = fields(x)
        expected = jax.jit(jax.vmap(lambda y: h.action(direct, y)))(x)
        got = local_products(
            x, atoms, charges, 2, np.asarray(v), np.asarray(w), np.asarray(g), axis
        )
        assert got[2] == 264
        np.testing.assert_allclose(got[:2], expected, rtol=1e-10, atol=2e-10)
        flipped = x[:, [1, 0, 2, 3]]
        v, w, g = fields(flipped)
        other = local_products(
            flipped,
            atoms,
            charges,
            2,
            np.asarray(v),
            np.asarray(w),
            np.asarray(g),
            axis,
        )
        np.testing.assert_allclose(
            other[:2], -np.asarray(expected), rtol=1e-10, atol=2e-10
        )
