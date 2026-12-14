# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare the cached neural correction with direct action and exchange."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.mode_network import (
    corrections,
    environments,
    hidden_layer,
    initialize,
    products,
)
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.product_response import action_with_gradients


def test_signed_mode_network_matches_direct_differentiation_at_node() -> None:
    with jax.enable_x64():
        atoms = jnp.array([[0.0, 0.0, -0.75], [0.0, 0.0, 2.25]])
        charges = jnp.array([3.0, 1.0])
        net = CoulombHamiltonian((2, 2), atoms, charges, -7.9)
        r = jnp.asarray(np.random.default_rng(32).normal(size=(4, 3)))
        r = r.at[0, 2].set(-r[1:, 2].sum())

        def anchors(x: jax.Array) -> jax.Array:
            value = (
                (x[0, 0] - x[1, 0]) * (x[2, 0] - x[3, 0]) * jnp.exp(-0.1 * (x**2).sum())
            )
            return value * jnp.stack((jnp.array(1.0), x[:, 2].sum(), x[:, 1].sum()))

        features = environments(r, atoms, charges, 2)
        w, b, u, c, readout = initialize(13, features.shape[-1], 2, 8)
        readout = jnp.asarray(np.random.default_rng(1).normal(size=readout.shape))
        params = w, b, u, c, readout

        def direct(x: jax.Array) -> jax.Array:
            f = environments(x, atoms, charges, 2)[:, 0]
            a = jnp.sin(f @ w + b)
            f1, f2 = jnp.split(u, 2)
            h = jnp.sin(a @ f1 + a.mean(0) @ f2 + c)
            return 0.01 * (anchors(x) @ (h.mean(0) @ readout).reshape(3, 2))

        v, h, g = action_with_gradients(net, anchors, r, 3)
        np.testing.assert_allclose(v[1], 0, atol=1e-15)
        expected = net.action(direct, r)
        value, action = corrections(params, features[None], v[None], h[None], g[None])
        np.testing.assert_allclose(value[0], expected[0], atol=1e-11)
        np.testing.assert_allclose(action[0], expected[1], atol=1e-11)
        np.testing.assert_allclose(
            direct(r[jnp.array([1, 0, 2, 3])]), -value[0], atol=1e-11
        )
        assert abs(value[0, 0]) > 1e-7
        layer = hidden_layer(params, features[None])
        for raw, known in zip(
            products(layer, v[None], h[None], g[None]), expected, strict=True
        ):
            result = 0.01 * jnp.einsum("ih,hij->j", raw[0], readout.reshape(8, 3, 2))
            np.testing.assert_allclose(result, known, atol=1e-11)
