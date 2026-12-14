# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Verify the factorization against direct neutral Laplacians."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.radial_channels import channel_waves, spectator_action


def test_ionic_products() -> None:
    """Test signs, energy offset, higher waves and tensor derivatives together."""
    with jax.enable_x64():
        atoms = jnp.array([[0.0, 0, -0.75], [0, 0, 2.25]])
        charges = jnp.array([3.0, 1])
        ion = CoulombHamiltonian((2, 1), atoms, charges, -7.8)
        parent = CoulombHamiltonian((2, 2), atoms, charges, -8.1)
        rows = jnp.array([[2, 3, 1], [2, 3, 0], [0, 1, 3], [0, 1, 2]])
        signs = jnp.array([1, -1, 1, -1])
        x = jnp.asarray(np.random.default_rng(4).normal(size=(4, 3)))
        k = jnp.array([0.2, 0.6, 1.3])

        def readout(y: jax.Array) -> jax.Array:
            s = (y[0, 0] - y[1, 0]) * jnp.exp(-0.07 * (y**2).sum())
            return s * jnp.concatenate((jnp.ones(1), y.sum(0)))

        def fields(y: jax.Array) -> tuple[jax.Array, jax.Array]:
            v, w = spectator_action(ion, readout, y, rows, signs, parent.shift)
            return channel_waves(y, v, w, k, gate=2, cutoff=3, maximum=3, scalars=1)

        def direct(y: jax.Array) -> jax.Array:
            q = jax.vmap(readout)(y[rows]) * signs[:, None]
            r2 = (y**2).sum(1)
            d = jnp.sqrt(1 + r2)
            z = y[:, 2]
            angular = jnp.stack(
                (
                    q[:, 0],
                    q[:, 0] * z / d,
                    q[:, 0] * (3 * z**2 - r2) / d**2,
                    q[:, 0] * (5 * z**3 - 3 * z * r2) / d**3,
                    q[:, 3],
                    (3 * z * (q[:, 1:] * y).sum(1) - r2 * q[:, 3]) / d**2,
                )
            )
            radial = (
                (1 - jnp.exp(-((d / 2) ** 4)))
                * jnp.maximum(0, 1 - (d / 3) ** 8) ** 3
                / d
            )
            return (angular * radial) @ jnp.sin(d[:, None] * k)

        actual = jax.jit(fields)(x)
        expected = parent.action(direct, x)
        np.testing.assert_allclose(actual, expected, atol=1e-11)
        np.testing.assert_allclose(
            fields(x.at[:2].set(x[1::-1])), -np.stack(expected), atol=1e-11
        )
