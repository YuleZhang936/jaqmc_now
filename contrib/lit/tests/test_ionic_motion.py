# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physical invariants of the contracted core and overlapping radial shells."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.ionic_motion import core_vectors, correlated_pair, exterior_waves
from jaqmc_contrib_lit.multipoles import pair_waves


def test_vector_readouts_preserve_spin_symmetry_and_cartesian_covariance() -> None:
    with jax.enable_x64():
        rng = np.random.default_rng(19)
        active = jnp.asarray(rng.normal(size=(3, 3)))
        core = jnp.asarray(rng.normal(size=(3, 4, 3)))
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        rotated = core_vectors(active @ rotation, core[:, [1, 0, 3, 2]] @ rotation)
        np.testing.assert_allclose(
            rotated, rotation.T @ core_vectors(active, core), atol=1e-14
        )


def test_pair_contracts_frozen_channel_and_preserves_exchange_sign() -> None:
    with jax.enable_x64():
        rng = np.random.default_rng(89)
        r = jnp.asarray(rng.normal(size=(4, 3)))
        active = jnp.array([[0, 2], [0, 3], [1, 2], [1, 3]])
        rows = active[::-1]
        weights = jnp.array([0.1, -0.5, -0.8, 1.3])
        c = jnp.asarray(rng.normal(size=(105, 2))).at[5:, 0].set(0)
        value = correlated_pair(r, active, rows, weights, c, 2)
        raw = pair_waves(r, active, weights, 2).reshape(2, 2, 5, 24)
        expected = np.einsum("abcd,c->abd", raw, c[:5, 0])
        np.testing.assert_allclose(value[:96], expected.ravel(), atol=1e-13)
        exchanged = correlated_pair(
            r[jnp.array([1, 0, 2, 3])], active, rows, -jnp.roll(weights, 2), c, 2
        )
        np.testing.assert_allclose(exchanged, -value, atol=1e-13)
        # Exchanging spin blocks swaps both assignments and core spin labels.
        flipped = correlated_pair(
            jnp.roll(r, 2, axis=0), active, rows, weights[jnp.array([0, 2, 1, 3])], c, 2
        )
        np.testing.assert_allclose(flipped, value, atol=1e-13)


def test_shells_have_compact_support_and_two_continuous_derivatives() -> None:
    with jax.enable_x64():
        radius = 16.0
        k = jnp.arange(1, 4) * jnp.pi / radius

        def waves(d: jax.Array) -> jax.Array:
            relative = jnp.array([[0.0, 0.0, jnp.sqrt(d * d - 1)]])
            return exterior_waves(relative, jnp.ones(1), 2, k, radius, 3)

        for shell in range(2):
            left = radius * (shell + 1) / 2
            for point in (left - 1, left, left + radius, left + radius + 1):
                for operator in (
                    waves,
                    jax.jacfwd(waves),
                    jax.jacfwd(jax.jacfwd(waves)),
                ):
                    np.testing.assert_allclose(
                        operator(jnp.asarray(point))[shell], 0, atol=1e-13
                    )
            mid = left + radius / 2
            expected = np.sqrt(1 - 1 / mid**2) ** np.arange(4) / mid
            np.testing.assert_allclose(
                waves(jnp.asarray(mid))[shell].reshape(4, 3)[:, 0], expected
            )
