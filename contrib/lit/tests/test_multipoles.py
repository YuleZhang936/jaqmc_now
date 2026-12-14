# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check the Cartesian harmonics and the spectator partition sum."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.multipoles import coupled_waves


def test_coupled_waves_exclude_active_electron_and_transform_as_dipoles() -> None:
    with jax.enable_x64():
        r = jnp.asarray(
            [[1.2, 0.4, -0.5], [2.1, -1.11, 0.09], [-0.4, 0.2, 1.0], [0.7, 0.4, 1.3]]
        )
        signs = jnp.asarray([0.13, 0.22, -0.9, 0.52])
        momenta = jnp.asarray([0.1, 0.2])

        def waves(y: jax.Array, weights: jax.Array, axis: int) -> jax.Array:
            return coupled_waves(y, weights, axis, momenta, 50.0, molecular=True)

        a = waves(r, signs, 2)
        np.testing.assert_allclose(waves(-r, signs, 2)[:2], a[:2])
        np.testing.assert_allclose(waves(-r, signs, 2)[2:], -a[2:])
        order = jnp.array([1, 0, 2, 3])
        np.testing.assert_allclose(waves(r[order], -signs[order], 2), -a, atol=1e-13)
        rotation = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))[0]
        expected = jnp.stack([waves(r, signs, i)[4:] for i in range(3)])
        np.testing.assert_allclose(
            waves(r @ rotation, signs, 2)[4:], rotation[:, 2] @ expected, atol=1e-13
        )
        y = jnp.zeros_like(r).at[0].set(r[0])
        only = jnp.array([1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(waves(y, only, 2)[4:], 0)
        grad = jax.jacfwd(lambda x: waves(x, only, 2))(y)
        assert np.isfinite(grad).all()


def test_regular_axial_waves_match_legendre_polynomials() -> None:
    from jaqmc_contrib_lit.multipoles import axial_waves
    from scipy.special import eval_legendre

    with jax.enable_x64():
        r = jnp.asarray([[0.1, -0.5, 1.1], [0.7, 1.9, -1.5]])
        weight = jnp.asarray([0.5, -1.2])
        k = jnp.asarray([0.09, 0.4])
        norm = np.linalg.norm(r, axis=1)
        d = np.sqrt(1 + norm**2)
        sine = (weight * (1 - (d / 45) ** 8) ** 3 / d)[:, None] * np.sin(d[:, None] * k)
        exact = np.stack(
            [
                2
                * (eval_legendre(degree, r[:, 2] / norm) * (norm / d) ** degree)
                @ sine
                for degree in range(2, 6)
            ]
        )

        def waves(x: jax.Array) -> jax.Array:
            return axial_waves(x, weight, 2, k, 45, 5)

        np.testing.assert_allclose(waves(r), exact.ravel(), atol=1e-14)
        hessian = jax.jacfwd(jax.jacfwd(waves))(jnp.zeros_like(r))
        assert np.isfinite(hessian).all()


def test_pair_dipole_is_exchange_symmetric_and_covariant() -> None:
    from jaqmc_contrib_lit.multipoles import pair_waves

    with jax.enable_x64():
        r = jnp.asarray(np.random.default_rng(71).normal(size=(4, 3)))
        active = jnp.array([[0, 2], [0, 3], [1, 2], [1, 3]])
        core = jnp.array([0.1, -0.5, -0.8, 1.3])
        waves = jnp.stack([pair_waves(r, active, core, i) for i in range(3)])
        rotation = np.linalg.qr(np.random.default_rng(123).normal(size=(3, 3)))[0]
        np.testing.assert_allclose(
            pair_waves(r @ rotation, active[:, ::-1], core, 1),
            rotation[:, 1] @ waves,
            atol=1e-13,
        )
        np.testing.assert_allclose(
            pair_waves(r[jnp.array([1, 0, 2, 3])], active, -jnp.roll(core, 2), 2),
            -waves[2],
            atol=1e-13,
        )
