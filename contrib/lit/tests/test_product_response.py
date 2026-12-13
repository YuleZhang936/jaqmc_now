# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare cached product actions with direct differentiation and fitting."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.product_response import (
    Correlations,
    ProductFit,
    action_with_gradients,
)


def test_product_actions_match_coordinate_differentiation() -> None:
    rng = np.random.default_rng(784)
    x = rng.normal(size=(12, 4, 3))
    x[0, 0] = x[0, 2] + [1e-4, 0, 0]
    atoms = np.array([[0, 0, 0], [0, 0, 3.0]])
    charges = np.array([3.0, 1.0])
    f = Correlations.radial(x, atoms, charges, 2)
    params = rng.normal(size=(f.value.shape[1], 5))
    with jax.enable_x64():
        net = CoulombHamiltonian((2, 2), jnp.asarray(atoms), jnp.asarray(charges), -8.0)

        def anchor(y: jax.Array) -> jax.Array:
            return jnp.sin(y[0, :2] - y[1, :2]) * jnp.exp(-0.2 * (y * y).sum())

        def reference(y: jax.Array) -> jax.Array:
            rates = 2.0 ** jnp.arange(-3, 3)
            r = jnp.linalg.norm(y[:, None] - net.atoms, axis=-1) * net.charges
            i, j = np.tril_indices(4, -1)
            ee = jnp.linalg.norm(y[i] - y[j], axis=-1) * 2
            opposite = (i < 2) != (j < 2)
            raw = jnp.concatenate(
                (
                    jnp.exp(-r[..., None] * rates).sum(0).ravel(),
                    jnp.exp(-ee[opposite, None] * rates).sum(0),
                    jnp.exp(-ee[~opposite, None] * rates).sum(0),
                )
            )
            hidden = jnp.sin(raw @ params[:-1] + params[-1])
            return anchor(y)[0] * jnp.concatenate((raw, hidden))

        v, w, g = jax.jit(jax.vmap(lambda y: action_with_gradients(net, anchor, y, 1)))(
            x
        )
        ref = jax.jit(jax.vmap(lambda y: net.action(reference, y)))(x)
        actual = f.products(
            np.asarray(v[:, 0]), np.asarray(w[:, 0]), np.asarray(g[:, :, 0]), params
        )
        np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=1e-10)
        other = Correlations.radial(x[:, [1, 0, 2, 3]], atoms, charges, 2)
        np.testing.assert_allclose(other.value, f.value)
        np.testing.assert_allclose(other.kinetic, f.kinetic)


def test_product_fit_includes_overlap_and_optimized_readout_gradient() -> None:
    rng = np.random.default_rng(91)
    x = rng.normal(size=(217, 2, 3))
    f = Correlations.radial(x, np.zeros((1, 3)), np.array([2.0]), 1)
    u = rng.normal(size=len(x))
    a = 0.7 * u + rng.normal(size=len(x))
    g = rng.normal(size=(len(x), 6))
    p = rng.normal(size=(f.value.shape[1], 8))
    fit = ProductFit(f, u, a, g, 0.7)
    value, grad = fit.objective(p.ravel())
    # Independent augmented least squares after exact projection off u.
    b, w = f.products(u, a, g, p)
    change = b - u[:, None] * ((u @ b) / (u @ u))
    np.testing.assert_allclose(u @ change, 0, atol=1e-12)
    h = w - a[:, None] * ((u @ b) / (u @ u)) - 0.7 * change
    design = np.vstack((h, 0.01 * np.linalg.norm(u) * np.eye(h.shape[1])))
    rhs = np.r_[a - 0.7 * u, np.zeros(h.shape[1])]
    c = np.linalg.lstsq(design, -rhs, rcond=None)[0]
    np.testing.assert_allclose(
        value, np.linalg.norm(design @ c + rhs) ** 2 / (rhs @ rhs)
    )
    d = rng.normal(size=p.size)
    eps = 1e-5
    fd = (
        fit.objective(p.ravel() + eps * d)[0] - fit.objective(p.ravel() - eps * d)[0]
    ) / (2 * eps)
    assert abs(fd) > 1e-6
    np.testing.assert_allclose(grad @ d, fd, rtol=1e-5)
    exact = ProductFit(f, u, 0.7 * u, g, 0.7)
    value, grad = exact.objective(p.ravel())
    np.testing.assert_equal(value, 0.0)
    np.testing.assert_array_equal(grad, np.zeros(p.size))
