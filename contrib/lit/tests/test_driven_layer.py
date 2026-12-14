# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Driven feature training and propagation of the resulting mode corrections."""

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.driven_layer import projected_loss
from jaqmc_contrib_lit.exchange import action, environments, initialize
from jaqmc_contrib_lit.mode_fit import couple_modes
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.orbital import Ritz
from scipy import linalg


def test_projection_gradient() -> None:
    """Compare differentiation through a complex solve with real-space least squares."""
    rng = np.random.default_rng(12)
    v, w, dv, dw = rng.normal(size=(4, 51, 7))
    r = rng.normal(size=(51, 3)) + 1j * rng.normal(size=(51, 3))
    z = np.array([0.13, 0.35, 0.71]) + 1j * np.array([0.003, 0.08, 0.1])

    def direct(step: float) -> np.ndarray:
        u = v + step * dv
        result = []
        for i, shift in enumerate(z):
            a = np.vstack((w + step * dw - shift * u, 0.25 * u))
            a = np.vstack((a, 0.01 * np.diag(np.linalg.norm(a, axis=0))))
            b = np.pad(r[:, i], (0, len(a) - len(r)))
            result.append(linalg.lstsq(a, b)[1])
        return np.array(result)

    with jax.enable_x64():

        def loss(x: jax.Array) -> jax.Array:
            return projected_loss(
                v + x * dv,
                w + x * dw,
                jnp.asarray(z),
                jnp.asarray(r),
                penalty=0.25,
                ridge=1e-4,
            )

        value, grad = jax.jvp(loss, (jnp.array(0.0),), (jnp.array(1.0),))
        np.testing.assert_allclose(value, direct(0.0), rtol=1e-12)
        np.testing.assert_allclose(
            grad, (direct(1e-5) - direct(-1e-5)) / 2e-5, rtol=1e-7, atol=1e-8
        )


def test_contact_derivative() -> None:
    """Differentiate the full Coulomb action with respect to a learned contact slope."""
    with jax.enable_x64():
        net = CoulombHamiltonian((2, 2), jnp.zeros((1, 3)), jnp.array([4.0]), -14.0)
        x = jnp.asarray(np.random.default_rng(733).normal(size=(4, 3)))
        w = jnp.pad(jnp.asarray(initialize(np.array([4.0]), 7, 2)), ((0, 10), (0, 0)))
        f = environments(net, 2, learn_slopes=True)
        original = action(net, environments(net, 2), x, w[:-10])
        np.testing.assert_allclose(
            action(net, f, x, w), original, rtol=1e-11, atol=1e-16
        )
        w = w.at[-1, 1].set(0.33)
        pure = environments(net, 2, tangent=False, learn_slopes=True)

        def evaluate(t: float) -> np.ndarray:
            return np.stack(action(net, pure, x, w.at[-1, 1].add(t)))

        np.testing.assert_allclose(
            np.stack(action(net, f, x, w))[:, -1],
            ((evaluate(1e-5) - evaluate(-1e-5)) / 2e-5)[:, 1],
            rtol=1e-7,
            atol=1e-15,
        )


def test_joint_ritz() -> None:
    """Recover the variational spectrum of independently relaxed fields."""
    rng = np.random.default_rng(433)
    h = rng.normal(size=(13, 13))
    h = (h + h.T) / 8
    h[1:4, 1:4] = np.diag([0.15, 0.34, 0.43])
    basis = np.column_stack((rng.normal(size=13), np.eye(13)))
    s = basis.T @ basis
    t = basis.T @ h @ basis
    k = (h @ basis).T @ (h @ basis)
    eye = np.eye(len(s))
    u = eye[:, 2:5]
    old = Ritz(h.diagonal()[1:4], u, u.T @ s[:, :1])
    candidates = eye[:, 5:] + eye[:, 1:5] @ rng.normal(size=(4, 9))
    result = couple_modes(
        old, candidates, eye[:, 1:2], np.stack((s, t, k)), penalty=0.25
    )
    vec = basis @ result.vectors
    np.testing.assert_allclose(vec.T @ vec, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(vec.T @ h @ vec, np.diag(result.energy), atol=1e-12)
    np.testing.assert_allclose(vec.T @ basis[:, :1], result.dipoles, atol=1e-12)
    relaxed = []
    for i, e in enumerate(old.energy):
        shifted = h - e * np.eye(len(h))
        a = np.vstack((shifted[:, 4:], 0.25 * np.eye(9)))
        b = np.r_[shifted[:, 1 + i], np.zeros(9)]
        relaxed.append(
            np.r_[np.eye(4)[:, 1 + i], -np.linalg.lstsq(a, b, rcond=None)[0]]
        )
    q = linalg.orth(np.array(relaxed).T)
    np.testing.assert_allclose(q @ q.T, vec @ vec.T, atol=1e-12)
