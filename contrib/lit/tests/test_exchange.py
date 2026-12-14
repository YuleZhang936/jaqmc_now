# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exchange signs, exact kinetic terms and a pole-subtracted source."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.defect import refine_defect
from jaqmc_contrib_lit.exchange import action, environments, initialize
from jaqmc_contrib_lit.mode_fit import transport_modes
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.orbital import Ritz
from scipy import linalg


@pytest.mark.parametrize("n", [2, 3])
def test_antisymmetric_tangents(n: int) -> None:
    """Check the product action against direct differentiation including the core."""
    with jax.enable_x64():
        atoms = jnp.zeros((1, 3)) if n == 2 else jnp.array([[0.0, 0, 0], [0, 0, 1.2]])
        charges = jnp.array([4.0]) if n == 2 else jnp.array([3.0, 3.0])
        net = CoulombHamiltonian((n, n), atoms, charges, -7.0)
        x = jnp.asarray(np.random.default_rng(55).normal(size=(2 * n, 3)) * 0.4)
        weights = jnp.asarray(initialize(np.asarray(charges), 37, 3))
        f = environments(net, 2)

        def values(y: jax.Array) -> jax.Array:
            log, h, u = f(y)
            return (u.T @ jnp.exp(h @ weights + log[:, None])).ravel()

        evaluate = jax.jit(lambda y: action(net, f, y, weights))
        v, w = evaluate(x)
        expected = np.stack(net.action(values, x))
        scale = np.max(abs(expected), axis=1, keepdims=True)
        np.testing.assert_((scale > 0).all())
        actual = np.stack((v, w)) / scale
        np.testing.assert_allclose(actual, expected / scale, atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(
            np.stack(evaluate(x.at[:2].set(x[1::-1]))) / scale, -actual, atol=1e-10
        )
        np.testing.assert_allclose(
            np.stack(evaluate(jnp.roll(x, n, 0))) / scale, actual, atol=1e-10
        )
        if n == 2:
            np.testing.assert_allclose(evaluate(-x), -np.stack((v, w)), atol=1e-12)


def test_effective_drive() -> None:
    """Keep the full dipole constraint while solving a reduced physical source."""
    rng = np.random.default_rng(21)
    v, w = rng.normal(size=(2, 40, 9))
    z = np.linspace(0.1, 0.3, 11) + 0.003j
    c = rng.normal(size=(9, len(z))) + 1j * rng.normal(size=(9, len(z)))
    drive = np.r_[1, -0.2, 1.6, np.zeros(6)]
    trial = np.eye(9)[:, 3:]
    step = next(
        refine_defect(
            c,
            trial,
            v.T @ v,
            v.T @ w,
            w.T @ w,
            z,
            np.arange(0, len(z), 2),
            drive=drive,
            penalty=0.4,
            width=6,
            rounds=1,
        )
    )
    d = trial @ linalg.null_space(v[:, :1].T @ v @ trial)
    delta = step.directions @ step.amplitudes
    np.testing.assert_allclose(v[:, 0] @ v @ delta, 0, atol=1e-11)
    for i, shift in enumerate(z):
        a = w - shift * v
        design = np.vstack((a @ d, 0.4 * v @ d))
        target = np.r_[v @ drive - a @ c[:, i], np.zeros(len(v))]
        expected = d @ np.linalg.lstsq(design, target, rcond=None)[0]
        np.testing.assert_allclose(delta[:, i], expected, atol=1e-11)


def test_locked_transport() -> None:
    """Preserve every anchored overlap, modal Gram and residue under rescaling."""
    rng = np.random.default_rng(33)
    v = rng.normal(size=(40, 12))
    u, delta, anchors = rng.normal(size=(3, 12, 2))
    initial = Ritz(np.array([0.1, 0.2]), u, np.array([[0.5], [0.7]]))
    updated = transport_modes(initial, u + delta, anchors, v.T @ v)
    np.testing.assert_allclose(updated.energy, initial.energy)
    np.testing.assert_allclose(updated.dipoles, initial.dipoles)
    prior = v @ np.column_stack((anchors, u))
    current = v @ np.column_stack((anchors, updated.vectors))
    np.testing.assert_allclose(prior.T @ prior, current.T @ current, atol=1e-10)
    assert np.linalg.norm(prior - current) > 1
    scaled = transport_modes(initial, u + delta, anchors, 532 * (v.T @ v))
    np.testing.assert_allclose(scaled.vectors, updated.vectors, atol=1e-12)
