# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Optical sphere solves and signed neutral product functions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.exchange import action, environments, product_weights
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.optical import optical_correction


@pytest.mark.parametrize("paired", [False, True])
def test_optical_minimum(paired: bool) -> None:
    """Check feasibility and a global optimality certificate using direct rows."""
    rng = np.random.default_rng(417)
    z = np.linspace(0.2, 1, 9) + 0.02j
    h = np.diag(np.linspace(-1.0, 1.7, 30))
    b = rng.normal(size=(len(h), 7))
    source = b[:, 0]
    parent = b[:, :2]
    trial = b[:, 2:]
    c = 0.01 * (rng.normal(size=(2, len(z))) + 1j * rng.normal(size=(2, len(z))))
    x = parent @ c
    w = h @ b
    model = ReducedDefect.from_grams(c, np.stack((b.T @ b, b.T @ w, w.T @ w)), z)
    gap = (abs(x) ** 2).sum(0) - (source @ x).imag / z.imag
    a, lam = optical_correction(
        model, z, trial.T @ x, trial.T @ source, gap * int(not paired), penalty=0.03
    )
    wave = x + trial @ a
    np.testing.assert_allclose(
        (abs(wave) ** 2).sum(0) - (source @ wave).imag / z.imag,
        gap * int(paired),
        atol=1e-10,
    )
    for i, u in enumerate(z):
        basis = h @ trial - u * trial
        r = h @ wave[:, i] - u * wave[:, i] - source
        grad = basis.conj().T @ r + 0.03**2 * trial.T @ (trial @ a[:, i])
        constraint = trial.T @ (wave[:, i] - 0.5j * source / u.imag)
        np.testing.assert_allclose(grad + lam[i] * constraint, 0, atol=2e-10)
        curvature = basis.conj().T @ basis + (0.03**2 + lam[i]) * trial.T @ trial
        assert np.linalg.eigvalsh(curvature)[0] >= -1e-10


def test_singular_optical_sphere() -> None:
    """The lowest action mode fills the radius even when its forcing vanishes."""
    z = np.array([0.25j, 0.25j])
    h = np.diag([0.0, 1.0])
    d = ReducedDefect(
        np.stack((np.eye(2), h, h)), np.array([[0, 0], [0.5j, 0.5j]]), np.ones(2)
    )
    a, lam = optical_correction(
        d, z, np.zeros((2, 2)), np.zeros(2), np.array([-1.0, 0]), penalty=0
    )
    np.testing.assert_allclose(abs(a[:, 0]) ** 2, [0.75, 0.25])
    np.testing.assert_allclose(a[:, 1], 0)
    np.testing.assert_allclose(lam[0], -(0.25**2))
    assert np.isposinf(lam[1])
    with pytest.raises(ValueError, match="infeasible"):
        optical_correction(d, z, np.zeros((2, 2)), np.zeros(2), np.ones(2), penalty=0)


@pytest.mark.parametrize("sites", [1, 2])
def test_neutral_products(sites: int) -> None:
    """Compare the signed layer with the direct four-electron Coulomb action."""
    with jax.enable_x64():
        atoms = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])[:sites]
        net = CoulombHamiltonian((2, 2), atoms, jnp.array([3.0, 1.0])[:sites], -7.0)
        inputs = environments(net, 2, tangent=False, products=True)
        weights = jnp.asarray(product_weights(np.asarray(net.charges), 2))
        rng = np.random.default_rng(77)
        x = jnp.asarray(rng.normal(size=(4, 3)) * 0.4)
        val, act = action(net, inputs, x, weights)
        c = jnp.asarray(rng.normal(size=val.shape))

        def field(y: jax.Array) -> jax.Array:
            log, features, prefactor = inputs(y)
            return (
                prefactor.T @ jnp.exp(log[:, None] + features @ weights)
            ).ravel() @ c

        np.testing.assert_allclose(
            np.array([val @ c, act @ c]), net.action(field, x), rtol=1e-10, atol=1e-12
        )
        switched = x[jnp.array([1, 0, 2, 3])]
        np.testing.assert_allclose(
            action(net, inputs, switched, weights), -jnp.stack((val, act)), atol=1e-11
        )
        if sites == 1:
            np.testing.assert_allclose(field(-x), -field(x))
