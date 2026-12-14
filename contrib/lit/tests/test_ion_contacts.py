# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent tests of contact sampling and signed product actions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.exchange import action
from jaqmc_contrib_lit.ion_contacts import ion_log_density, product_layer, sample_ion
from jaqmc_contrib_lit.network import CoulombHamiltonian


@pytest.mark.parametrize(("sites", "diffuse"), [(1, 0.0), (2, 0.25)])
def test_ionic_contact_measure(sites: int, diffuse: float) -> None:
    """Integrate a known diffuse-core product and check the majority symmetry."""
    with jax.enable_x64():
        atoms = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])[:sites]
        net = CoulombHamiltonian((2, 1), atoms, jnp.array([3.0, 1.0])[:sites])
        x, logq = sample_ion(net, np.random.default_rng(120), 32768, diffuse=diffuse)
        np.testing.assert_allclose(
            logq, ion_log_density(net, x[:, [1, 0, 2]], diffuse=diffuse), atol=1e-11
        )
        r = np.linalg.norm(x - np.asarray(atoms)[[-1, 0, 0]], axis=2)
        rate = np.array([1.5, 6.0, 6.0])
        logp = (np.log(rate**3 / (8 * np.pi)) - r * rate).sum(1)
        w = np.exp(logp - logq)
        np.testing.assert_allclose(w.mean(), 1, atol=0.005)
        np.testing.assert_allclose(w @ r / len(x), 3 / rate, rtol=0.01)


@pytest.mark.parametrize("spins", [(2, 1), (3, 2)])
def test_ion_product_action(spins: tuple[int, int]) -> None:
    """Check the full Hamiltonian and exchange sign after contracting the products."""
    with jax.enable_x64():
        net = CoulombHamiltonian(
            spins,
            jnp.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]),
            jnp.array([3.0, 1.0]),
            -7.5,
        )
        env, weights = product_layer(net, 2)
        rng = np.random.default_rng(123)
        x = net.atoms[0] + 0.35 * jnp.asarray(rng.normal(size=(net.ne, 3)))
        w = jnp.asarray(weights)
        c = jnp.asarray(rng.normal(size=w.shape[1]))

        def field(y: jax.Array) -> jax.Array:
            g, h, p = env(y)
            return p[:, 0] @ jnp.exp(g[:, None] + h @ w) @ c

        result = jnp.stack(action(net, env, x, w))
        np.testing.assert_allclose(
            result @ c, net.action(field, x), rtol=1e-10, atol=1e-12
        )
        indices = np.arange(net.ne)
        indices[:2] = [1, 0]
        np.testing.assert_allclose(
            action(net, env, x[indices], w), -result, rtol=1e-9, atol=1e-12
        )
