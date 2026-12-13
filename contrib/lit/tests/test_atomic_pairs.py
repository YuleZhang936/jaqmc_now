# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check radial reduction and strong response readouts in independent coordinates."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.atomic_pairs import (
    pair_fields,
    pair_quadrature,
    pair_scramble,
    scalar_readout,
)
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.perimetric import pair_rates
from jaqmc_contrib_lit.residual_fit import fit_residual, resolve_fields


@pytest.mark.parametrize("inverse_mass", [0.0, 1 / 7294.29954171])
def test_integrated_actions_against_cartesian_differentiation(
    inverse_mass: float,
) -> None:
    with jax.enable_x64():
        atoms = jnp.zeros((1, 3))
        charges = jnp.array([2.0])
        h = CoulombHamiltonian((1, 1), atoms, charges)
        layer = PacketNetwork(atoms, charges, h.spins, 18, 931, perimetric=True)
        x = jnp.array([[0.7, 0.0, 0.0], [-0.4, 0.8, 0.0]])
        radii = np.linalg.norm(x, axis=1)
        geometry = (
            np.array([[radii[0]]]),
            np.array([[radii[1]]]),
            np.array([[np.linalg.norm(x[0] - x[1])]]),
            np.ones((1, 1)),
        )

        def fields(y: jax.Array) -> jax.Array:
            scalar = layer.evaluate(y, jnp.ones(1))
            vector = layer.evaluate(y, jnp.ones(1), jnp.arange(2))
            return jnp.concatenate((scalar, vector / jnp.sqrt(3.0)))

        v, w = jax.jit(lambda y: h.action(fields, y))(x)
        if inverse_mass:
            translated = jax.jacfwd(jax.jacfwd(lambda y: fields(x + y)))
            w -= (
                0.5
                * inverse_mass
                * jnp.trace(translated(jnp.zeros(3)), axis1=1, axis2=2)
            )
        f, g = pair_fields(
            geometry,
            pair_rates(12, 931, scalar=True),
            2.0,
            scalar=True,
            inverse_mass=inverse_mass,
        )
        p, q = pair_fields(
            geometry,
            pair_rates(18, 931, scalar=False),
            2.0,
            scalar=False,
            inverse_mass=inverse_mass,
        )
        np.testing.assert_allclose(
            np.r_[f.ravel(), p.ravel()], v, rtol=1e-10, atol=1e-13
        )
        np.testing.assert_allclose(
            np.r_[g.ravel(), q.ravel()], w, rtol=1e-10, atol=1e-13
        )


def test_pair_rules_integrate_product_and_electron_repulsion() -> None:
    # For two normalized hydrogenic 1s orbitals the repulsion is 5Z/8.
    for geometry, tol in ((pair_quadrature(10), 1e-7), (pair_scramble(15, 24), 0.01)):
        v, w = pair_fields(geometry, np.array([[2.0, 2.0, 4.0]]), 2.0, scalar=True)
        norm = np.linalg.norm(v) * 4 / np.pi
        energy, c = scalar_readout(v, w, 1e-10)
        assert norm == pytest.approx(1, abs=tol)
        assert energy == pytest.approx(-4 + 1.25, abs=tol)
        assert np.linalg.norm(v @ c) == pytest.approx(1.0)


def test_shifted_residual_keeps_nearly_dependent_fields() -> None:
    rng = np.random.default_rng(43)
    v, w = rng.normal(size=(2, 33, 4))
    source = rng.normal(size=33)
    transform = np.eye(4)
    transform[:, 3] = [1, 0, 0, 2e-9]
    z = np.array([0.05 + 0.003j, 0.17 + 0.003j, 0.54 + 0.003j])
    coefficients, rank = fit_residual(v @ transform, w @ transform, source, z)
    assert rank == 4
    for shift, c in zip(z, coefficients.T, strict=True):
        direct = np.linalg.lstsq(w - shift * v, source, rcond=None)[0]
        np.testing.assert_allclose(transform @ c, direct, rtol=2e-5, atol=1e-7)
    assert resolve_fields(v @ transform, w @ transform, 1e-5).shape == (4, 3)
    with pytest.raises(ValueError, match="Empty"):
        resolve_fields(v * 0, w * 0, 1e-8)
