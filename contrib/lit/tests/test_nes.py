# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physical identities for the NES ensemble and frozen derivative space."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import NESConfig
from jaqmc_contrib_lit.nes import NESNetwork, nes_energy, nes_score
from jaqmc_contrib_lit.nes_projection import ValidationFields, nes_projection
from jaqmc_contrib_lit.nes_sampling import GroundRoot, NESFields
from jaqmc_contrib_lit.nes_training import ordered_occupations

from jaqmc.app.molecule.config.atom import AtomBuilder


def test_joint_trace_and_covariance_gradient() -> None:
    rng = np.random.default_rng(111)
    with jax.enable_x64():
        f = jnp.asarray(rng.normal(size=(12, 3, 3)))
        g = jnp.asarray(rng.normal(size=f.shape))
        replace = sum(np.linalg.det(f.at[:, i].set(g[:, i])) for i in range(3))
        energy = nes_energy(f, g)
        np.testing.assert_allclose(energy, replace / np.linalg.det(f), rtol=1e-11)
        direction = rng.normal(size=f.shape)

        def objective(t: float) -> float:
            logabs = np.linalg.slogdet(f + t * direction)[1]
            return float(2 * np.cov(energy, logabs)[0, 1])

        h = 1e-6
        derivative = (objective(h) - objective(-h)) / (2 * h)
        np.testing.assert_allclose(
            (nes_score(f, energy) * direction).sum(), derivative, rtol=1e-7
        )


def test_ordered_singlet_seeds_cover_p_shell() -> None:
    levels = np.array([-0.9, 0.1, 0.4, 0.4, 0.4])
    occ = ordered_occupations(levels, (1, 1), 5, True)
    np.testing.assert_array_equal(occ, np.c_[np.zeros(5), np.arange(5)])


@pytest.mark.parametrize("symbol", ["H", "He", "Be"])
def test_row_replacements_and_spin_exchange(symbol: str) -> None:
    rng = np.random.default_rng(54)
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(
                system=AtomBuilder(symbol=symbol)(),
                states=2,
                width=6,
                pair_width=3,
                layers=2,
                determinants=2,
            )
        )
        p = net.initialize(rng)
        x = jnp.asarray(rng.normal(size=(net.ne, 3)))
        psi, tangents = net.amplitudes(p, x)
        deriv = tangents.reshape(p["weight"].shape)
        reconstructed = (deriv * p["weight"]).sum(-1).sum(1)
        np.testing.assert_allclose(
            reconstructed,
            np.broadcast_to(psi[:, None], reconstructed.shape),
            atol=1e-13,
        )
        if symbol == "Be":
            _, swapped = net.amplitudes(p, x.at[:2].set(x[:2][::-1]))
            np.testing.assert_allclose(swapped, -tangents, atol=1e-13)
        p["weight"] = p["weight"].at[0, 0, 0].set(0)
        _, node = net.amplitudes(p, x)
        row = node.reshape(p["weight"].shape)[0, 0, 0]
        assert np.isfinite(row).all() and np.linalg.norm(row) > 0
        direction = rng.normal(size=row.shape)

        def displaced(t: float) -> jax.Array:
            trial = {**p, "weight": p["weight"].at[0, 0, 0].add(t * direction)}
            return net.states(trial, x)[0]

        np.testing.assert_allclose(
            row @ direction, (displaced(1.0) - displaced(-1.0)) / 2, atol=1e-13
        )


def test_physical_source_and_derivative_action() -> None:
    rng = np.random.default_rng(2026)
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(states=2, width=5, layers=2, pair_width=3, spin_penalty=1.0)
        )
        p = net.initialize(rng)
        x = jnp.asarray(rng.normal(size=(2, 3)))
        root = GroundRoot(
            -2.7,
            np.array([0.4, 0.6]),
            np.array([0.0, 0.0, 0.2]),
            np.zeros(2),
            np.zeros(2),
            1.0,
        )
        basis = NESFields(net, p, root, (2,))
        v, w, spin = basis.fields(x)
        grad = jax.grad(lambda y: net.states(p, y) @ root.coefficients)(x)
        np.testing.assert_allclose(
            w[1], (0.2 - x[:, 2].sum()) * w[0] + grad[:, 2].sum(), atol=1e-12
        )
        np.testing.assert_allclose(spin, v - basis.values(x[::-1]), atol=1e-13)
        h = 0.0001
        lap = (
            sum(
                basis.values(x + d) + basis.values(x - d) - 2 * v
                for d in jnp.eye(6).reshape(6, 2, 3) * h
            )
            / h**2
        )
        np.testing.assert_allclose(
            w, (net.potential(x) - root.energy) * v - lap / 2, atol=2e-7
        )


def test_joint_source_projection_and_independent_residual() -> None:
    rng = np.random.default_rng(24)
    base = rng.normal(size=(7, 7))
    v = np.column_stack((base, base[:, 0], base[:, 0] + base[:, 2], np.zeros(7)))
    a = rng.normal(size=(7, 7))
    a = (a + a.T) / 2
    w = a @ v
    model = nes_projection(v.T @ v, v.T @ w, 2, 1e-10)
    assert len(model.energy) == 7
    z = np.array([0.78 + 0.003j, 0.95 + 0.01j])
    c = model.vectors @ model.amplitudes(z)
    exact = np.stack([np.linalg.solve(a - om * np.eye(7), v[:, :2]) for om in z])
    np.testing.assert_allclose(v @ c, exact, atol=1e-10)
    np.testing.assert_allclose(model.dipoles.T @ model.dipoles, v[:, :2].T @ v[:, :2])
    val = ValidationFields.from_fields(v, w)
    norm, rho = val.measure(c, z)
    np.testing.assert_allclose(norm, (abs(exact) ** 2).sum(1))
    assert rho.max() < 1e-10
    perturbed = w + rng.normal(size=w.shape) * 0.01
    _, rho = ValidationFields.from_fields(v, perturbed).measure(c, z)
    residual = perturbed @ c - z[:, None, None] * (v @ c) - v[:, :2]
    np.testing.assert_allclose(
        rho,
        np.linalg.norm(residual, axis=1) / np.linalg.norm(v[:, :2], axis=0),
        rtol=1e-9,
    )
