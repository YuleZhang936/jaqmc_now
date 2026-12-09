# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from jaqmc_contrib_lit.channels import Channels
from jaqmc_contrib_lit.config import ChannelConfig
from jaqmc_contrib_lit.ion import solve_ion
from jaqmc_contrib_lit.quadrature import coulomb
from pyscf import lib

from jaqmc.app.molecule.config.atom import AtomBuilder
from jaqmc.app.molecule.config.diatomic import DiatomicBuilder


@pytest.mark.parametrize("atom", [False, True], ids=["H2", "Be"])
def test_many_body_action_and_exchange(atom):
    system = (
        AtomBuilder(symbol="Be")()
        if atom
        else DiatomicBuilder(formula="H2", bond_length=1.4)()
    )
    cfg = ChannelConfig(
        basis="cc-pvdz", roots=4 if atom else 2, active_orbitals=6, radius=8.0
    )
    with lib.with_omp_threads(1):
        channels = Channels(solve_ion(system, cfg), cfg)
        n = sum(system.electron_spins)
        x = np.random.default_rng(29).normal(size=(3, n, 3))
        charge = np.array([a.charge for a in system.atoms])
        nuclei = np.array([a.coords for a in system.atoms])
        potential = coulomb(x, nuclei, charge)

        def evaluate(xx):
            return channels.inner(channels.geometry(xx, np.zeros(len(xx))), potential)

        y, k = evaluate(x)
        if atom:
            np.testing.assert_allclose(evaluate(x[:, [1, 0, 2, 3]])[0], -y, atol=1e-11)
        else:
            np.testing.assert_allclose(evaluate(x[:, ::-1])[0], y, atol=1e-11)
        eps = 1e-4
        lap = np.zeros_like(y)
        for ii in range(n):
            for dim in range(3):
                dx = np.zeros_like(x)
                dx[:, ii, dim] = eps
                lap += (evaluate(x + dx)[0] + evaluate(x - dx)[0] - 2 * y) / eps**2
        np.testing.assert_allclose(
            k, potential[:, None] * y - 0.5 * lap, rtol=2e-5, atol=2e-7
        )
        # The ion ground energy is part of the same absolute molecular Hamiltonian.
        assert channels.ion.molecule.nelectron == n - 1
        if atom:
            # All three independent 2s-to-2p directions belong to the ion
            # space. Their strengths are invariant to rotations of its CI roots.
            strengths = np.linalg.svd(channels.ion.dipole[0, 1:], compute_uv=False)
            np.testing.assert_allclose(strengths, strengths.mean(), rtol=5e-4)
            assert strengths.min() > 1
        else:
            assert np.unique(channels.thresholds).size == 2
            assert np.ptp(np.diag(channels.ion.second_moment[0, 0])) > 0.1
            energy = channels.thresholds[0] + 0.04 + 0.03j
            outer = channels.propagate(energy)
            r = outer.x[:, None, None]
            u = outer(outer.x)
            diagonal = np.diag(channels.thresholds - energy)[None] - (
                np.eye(channels.n) * channels.ion.molecule.charge / r
            )
            potential = (
                diagonal
                + (np.diag(channels.ell * (channels.ell + 1)) / 2 + channels.moments[0])
                / r**2
                + channels.moments[1] / r**3
            )
            second = 2 * potential @ u
            np.testing.assert_allclose(
                np.diff(u, n=2, axis=0),
                cfg.outer_step**2 * (second[:-2] + 10 * second[1:-1] + second[2:]) / 12,
                rtol=1e-9,
                atol=2e-14,
            )
            np.testing.assert_allclose(u[-1], 0, atol=1e-14)


def test_decaying_coulomb_exterior_and_interface_jets():
    cfg = ChannelConfig(basis="cc-pvdz", radius=8, outer_step=0.05)
    with lib.with_omp_threads(1):
        ch = Channels(solve_ion(AtomBuilder(symbol="He")(), cfg), cfg)
    # For l=0, charge +1, u = r exp(-r) solves the exterior radial
    # equation at threshold - 1/2, independently of how the ion was generated.
    outer = ch.propagate(ch.thresholds[0] - 0.5 + 1e-10j)
    r = np.array([8.0, 9.0, 12.0])
    np.testing.assert_allclose(outer(r)[:, 0, 0], r / 8 * np.exp(8 - r), atol=3e-8)
    np.testing.assert_allclose(outer(8), np.eye(ch.n), atol=1e-12)
    np.testing.assert_allclose(
        [ch.trace(8, nu=i) for i in range(3)], np.eye(3), atol=1e-12
    )


def test_pair_and_diffuse_quadrature_integrates_normalized_density() -> None:
    """The replaced electron is marginalized over every possible diffuse label."""
    from jaqmc_contrib_lit.quadrature import configurations

    atoms = np.array([[0.2, 0.1, -0.6], [0.2, 0.1, 1.0]])
    x, weight = configurations(atoms, np.ones(2), 2, 15, 73, 40)
    radius = np.linalg.norm(x - np.array([0.2, 0.1, 0.3]), axis=-1)
    scale = 0.75
    density = (-radius / scale - np.log(8 * np.pi * scale**3)).sum(1)
    np.testing.assert_allclose(np.exp(2 * weight + density).mean(), 1, atol=0.015)


def test_four_electron_compact_bank_preserves_spin_exchange() -> None:
    import jax
    import jax.numpy as jnp
    from jaqmc_contrib_lit.compact import neural_fields

    def ground(x, weight):
        return (
            (x[0, 0] - x[1, 0]) * (x[2, 1] - x[3, 1]) * jnp.exp(weight - jnp.sum(x * x))
        )

    x = np.random.default_rng(927).normal(size=(1, 4, 3))
    with jax.enable_x64():
        fields = neural_fields(
            ground, np.zeros((1, 3)), np.zeros(3), 4, 9.0, 4, 184, np.array([4]), (0, 2)
        )
        _, value, lap = fields(x, np.zeros(1))
        _, exchanged, exchanged_lap = fields(x[:, [1, 0, 2, 3]], np.zeros(1))
    np.testing.assert_allclose(exchanged, -value, atol=1e-13)
    np.testing.assert_allclose(exchanged_lap, -lap, atol=1e-13)
