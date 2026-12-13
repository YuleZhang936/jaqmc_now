# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Checks for the dipole-weighted variational subspace."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import NESConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_packet_training import train_packets
from jaqmc_contrib_lit.nes_packets import PacketNetwork, packet_objective
from jaqmc_contrib_lit.nes_sampling import GroundRoot, NESFields

from jaqmc.app.molecule.config.atom import AtomBuilder


def test_filtered_readout_exact_limit_and_envelope_gradient() -> None:
    rng = np.random.default_rng(398)
    with jax.enable_x64():
        energy = jnp.array([0.13, 0.2, 0.46, 0.47, 0.84, 1.22])
        source = jnp.asarray(rng.normal(size=(6, 2)))
        shifts = jnp.array([0.15, 0.45, 0.8])
        eta = 0.02
        trial = jnp.asarray(rng.normal(size=(6, 6)))

        def loss(b: jax.Array, ridge: float = 0) -> jax.Array:
            return packet_objective(b, energy[:, None] * b, source, shifts, eta, ridge)

        exact = (
            (1 / ((energy - shifts[:, None]) ** 2 + eta**2))
            @ source**2
            / (source**2).sum(0)
        )
        np.testing.assert_allclose(loss(trial), -np.log(exact).mean(), atol=1e-10)
        assert loss(trial[:, :2]) > loss(trial[:, :4]) > loss(trial)
        b = trial[:, :3]
        tangent = trial[:, 3:]
        _, grad = jax.jvp(lambda x: loss(x, 1e-5), (b,), (tangent,))
        step = 1e-6 * tangent
        diff = (loss(b + step, 1e-5) - loss(b - step, 1e-5)) / 2e-6
        np.testing.assert_allclose(grad, diff, rtol=1e-6)


@pytest.mark.parametrize("symbol", ["H", "He", "Be"])
def test_packet_fermion_symmetry_and_dipole_parity(symbol: str) -> None:
    rng = np.random.default_rng(18)
    opt = NESConfig(
        system=AtomBuilder(symbol=symbol)(),
        states=2,
        layers=1,
        width=4,
        packet_width=9,
        integration="molecular_sobol",
    )
    with jax.enable_x64():
        net = NESNetwork(opt, seed=17)
        params = net.initialize(rng)
        packet = net.radial
        assert isinstance(packet, PacketNetwork)
        axes = jnp.array([0, 2])

        def column(x: jax.Array) -> jax.Array:
            return packet.evaluate(x, net.spectator_minors(params, x), axes)

        x = jnp.asarray(rng.normal(size=(net.ne, 3)))
        v, w = net.action(column, x)
        assert np.linalg.norm(v) > 0 and np.isfinite(w).all()
        if net.ne <= 2:
            np.testing.assert_allclose(column(-x), -v, atol=1e-12)
            np.testing.assert_allclose(column(x[::-1]), v, atol=1e-12)
        else:
            np.testing.assert_allclose(column(x[[1, 0, 2, 3], :]), -v, atol=1e-12)


def test_training_updates_only_response_and_lowers_pilot_loss() -> None:
    opt = NESConfig(
        system=AtomBuilder(symbol="H")(),
        states=1,
        layers=1,
        width=4,
        packet_width=9,
        packet_steps=5,
        packet_shifts=3,
        integration="molecular_sobol",
        pilot_samples=128,
    )
    rng = np.random.default_rng(77)
    with jax.enable_x64():
        net = NESNetwork(opt, seed=22)
        params = net.initialize(rng)
        packet = net.radial
        assert isinstance(packet, PacketNetwork)
        ground = GroundRoot(
            -0.5,
            np.zeros(1),
            np.zeros(3),
            np.array([-0.5]),
            np.array([0.75]),
            1.0,
            radial_coefficients=np.eye(1 + len(packet.even))[1],
        )
        fields = NESFields(net, params, ground, (2,))
        x = jnp.array([[0.2, -0.4, 1.1]])
        before = fields.values(x)
        result = train_packets(fields, np.linspace(0.35, 0.6, 9) + 0.01j, rng, 64)
        after = fields.values(x)
        np.testing.assert_array_equal(before[:3], after[:3])
        assert np.linalg.norm(before[3:] - after[3:]) > 1e-6
        assert result["packet_loss"][-1] < result["packet_loss"][0]
