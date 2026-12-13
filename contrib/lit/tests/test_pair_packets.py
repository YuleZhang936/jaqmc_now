# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physical tests for molecular pair channels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import PacketConfig
from jaqmc_contrib_lit.fermi_packets import FermiPackets
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.pair_packets import PairFields

from jaqmc.app.molecule.config import MoleculeConfig
from jaqmc.app.molecule.config.base import AtomConfig
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc.utils.atomic import AtomInitialization


def test_correlated_pair_action_and_fermion_exchange() -> None:
    def state(charge: int) -> Ground:
        system = MoleculeConfig(
            atoms=[
                AtomConfig(
                    symbol="Be",
                    coords=[0.0, 0.0, 0.0],
                    initialization=AtomInitialization(local_charge=charge),
                )
            ],
            total_charge=charge,
            s_z=0.0,
        )
        model = FermiNetWavefunction(
            nspins=system.electron_spins,
            ndets=2,
            hidden_dims_single=[6, 6],
            hidden_dims_double=[3, 3],
        )
        data = MoleculeData(
            electrons=x[: 4 - charge], atoms=jnp.zeros((1, 3)), charges=jnp.array([4.0])
        )
        params = jax.tree.map(
            lambda v: v.astype(jnp.float64), model.init_params(data, jax.random.key(20))
        )
        return Ground(system, model, data, params, -14.0, 0)

    with jax.enable_x64():
        x = jnp.asarray(np.random.default_rng(42).normal(size=(4, 3)))
        neutral = state(0)
        net = FermiPackets(
            neutral, PacketConfig(packet_width=8, cusp=True, pair_checkpoint="test"), 41
        )
        with pytest.raises(ValueError, match="Dication"):
            PairFields(net, np.zeros(3), (0, 2), neutral)
        fields = PairFields(net, np.zeros(3), (0, 2), state(2))
        v, w = jax.jit(lambda y: net.action(fields.values, y))(x)
        cache = jax.jit(lambda y: net.action(fields.minors, y))(x)
        f, h = jax.jit(fields.product_fields)(net.params, (x, *cache))
        assert np.linalg.norm(f) > 1e-8
        np.testing.assert_allclose(f, v[3:], atol=1e-12)
        np.testing.assert_allclose(h, w[3:], atol=1e-10)
        for indices in ([1, 0, 2, 3], [0, 1, 3, 2]):
            np.testing.assert_allclose(
                fields.values(x[jnp.array(indices)]), -v, atol=1e-12
            )


@pytest.mark.parametrize("pair", [False, True])
def test_contact_slopes_of_the_pair_layer(pair: bool) -> None:
    with jax.enable_x64():
        atoms = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
        net = PacketNetwork(
            atoms, jnp.array([2.0, 1.0]), (1, 1), 20, 82, environment=True, cusp=True
        )
        other = jnp.array([0.4, 0.1, 0.7])

        def fields(delta: jax.Array) -> jax.Array:
            if pair:
                x = jnp.stack((other + delta / 2, other - delta / 2))
            else:
                x = jnp.stack((delta, other))
            return jnp.concatenate(
                (
                    net.evaluate(x, jnp.ones(1)),
                    net.evaluate(x, jnp.ones(1), jnp.arange(3)),
                )
            )

        h = 1e-5
        sphere = jnp.concatenate([jnp.eye(3), -jnp.eye(3)])

        def average(r: float) -> jax.Array:
            return jax.vmap(fields)(r * sphere).mean(0)

        value = fields(jnp.zeros(3))
        slope = (4 * average(h) - average(2 * h) - 3 * value) / (2 * h)
        np.testing.assert_allclose(slope, (0.5 if pair else -2.0) * value, atol=1e-8)


def test_marginal_density_of_pair_sampling() -> None:
    atoms = np.array([[0.0, 0.0, -1.5], [0.0, 0.0, 1.5]])
    charges = np.array([3.0, 1.0])
    net = CoulombHamiltonian((2, 2), jnp.asarray(atoms), jnp.asarray(charges))
    points, logq = molecular_sobol(
        net, np.random.default_rng(4), 8192, branches=3, paired=True
    )
    d = np.linalg.norm(points[:, :, None] - atoms, axis=-1)

    def density(rate: float | np.ndarray) -> np.ndarray:
        return rate**3 * np.exp(-rate * d) / (8 * np.pi)

    core = density(2 * charges) @ (charges**2 / (charges @ charges))
    partner = density(1.5).mean(-1)
    expected = np.zeros(len(d))
    for i in range(4):
        for j in range(4):
            if i // 2 == j // 2:
                continue
            spectators = core[:, [k for k in range(4) if k not in (i, j)]].prod(axis=-1)
            for rate in (2.0, 1.0, 0.5):
                expected += (
                    density(rate)[:, i].mean(axis=-1) * partner[:, j] * spectators / 24
                )
    np.testing.assert_allclose(logq, np.log(expected), atol=1e-11)
    # The analytic second moment of a 3D exponential is 12/rate**2.
    core_r2 = (charges**2) @ (12 / (2 * charges) ** 2 + 2.25) / (charges @ charges)
    total = 2 * core_r2 + (12 / 1.5**2 + 2.25) + (12 * np.mean([0.25, 1.0, 4.0]) + 2.25)
    np.testing.assert_allclose((points**2).sum((1, 2)).mean(), total, rtol=0.03)
