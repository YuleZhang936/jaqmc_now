# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physical tests for molecular pair channels."""

from dataclasses import replace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import PacketConfig, ResponseConfig
from jaqmc_contrib_lit.correction_fields import (
    CorrectionFields,
    NeutralFields,
    hidden_response,
    hidden_tangents,
    orbital_tangents,
)
from jaqmc_contrib_lit.fermi_packets import FermiPackets
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields
from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.pair_packets import PairFields

from jaqmc.app.molecule.config import MoleculeConfig
from jaqmc.app.molecule.config.base import AtomConfig
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc.utils.atomic import AtomInitialization


def state(x: jax.Array, charge: int) -> Ground:
    system = MoleculeConfig(
        atoms=[
            AtomConfig(
                symbol="Be",
                coords=[0.0, 0.0, 0.0],
                initialization=AtomInitialization(local_charge=charge),
            )
        ],
        total_charge=charge,
        s_z=0.5 * (charge % 2),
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


@pytest.mark.parametrize(
    ("conditioned", "cutoff"), [(False, 0.0), (True, 0.0), (True, 0.5)]
)
def test_correlated_pair_action_and_fermion_exchange(
    conditioned: bool, cutoff: float
) -> None:
    with jax.enable_x64():
        x = jnp.asarray(np.random.default_rng(42).normal(size=(4, 3)))
        if cutoff:
            x = x.at[2].set(x[0] + jnp.array([0.04, -0.08, 0.05]))
        neutral = state(x, 0)
        net = FermiPackets(
            neutral,
            PacketConfig(
                packet_width=8,
                cusp=True,
                pair_checkpoint="test",
                condition_pair=conditioned,
                contact_radius=cutoff,
            ),
            41,
        )
        with pytest.raises(ValueError, match="Dication"):
            PairFields(net, np.zeros(3), (0, 2), neutral)
        fields = PairFields(net, np.zeros(3), (0, 2), state(x, 2))
        if conditioned:
            frozen = fields.values(x)
            net.params = net.params.at[:, -3:].set(
                jax.random.normal(jax.random.key(18), (8, 3))
            )
            assert np.linalg.norm(fields.values(x) - frozen) > 1e-9
        v, w = jax.jit(lambda y: net.action(fields.values, y))(x)
        cache = jax.jit(lambda y: net.action(fields.minors, y))(x)
        if conditioned:
            cache = (*cache, jax.jacfwd(fields.minors)(x))
        f, h = jax.jit(fields.product_fields)(net.params, (x, *cache))
        assert np.linalg.norm(f) > 1e-8
        np.testing.assert_allclose(f, v[3:], atol=1e-12)
        np.testing.assert_allclose(h, w[3:], atol=1e-10)
        if cutoff:
            # Approach an up/down contact from opposite sides to remove
            # direction-dependent smooth terms of the ion and the pair.
            def average(r: float) -> jax.Array:
                shift = jnp.array([r, 0.0, 0.0])
                return (
                    fields.values(x.at[2].set(x[0] + shift))[3:]
                    + fields.values(x.at[2].set(x[0] - shift))[3:]
                ) / 2

            eps = 1e-5
            z1, z2, z3 = average(eps), average(2 * eps), average(3 * eps)
            slope = (-5 * z1 + 8 * z2 - 3 * z3) / (2 * eps)
            np.testing.assert_allclose(
                slope, 0.5 * (3 * z1 - 3 * z2 + z3), rtol=2e-5, atol=1e-10
            )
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


@pytest.mark.parametrize(("contacts", "mix"), [(False, 0.0), (True, 0.0), (True, 0.25)])
def test_marginal_density_of_pair_sampling(contacts: bool, mix: float) -> None:
    atoms = np.array([[0.0, 0.0, -1.5], [0.0, 0.0, 1.5]])
    charges = np.array([3.0, 1.0])
    net = CoulombHamiltonian((2, 2), jnp.asarray(atoms), jnp.asarray(charges))
    points, logq = molecular_sobol(
        net,
        np.random.default_rng(4),
        8192,
        branches=3,
        paired=True,
        contacts=contacts,
        spectator_mix=mix,
    )
    d = np.linalg.norm(points[:, :, None] - atoms, axis=-1)

    def density(rate: float | np.ndarray) -> np.ndarray:
        return rate**3 * np.exp(-rate * d) / (8 * np.pi)

    core = density(2 * charges) @ (charges**2 / (charges @ charges))
    partner = density(1.5).mean(-1)
    core = (1 - mix) * core + mix * partner
    expected = np.zeros(len(d))
    marginal = np.zeros_like(core)
    for i in range(4):
        for j in range(4):
            if i // 2 == j // 2:
                continue
            factors = core.copy()
            factors[:, j] = partner[:, j]
            for rate in (2.0, 1.0, 0.5):
                factors[:, i] = density(rate)[:, i].mean(axis=-1)
                expected += factors.prod(axis=1) / 24
                if contacts:
                    for k in range(4):
                        marginal[:, k] += (
                            np.delete(factors, k, axis=1).prod(axis=1) / 24
                        )
    proposal = expected
    if contacts:
        distances = np.linalg.norm(points[:, :, None] - points[:, None], axis=-1)
        distances[:, np.arange(4), np.arange(4)] = np.inf
        assert np.mean(distances.min(axis=(1, 2)) < 0.05) > 0.035

        def radial(r: np.ndarray) -> np.ndarray:
            return 8 * np.exp(-8 * r) / (4 * np.pi * r**2)

        kernels = radial(d).mean(-1) + radial(distances).sum(-1) / 3
        proposal = 0.75 * expected + (marginal * kernels).sum(axis=1) / 32
    np.testing.assert_allclose(logq, np.log(proposal), atol=1e-11)
    # The analytic second moment of a 3D exponential is 12/rate**2.
    core_r2 = (charges**2) @ (12 / (2 * charges) ** 2 + 2.25) / (charges @ charges)
    core_r2 = (1 - mix) * core_r2 + mix * (12 / 1.5**2 + 2.25)
    total = 2 * core_r2 + (12 / 1.5**2 + 2.25) + (12 * np.mean([0.25, 1.0, 4.0]) + 2.25)
    np.testing.assert_allclose(
        ((points**2).sum((1, 2)) * expected / proposal).mean(), total, rtol=0.03
    )


def test_ionic_readouts_preserve_parent_and_antisymmetry() -> None:
    with jax.enable_x64():
        rng = np.random.default_rng(9)
        x = jnp.asarray(rng.normal(size=(4, 3)))
        opt = PacketConfig(
            pair_checkpoint="core",
            ion_checkpoint="cation",
            packet_width=8,
            ion_modes=8,
            ion_width=8,
            condition_ion=True,
            condition_pair=True,
            polarize_ion=True,
        )
        net = FermiPackets(state(x, 0), opt, 77)
        pair = PairFields(net, np.zeros(3), (0, 2), state(x, 2))
        net.params = net.params.at[:, -3:].set(0.1)
        with patch("jaqmc_contrib_lit.ionic.load_ground", return_value=state(x, 1)):
            ion = IonicChannels(net, opt)
        ion.fit(ResponseConfig(), rng, 77, -14.0, np.array([0.1, 0.4]) + 0.003j)
        parent = jnp.concatenate((pair.values(x), ion.evaluate(x, pair.axes)))
        modes = rng.normal(size=(len(parent) - 1, 2))
        fields = CorrectionFields(
            RelaxedFields(pair, ion, modes, coupling=True), seed=90, width=8
        )
        neutral = NeutralFields(fields.parent, net.ground, seed=28)

        def augmented(y: jax.Array) -> jax.Array:
            return jnp.concatenate(
                (fields.values(y), neutral.values(y), hidden_response(fields.parent, y))
            )

        v = augmented(x)
        np.testing.assert_allclose(v[: len(parent)], parent, atol=1e-13)
        # Equal determinant weights must reconstruct the ionic parts
        # of the full modal expansion, including all exchange signs.
        det = v[len(parent) : len(parent) + 8].reshape(2, 2, 2)
        np.testing.assert_allclose(det.sum((0, 2)), parent[3:] @ modes[2:], atol=1e-12)
        for swap in ([1, 0, 2, 3], [0, 1, 3, 2]):
            np.testing.assert_allclose(augmented(x[jnp.array(swap)]), -v, atol=1e-12)


def test_ionic_orbital_tangents_match_weight_perturbations() -> None:
    with jax.enable_x64():
        rng = np.random.default_rng(21)
        x = jnp.asarray(rng.normal(size=(3, 3)))
        ion = state(x, 1)
        vector = rng.normal(size=(6, 2, 3))
        directions = jnp.tile(jnp.asarray(vector[:, :, None, :]), (1, 1, 3, 1))
        tangent = orbital_tangents(ion, x, directions).reshape(6, 6)
        dx = jnp.asarray(rng.normal(size=(6, 6)))
        delta = jnp.einsum("rf,rdj->fdj", dx, vector)

        def shifted(eps: float) -> jax.Array:
            params = jax.tree.map(lambda x: x, ion.params)
            weights = params["params"]["orbital_layer"]
            params["params"]["orbital_layer"] = jax.tree.map(
                lambda p: p + eps * delta, weights
            )
            return replace(ion, params=params).amplitude(x)

        finite = (shifted(1e-6) - shifted(-1e-6)) / 2e-6
        assert abs(finite) > 1e-9
        np.testing.assert_allclose((dx * tangent).sum(), finite, rtol=1e-6)


def test_hidden_tangents_match_internal_network_perturbations() -> None:
    with jax.enable_x64():
        rng = np.random.default_rng(298)
        x = jnp.asarray(rng.normal(size=(3, 3)))
        ion = state(x, 1)
        bias = ion.params["params"]["backbone_layer"]
        delta = {
            k: jnp.asarray(rng.normal(size=bias[k]["bias"].shape)) for k in sorted(bias)
        }

        def amplitude(eps: float) -> jax.Array:
            params = jax.tree.map(lambda a: a, ion.params)
            block = params["params"]["backbone_layer"]
            for k, v in delta.items():
                block[k]["bias"] += eps * v
            return replace(ion, params=params).amplitude(x)

        finite = (amplitude(1e-6) - amplitude(-1e-6)) / 2e-6
        predicted = hidden_tangents(ion, x) @ jnp.concatenate(tuple(delta.values()))
        assert abs(finite) > 1e-9
        np.testing.assert_allclose(predicted, finite, rtol=1e-6)
