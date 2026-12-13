# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Single-ground dipole calculations directly from geometry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import LITConfig, PacketConfig, ResponseConfig
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.packet_ground import PacketHamiltonian
from jaqmc_contrib_lit.packet_run import run_packets

from jaqmc.app.molecule.config.atom import AtomBuilder


def test_one_electron_ground_and_axial_spectrum() -> None:
    cfg = LITConfig(
        method="neural_packets",
        packet=PacketConfig(
            system=AtomBuilder(symbol="H")(),
            packet_width=48,
            packet_steps=3,
            packet_shifts=3,
            pilot_samples=1024,
        ),
        response=ResponseConfig(
            fit_samples=8192, blind_samples=4096, blind_groups=2, batch_size=256
        ),
        axes="z",
    )
    omega = np.array([0.36, 0.375, 0.39])
    with jax.enable_x64():
        result = run_packets(cfg, omega, (2,), seed=3842)
    assert result["ground_energy"] == pytest.approx(-0.5, abs=1e-4)
    assert result["source_strength"][0] == pytest.approx(1, abs=0.02)
    np.testing.assert_allclose(result["ground_validation"][:, 2], 0.75)
    assert result["pooled_overlap"].shape == (49, 49)
    assert result["stage_names"] == ["fit", "refit", "pooled"]
    assert np.all(result["stage_norm"][:, :, 0].argmax(axis=1) == 1)
    # Exact hydrogen 1s -> 2p_z squared transition dipole.
    assert result["signed_lit"][0, 1] * cfg.eta**2 == pytest.approx(
        2**15 / 3**10, rel=0.05
    )
    assert not np.array_equal(result["radial_odd"], result["packet_initial"])
    assert not result["protocol_passed"]
    index = result["region_peak_index"][0]
    totals = result["region_sums_by_group"][:, 0].sum(axis=2)
    for region in totals.transpose(1, 0, 2):
        np.testing.assert_allclose(
            region[:, 0], result["stage_norm_by_group"][:, -1, index, 0]
        )
        np.testing.assert_allclose(
            region[:, 3], result["source_strength_by_group"][:, 0]
        )
        np.testing.assert_allclose(
            np.sqrt(region[:, 1] / region[:, 3]),
            result["stage_residual_by_group"][:, -1, index, 0],
            rtol=1e-6,
        )
        np.testing.assert_allclose(region[:, 2], result["ground_validation"][:, 1])


def test_core_minors_antisymmetrize_each_spin_block() -> None:
    opt = PacketConfig(system=AtomBuilder(symbol="Be")(), packet_width=12)
    rng = np.random.default_rng(111)
    with jax.enable_x64():
        net = PacketHamiltonian(opt, 23)
        net.fit_core(rng, ResponseConfig(fit_samples=4096, batch_size=128))
        x = jnp.asarray(rng.normal(size=(4, 3)))
        y = net.scalar(x)
        assert np.linalg.norm(y) > 0
        for a, b in ((0, 1), (2, 3)):
            swapped = x.at[a].set(x[b]).at[b].set(x[a])
            np.testing.assert_allclose(net.scalar(swapped), -y, atol=1e-13)
        np.testing.assert_allclose(net.spin_squared(net.scalar, x, y), 0, atol=1e-13)


def test_polar_molecular_features_transform_as_vectors() -> None:
    with jax.enable_x64():
        atoms = jnp.asarray([[0.0, 0.0, -0.2], [0.0, 0.0, 1.2]])
        charges = jnp.asarray([2.0, 1.0])
        x = jnp.asarray([[0.2, 0.1, -0.5], [-0.1, 0.6, 0.7]])
        rotation = jnp.asarray([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        shift = jnp.array([-1.4, 0.2, 1.7])

        def evaluate(r: jax.Array, z: jax.Array, y: jax.Array) -> jax.Array:
            packet = PacketNetwork(r, z, (1, 1), 12, 33, environment=True)
            return packet.evaluate(y, jnp.ones(1), jnp.arange(3)).reshape(3, -1)

        v = evaluate(atoms, charges, x)
        w = evaluate(
            atoms[::-1] @ rotation + shift, charges[::-1], x @ rotation + shift
        )
        np.testing.assert_allclose(w, rotation.T @ v, atol=1e-13)
