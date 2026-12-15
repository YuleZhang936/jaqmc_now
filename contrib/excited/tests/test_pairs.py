# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Symmetries of the Cartesian singlet, the NES trace and transition errors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_excited.geminal import PairedStates, Replicas
from jaqmc_contrib_excited.mixture import FrozenBlock, Mixture, uncertainty


def test_singlet_polar_vector() -> None:
    model = PairedStates(charges=(4,), electrons=4, sector="p", states=2)
    data = model.data_init(1, jax.random.key(7))
    p = model.init_params(data, jax.random.key(8))
    x = data.electrons[0, 0]

    def vector(y: jax.Array) -> jax.Array:
        return jnp.stack([model.amplitudes(p, y, i) for i in range(3)])

    v = vector(x)
    assert jnp.linalg.norm(v) > 0
    rotation, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(9), (3, 3)))
    assert jnp.linalg.norm(
        vector(x @ rotation) - rotation.T @ v
    ) < 3e-5 * jnp.linalg.norm(v)
    np.testing.assert_allclose(vector(-x), -v, rtol=1e-5)
    np.testing.assert_allclose(vector(x[jnp.array([1, 0, 2, 3])]), -v, rtol=1e-5)
    # In the fixed Sz=0 representation S^2 is two minus the sum of
    # all exchanges between an up and a down electron.
    exchanges = []
    for i in range(2):
        for j in range(2, 4):
            idx = np.arange(4)
            idx[i], idx[j] = idx[j], idx[i]
            exchanges.append(vector(x[idx]))
    assert jnp.linalg.norm(sum(exchanges) - 2 * v) < 1e-5 * jnp.linalg.norm(v)


def test_joint_trace_and_parity() -> None:
    gs = PairedStates()
    polar = PairedStates(sector="p", states=2)
    data = polar.data_init(1, jax.random.key(2))
    x = data.electrons[0]
    p = polar.init_params(data, jax.random.key(3))
    psi, hpsi, _ = jax.vmap(polar.fields, (None, 0))(p, x)
    ref = np.trace(np.linalg.solve(psi, hpsi))
    trace = polar.joint_energy(p, Replicas(x))
    assert float(trace) == pytest.approx(float(ref), rel=3e-5)
    ground = FrozenBlock(gs, gs.init_params(data, jax.random.key(4)))
    mix = Mixture(FrozenBlock(polar, p), ground)
    matrices = jax.jit(mix.matrices)(x, jnp.eye(3))
    assert np.trace(matrices[0]) == pytest.approx(1)
    np.testing.assert_array_equal(matrices[:3, 0, 1:], 0)
    np.testing.assert_array_equal(matrices[3:, 1:, 1:], 0)
    rotated = jax.jit(mix.matrices)(x[:, :, jnp.array([2, 0, 1])], jnp.eye(3))
    np.testing.assert_allclose(matrices, rotated, rtol=3e-5, atol=1e-6)


def test_ground_factor_product_rule() -> None:
    gs = PairedStates()
    polar = PairedStates(sector="p")
    data = gs.data_init(1, jax.random.key(14))
    x = data.electrons[0, 0]
    ground = FrozenBlock(gs, gs.init_params(data, jax.random.key(15)))
    block = FrozenBlock(polar, polar.init_params(data, jax.random.key(16)))

    # Each electron contributes the same gradient and a Laplacian of six.
    def factor(y: jax.Array) -> jax.Array:
        return 1 + jnp.sum(y.sum(axis=0) ** 2)

    mix = Mixture(block, ground, scalar_factor=factor)
    psi, hpsi, grad = jax.jit(mix.fields)(x)
    g, hg, dg = gs.fields(ground.params, x)
    df = 2 * x.sum(axis=0)
    expected_hg = factor(x) * hg - df @ dg - 3 * gs.electrons * g
    expected_dg = factor(x) * dg[:, 0] + gs.electrons * df * g[0]
    np.testing.assert_allclose(psi, mix.amplitudes(x), rtol=2e-5, atol=1e-7)
    np.testing.assert_allclose(psi[:, 0], factor(x) * g[0], rtol=2e-5)
    np.testing.assert_allclose(hpsi[:, 0], expected_hg[0], rtol=2e-5, atol=1e-7)
    np.testing.assert_allclose(grad[0, :, 0], expected_dg, rtol=2e-5, atol=1e-7)
    with pytest.raises(ValueError, match="separate ground state"):
        Mixture(block, scalar_factor=factor)


def test_independent_errors_and_multiplicity() -> None:
    h = np.diag([-1.0, -0.5])
    d = np.array([[0.0, 2.0], [2.0, 0.0]])
    integrals = np.stack([np.eye(2), h, h @ h, d, d @ h - h @ d])
    groups = np.stack([integrals] * 6)
    groups[3:, 3, 0, 1] = [1.0, 2.0, 3.0]
    result, fit, check = uncertainty(groups, multiplet=True)
    np.testing.assert_allclose(result, [-1.0, 0.5, 4.0, 4.0, 0.0, 0.0])
    np.testing.assert_allclose(fit, 0, atol=1e-14)
    assert check[2] == pytest.approx(np.std([2.5**2, 2.0**2, 1.5**2]) * np.sqrt(2))
    assert check[3] == pytest.approx(0)
    single, _, _ = uncertainty(groups, multiplet=False)
    assert single[2] == pytest.approx(4 / 3)
    with pytest.raises(ValueError, match="validation"):
        uncertainty(groups[:3], multiplet=False)


def test_molecular_reflection_and_coalescence() -> None:
    system = ((0.0, 0.0, -0.7), (0.0, 0.0, 0.7))
    gs = PairedStates(charges=(1, 1), atoms=system)
    polar = PairedStates(charges=(1, 1), atoms=system, sector="p", states=2)
    with jax.enable_x64(True):
        data = polar.data_init(1, jax.random.key(10))
        key = jax.random.key(11)
        gp = gs.init_params(data, key)
        pp = polar.init_params(data, key)
        # Even after screening adapts, the two protons must stay equivalent.
        pp["screen"] = pp["screen"] * 1.8
        x = data.electrons[0, 0]
        np.testing.assert_allclose(
            polar.amplitudes(pp, x * jnp.array([1.0, 1.0, -1.0])),
            -polar.amplitudes(pp, x),
            atol=1e-12,
        )
        center = jnp.array([0.4, 0.1, -0.2])

        def log_amplitude(r: float) -> jax.Array:
            step = jnp.array([r * 0.5, 0.0, 0.0])
            return jnp.log(
                gs.amplitudes(gp, jnp.stack([center + step, center - step]))[0]
            )

        slope = (log_amplitude(1.0e-6) - log_amplitude(0.0)) / 1.0e-6
        assert float(slope) == pytest.approx(0.5, abs=2.0e-6)
    asymmetric = PairedStates(charges=(1, 3), atoms=system, sector="p")
    with pytest.raises(ValueError, match="reflection"):
        Mixture(
            FrozenBlock(asymmetric, {}),
            FrozenBlock(PairedStates(charges=(1, 3), atoms=system), {}),
        )


def test_unlike_spin_coulomb_pole() -> None:
    # The singular contribution r_ij * H psi / psi is 1 - 2 * pair_slope.
    # Test a nonzero four-electron P amplitude in the fixed-spin ordering.
    with jax.enable_x64(True):
        key = jax.random.key(37)
        model = PairedStates(charges=(4,), electrons=4, sector="p")
        sample = model.data_init(1, key)
        p = model.init_params(sample, key)
        distance = 1.0e-6
        x = jnp.array(
            [
                [0.15, 0.0, 0.1],
                [0.3, -0.5, 3.0],
                [0.15, distance, 0.1],
                [0.5, 1.2, -0.9],
            ]
        )
        psi, hpsi, _ = model.fields(p, x)
        assert abs(float(distance * hpsi[0] / psi[0])) < 1.0e-4
