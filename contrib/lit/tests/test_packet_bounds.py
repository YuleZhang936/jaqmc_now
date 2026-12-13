# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Complementary functionals and FermiNet response derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import PacketConfig, ResponseConfig
from jaqmc_contrib_lit.fermi_packets import FermiPacketFields, FermiPackets
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.nes_packets import packet_objective
from jaqmc_contrib_lit.nes_projection import nes_projection
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response

from jaqmc.app.molecule.config.atom import AtomBuilder
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction


def test_variational_ordering_gain_and_sample_skew() -> None:
    rng = np.random.default_rng(55)
    v = rng.normal(size=(9, 9))
    energy = np.linspace(0.1, 1.3, len(v))
    w = energy[:, None] * v
    z = np.array([0.1, 0.37, 0.8]) + 0.013j
    exact = (1 / abs(z[:, None] - energy) ** 2) @ (v[:, :2] ** 2)
    s, h, k = v.T @ v, v.T @ w, w.T @ w
    old_lower, old_upper = np.zeros_like(exact), np.full_like(exact, np.inf)
    for m in (3, 6, 9):
        basis = np.eye(9, m)
        forms = ResponseForms.project(basis, 2, s, h, k)
        u, y = forms.readouts(z)
        lower, upper, skew = forms.measure(z, u, y)
        assert np.all(lower >= old_lower - 1e-8)
        assert np.all(upper <= old_upper + 1e-8)
        assert np.all(lower <= exact + 1e-6)
        assert np.all(upper >= exact - 1e-6)
        np.testing.assert_allclose(skew, 0, atol=1e-8)
        old_lower, old_upper = lower, upper
        # A different validation measure destroys discrete self-adjointness.
        b = v + 0.05 * rng.normal(size=v.shape)
        blind = ResponseForms.project(basis, 2, b.T @ b, b.T @ w, k)
        lo, hi, defect = blind.measure(z, u, y)
        c = y + 1j * z.imag[:, None, None] * u
        residual = w[:, :m] @ c - z[:, None, None] * (b[:, :m] @ c) - b[:, :2]
        np.testing.assert_allclose(
            hi - lo + defect,
            (abs(residual) ** 2).sum(1) / z.imag[:, None] ** 2,
            rtol=1e-9,
        )
    np.testing.assert_allclose(old_lower, exact, rtol=1e-8)
    np.testing.assert_allclose(old_upper, exact, rtol=1e-8)


def test_ratio_objective_gradient() -> None:
    with jax.enable_x64():
        x, tangent = jnp.asarray(np.random.default_rng(7).normal(size=(2, 9, 5)))

        def loss(b: jax.Array) -> jax.Array:
            return packet_objective(
                b,
                jnp.linspace(0, 1, 9)[:, None] * b,
                x[:, :2],
                jnp.array([0.35, 0.7]),
                0.02,
                1e-7,
                ratio=True,
            )

        _, grad = jax.jvp(loss, (x,), (tangent,))
        delta = 1e-6 * tangent
        expected = (loss(x + delta) - loss(x - delta)) / 2e-6
        np.testing.assert_allclose(grad, expected, rtol=1e-6)


def test_cached_ferminet_action_and_spin_antisymmetry() -> None:
    system = AtomBuilder(symbol="Be")()
    with jax.enable_x64():
        model = FermiNetWavefunction(
            nspins=system.electron_spins,
            ndets=2,
            hidden_dims_single=[6, 6],
            hidden_dims_double=[3, 3],
        )
        x = jnp.asarray(np.random.default_rng(9).normal(size=(4, 3)))
        data = MoleculeData(
            electrons=x, atoms=jnp.zeros((1, 3)), charges=jnp.array([4.0])
        )
        params = jax.tree.map(
            lambda v: v.astype(jnp.float64), model.init_params(data, jax.random.key(10))
        )
        ground = Ground(system, model, data, params, -14.6, 0)
        net = FermiPackets(ground, PacketConfig(packet_width=8), 31)
        net.params += 0.1 * jax.random.normal(jax.random.key(21), net.params.shape)
        fields = FermiPacketFields(net, np.array([0.1, 0, 0.3]), (0, 2))
        v, w = jax.jit(lambda r: net.action(fields.values, r))(x)
        cached = jax.jit(net.channel_fields)(x)
        f, h = jax.jit(fields.product_fields)(net.params, (x, *cached))
        np.testing.assert_allclose(v[0], ground.amplitude(x), rtol=1e-10)
        np.testing.assert_allclose(f, v[3:], atol=1e-10)
        np.testing.assert_allclose(h, w[3:], atol=1e-9)
        np.testing.assert_allclose(
            fields.values(x[jnp.array([1, 0, 2, 3])]), -v, atol=1e-10
        )
        expected = (fields.center - x.sum(0))[fields.axes] * w[0] + cached[2][:, 0].sum(
            0
        )[fields.axes]
        np.testing.assert_allclose(expected, w[1:3], atol=1e-10)


def test_residual_ion_and_charge_consistency() -> None:
    with jax.enable_x64():
        h = CoulombHamiltonian((1, 1), jnp.zeros((1, 3)), jnp.array([2.0]))
        opt = PacketConfig(
            ion_modes=12, ion_width=8, condition_ion=True, polarize_ion=True
        )
        ion = IonicChannels(h, opt)
        result = ion.fit(
            ResponseConfig(fit_samples=8192),
            np.random.default_rng(22),
            3842,
            -2.9,
            np.array([1.1 + 0.003j]),
        )
        assert result["ion_energy"] == pytest.approx(-2, abs=1e-5)
        x = jnp.array([[0.1, 0.2, 0.3], [-1.1, 0.6, 0.1]])
        axes = jnp.array([2])
        np.testing.assert_allclose(ion.evaluate(x, axes), ion.evaluate(x[::-1], axes))
        far = x.at[:, 2].set(2 * ion.radius)
        assert ion.evaluate(x, axes).shape == (36,)
        assert np.linalg.norm(ion.evaluate(x, axes)[12:]) > 0
        np.testing.assert_allclose(ion.evaluate(far, axes)[:12], 0)
        with pytest.raises(ValueError, match="ion_checkpoint"):
            IonicChannels(CoulombHamiltonian((2, 2), h.atoms, jnp.array([4.0])), opt)


@pytest.mark.parametrize(("lower", "upper"), [(1e-5, 1e-3), (1e-5, 1e4), (30.0, 31.0)])
def test_constrained_residual_has_a_global_certificate(
    lower: float, upper: float
) -> None:
    rng = np.random.default_rng(1)
    v, w = rng.normal(size=(2, 13, 6))
    z = 0.6 + 0.1j
    forms = ResponseForms.project(np.eye(6), 1, v.T @ v, v.T @ w, w.T @ w)
    rho, c = forms.minimum_residual_at_strength(z, 0, lower, upper)
    a = w - z * v
    r = a @ c - v[:, 0]
    norm2 = np.linalg.norm(v @ c) ** 2
    assert lower - 1e-10 <= norm2 <= upper + 1e-10
    np.testing.assert_allclose(
        rho, np.linalg.norm(r) / np.linalg.norm(v[:, 0]), rtol=1e-11
    )
    # Complementarity and a PSD Lagrangian Hessian certify global optimality.
    mu = -np.vdot(a @ c, r).real / norm2
    assert abs(mu) < 1e-9 or norm2 == pytest.approx(upper if mu > 0 else lower)
    np.testing.assert_allclose(a.conj().T @ r + mu * forms.overlap @ c, 0, atol=1e-9)
    assert np.linalg.eigvalsh(a.conj().T @ a + mu * forms.overlap)[0] >= -1e-10


def test_dark_lowest_mode_completes_the_response_norm() -> None:
    v = np.eye(3)
    w = np.diag([2.0, 1.0, 1.0])
    forms = ResponseForms.project(v, 1, v, w, w @ w)
    z = 1 + 0.5j
    rho, c = forms.minimum_residual_at_strength(z, 0, 3.0, 4.0)
    np.testing.assert_allclose(np.vdot(c, c), 3.0)
    np.testing.assert_allclose(c[0], 1 + 0.5j)
    np.testing.assert_allclose(rho, np.linalg.norm((w - z * v) @ c - v[:, 0]))


def test_constrained_residual_matches_direct_complex_least_squares() -> None:
    rng = np.random.default_rng(62)
    v, w = rng.normal(size=(2, 40, 9))
    s, t, k = v.T @ v, v.T @ w, w.T @ w
    model = nes_projection(s, t, 2, 1e-9)
    forms = ResponseForms.project(model.vectors, 2, s, t, k)
    z = np.array([0.12 + 0.03j, 0.3 + 0.09j])
    coeff = relax_response(model, forms, z, model.energy[2])
    for shift, c, amplitudes in zip(z, coeff, model.amplitudes(z), strict=True):
        a = w - shift * v
        fixed = model.vectors[:, :3] @ amplitudes[:3]
        high = model.vectors[:, 3:]
        extra = np.linalg.lstsq(a @ high, v[:, :2] - a @ fixed, rcond=None)[0]
        np.testing.assert_allclose(c, fixed + high @ extra, atol=1e-12)
        np.testing.assert_allclose(
            model.vectors[:, :3].T @ s @ c, amplitudes[:3], atol=1e-12
        )
