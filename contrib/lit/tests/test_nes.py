# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physical identities for the NES ensemble and frozen derivative space."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import NESConfig, ResponseConfig
from jaqmc_contrib_lit.nes import NESNetwork, nes_energy, nes_score
from jaqmc_contrib_lit.nes_projection import (
    ValidationFields,
    action_ordered_projection,
    folded_projection,
    minimum_residual,
    nes_projection,
    nested_projections,
    response_defect,
)
from jaqmc_contrib_lit.nes_sampling import (
    GroundRoot,
    NESFields,
    atomic_sobol,
    infer_ground,
    molecular_sobol,
)
from jaqmc_contrib_lit.nes_screening import graph_pivots
from jaqmc_contrib_lit.nes_training import ordered_occupations
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.sampling import Guide

from jaqmc.app.molecule.config import AtomConfig, MoleculeConfig
from jaqmc.app.molecule.config.atom import AtomBuilder
from jaqmc.utils.atomic import AtomInitialization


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
        basis = NESFields(net, p, root, (2,), net.second_indices())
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


@pytest.mark.parametrize("odd", [False, True])
def test_frozen_symmetries_commute_with_the_physical_action(odd: bool) -> None:
    rng = np.random.default_rng(731)
    center = np.array([0.25, -0.5, 1.0])
    system = MoleculeConfig(atoms=[AtomConfig(symbol="He", coords=center.tolist())])
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(
                system=system,
                states=2,
                layers=1,
                width=3,
                projection="singlet_odd" if odd else "singlet",
            )
        )
        p = net.initialize(rng)
        x = jnp.asarray(rng.normal(size=(2, 3))) + center
        root = GroundRoot(
            -2.9, np.array([0.3, 0.7]), 2 * center, np.zeros(2), np.zeros(2), 1.0
        )
        indices = net.second_indices()
        fields = NESFields(net, p, root, (0, 2), indices)

        def raw(y: jax.Array) -> jax.Array:
            states, derivatives = net.amplitudes(p, y, jnp.asarray(indices))
            return fields.with_sources(states, y, derivatives)

        # Apply H before symmetrizing to check the projected Laplacian independently.
        reflected = 2 * net.atoms[0] - x
        points = jnp.stack((x, x[::-1], reflected, reflected[::-1]))
        values, hv = jax.vmap(lambda y: net.action(raw, y))(points)
        v, w, spin = jax.jit(fields.fields)(x)
        np.testing.assert_allclose(spin, 0, atol=1e-13)
        for actual, raw_field in ((v, values), (w, hv - root.energy * values)):
            expected = raw_field[:2].mean(0)
            if odd:
                signs = jnp.ones_like(v).at[1:].set(-1)
                expected = (expected + signs * raw_field[2:].mean(0)) / 2
            np.testing.assert_allclose(actual, expected, atol=2e-12)
        np.testing.assert_allclose(v[:3], fields.pilot_values(x)[:3], atol=1e-13)
        first = v[3 : 3 + p["weight"].size].reshape(p["weight"].shape)
        recovered = (first * p["weight"]).sum(axis=(1, 2, 3)) / 2
        np.testing.assert_allclose(recovered, fields.pilot_values(x)[3:], atol=1e-13)
        assert np.linalg.norm(recovered) > 1e-8
        if odd:
            np.testing.assert_allclose(fields.values(reflected), signs * v, atol=1e-13)


def test_unsupported_frozen_projections() -> None:
    with pytest.raises(ValueError, match="one electron of each spin"):
        NESConfig(system=AtomBuilder(symbol="Be")(), projection="singlet")
    molecule = MoleculeConfig(
        atoms=[AtomConfig(symbol="H", coords=[0, 0, z]) for z in (-0.7, 0.7)]
    )
    ion = MoleculeConfig(
        atoms=[
            AtomConfig(symbol="He", coords=[0, 0, 0]),
            AtomConfig(
                symbol="H",
                coords=[0, 0, 1.5],
                initialization=AtomInitialization(local_charge=1),
            ),
        ],
        total_charge=1,
    )
    with pytest.raises(ValueError, match="inversion symmetry"):
        NESConfig(system=ion, projection="singlet_odd")
    with pytest.raises(ValueError, match="two-electron atom"):
        NESConfig(system=molecule, integration="atomic_sobol")


def test_atomic_sobol_recovers_normalized_hydrogenic_pair() -> None:
    center = np.array([0.5, -1.5, 0.25])
    system = MoleculeConfig(atoms=[AtomConfig(symbol="He", coords=center.tolist())])
    net = NESNetwork(NESConfig(system=system, integration="atomic_sobol"))
    rng = np.random.default_rng(214)
    x, logq = atomic_sobol(net, rng, 32768)
    radius = np.linalg.norm(x - center, axis=2)
    # Two independent Z=2 hydrogenic 1s densities have <z^2> = 1/4 each.
    weights = (8 / np.pi) ** 2 * np.exp(-4 * radius.sum(1) - logq)
    np.testing.assert_allclose(weights.mean(), 1, atol=5e-4)
    np.testing.assert_allclose(
        weights @ (x[:, :, 2] - center[2]) ** 2 / len(x), 0.25, atol=0.001
    )
    other, _ = atomic_sobol(net, rng, 13)
    assert other.shape == (13, 2, 3) and not np.array_equal(other, x[:13])


def test_projected_ground_removes_null_states_and_centers_at_nucleus() -> None:
    rng = np.random.default_rng(401)
    center = [0.5, 0.25, -0.75]
    system = MoleculeConfig(atoms=[AtomConfig(symbol="He", coords=center)])
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(
                system=system, states=2, layers=1, width=1, projection="singlet_odd"
            )
        )
        p = net.initialize(rng)
        # An s-like product and an odd p-like promotion have only one even root.
        kernel, bias = p["single"][0]
        p["single"] = ((jnp.zeros_like(kernel).at[1, 0].set(1.0), bias),)
        p["weight"] = jnp.array(
            [[[[0.0, 1.0], [0.0, 1.0]]], [[[1.0, 0.0], [0.0, 1.0]]]]
        )
        opt = ResponseConfig(
            fit_samples=32, batch_size=16, chains=8, warmup_sweeps=4, between_sweeps=2
        )
        guide = Guide(net.atoms, net.charges, net.ne, np.array([1.0, 4.0]))
        root = infer_ground(net, p, opt, guide, rng)
        np.testing.assert_allclose(root.center, 2 * np.asarray(center), atol=1e-14)
        assert root.energies.shape == (1,)
        assert abs(root.coefficients[1]) < 1e-12
        np.testing.assert_allclose(root.spins, 0, atol=1e-12)


def test_folded_projection_rejects_a_spurious_resonance_and_preserves_sources() -> None:
    e = np.eye(4)
    v = np.column_stack((0.4 * e[0] + 0.7 * e[1], e[0], e[2]))
    w = np.diag([0.78, 1.5, 0.78, 3.0]) @ v
    # The last column has the right energy expectation but a large action
    # outside the basis and a noisy coupling into the exact bright state.
    w[:, 2] += 0.3 * e[0] + 5 * e[3]
    parent = nes_projection(v.T @ v, v.T @ w, 1, 1e-10)
    shifted = w - 0.78 * v
    model, values = folded_projection(parent, shifted.T @ shifted, 0.03)
    np.testing.assert_allclose(values, [0.0], atol=1e-12)
    np.testing.assert_allclose(model.energy, [0.78, 1.5])
    np.testing.assert_allclose(model.dipoles[:, 0] ** 2, [0.16, 0.49])
    z = np.array([0.78 + 0.003j])
    norm, rho = ValidationFields.from_fields(v, w).measure(
        model.vectors @ model.amplitudes(z), z
    )
    np.testing.assert_allclose(
        norm[0, 0], 0.16 / 0.003**2 + 0.49 / abs(1.5 - z[0]) ** 2
    )
    assert rho.max() < 1e-10
    with pytest.raises(ValueError, match="positive window"):
        folded_projection(parent, shifted.T @ shifted, 0)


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


@pytest.mark.parametrize(("symbol", "count"), [("He", 42250), ("Be", 253500)])
def test_double_replacements_at_nodes_and_euler_identity(
    symbol: str, count: int
) -> None:
    system = AtomBuilder(symbol=symbol)()
    assert NESNetwork(NESConfig(system=system, states=10)).second_indices().shape == (
        count,
        6,
    )
    rng = np.random.default_rng(578)
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(system=system, states=2, determinants=2, width=3, layers=1)
        )
        p = net.initialize(rng)
        p["weight"] = p["weight"].at[1, 0, 0].set(0)
        x = jnp.asarray(rng.normal(size=(net.ne, 3)))
        index = net.second_indices()
        assert np.all(index[:, 2] < index[:, 3])
        assert len(np.unique(index, axis=0)) == len(index)
        _, columns = net.amplitudes(p, x, jnp.asarray(index))
        first = columns[: p["weight"].size].reshape(p["weight"].shape)
        second = columns[p["weight"].size :]
        for j in range(1, net.ne):
            ids = np.flatnonzero(np.all(index[:, :4] == [1, 0, 0, j], axis=1))
            block = second[ids].reshape(4, 4)
            np.testing.assert_allclose(
                block @ p["weight"][1, 0, j], first[1, 0, 0], atol=1.0e-13
            )
            u, v = rng.normal(size=(2, 4))

            def replaced(t: float) -> jax.Array:
                a = p["weight"].at[1, 0, 0].set(u).at[1, 0, j].add(t * v)
                return net.states({**p, "weight": a}, x)[1]

            np.testing.assert_allclose(
                u @ block @ v, (replaced(1.0) - replaced(-1.0)) / 2, atol=1.0e-13
            )
        if symbol == "Be":
            _, swapped = net.amplitudes(
                p, x.at[:2].set(x[:2][::-1]), jnp.asarray(index)
            )
            np.testing.assert_allclose(swapped, -columns, atol=1.0e-13)


def test_graph_pivots_protect_sources_and_single_replacements() -> None:
    rng = np.random.default_rng(111)
    graph = rng.normal(size=(24, 11))
    graph[:, 3] = graph[:, 2]
    graph[:, 4] = graph[:, 0] + graph[:, 2]
    graph[:, 9] = 0
    graph[:, 10] = graph[:, 6] * 3
    with jax.enable_x64():
        order, residual, rank = graph_pivots(graph.copy(), 1, 3, 7, 1e-7)
        short, _, _ = graph_pivots(graph.copy(), 1, 3, 2, 1e-7)
    assert rank == 3 and len(order) == 4
    np.testing.assert_array_equal(short, order[:2])
    assert set(order).isdisjoint({0, 5})
    candidate = graph[:, 4:]
    normalized = candidate / np.maximum(np.linalg.norm(candidate, axis=0), 1.0e-20)
    for i, pick in enumerate(order):
        selected = np.column_stack((graph[:, :3], candidate[:, order[:i]]))
        q, _ = np.linalg.qr(selected)
        lengths = np.linalg.norm(normalized - q @ (q.T @ normalized), axis=0)
        np.testing.assert_allclose(residual[i], lengths.max(), atol=1.0e-13)
        np.testing.assert_allclose(residual[i], lengths[pick], atol=1.0e-13)


def test_nested_ritz_and_diagnostic_svd_use_fixed_subspaces() -> None:
    rng = np.random.default_rng(39)
    v = rng.normal(size=(40, 9))
    v[:, 5] = v[:, 1] + v[:, 2]
    w = rng.normal(size=v.shape)
    w[:, 5] = w[:, 1] + w[:, 2]
    fits = nested_projections(v.T @ v, v.T @ w, 2, 1.0e-8, (5, 7, 9))
    assert [len(f.energy) for f in fits] == [5, 6, 8]
    z = 0.78 + 0.003j
    c, ranks, fitted = minimum_residual(v, w, fits, z, 1.0e-10)
    assert ranks == [5, 6, 8]
    previous = np.empty((len(v), 0))
    blind = ValidationFields.from_fields(v, w)
    for model, coeff, fit_rho in zip(fits, c, fitted, strict=True):
        m = len(model.vectors)
        phi = v[:, :m] @ model.vectors
        np.testing.assert_allclose(phi @ (phi.T @ previous), previous, atol=1.0e-12)
        np.testing.assert_allclose(phi @ model.dipoles, v[:, :2], atol=1.0e-12)
        previous = phi
        operator = w[:, :m] - z * v[:, :m]
        exact = np.linalg.lstsq(operator, v[:, :2], rcond=1.0e-10)[0]
        np.testing.assert_allclose(operator @ coeff, operator @ exact, atol=1.0e-12)
        _, rho = blind.measure(coeff[None], np.array([z]))
        expected = np.linalg.norm(operator @ exact - v[:, :2], axis=0) / np.linalg.norm(
            v[:, :2], axis=0
        )
        np.testing.assert_allclose(rho[0], expected)
        np.testing.assert_allclose(fit_rho, expected)


def test_radial_response_preserves_nes_and_dipole_symmetries() -> None:
    center = np.array([0.25, -0.5, 1.0])
    system = MoleculeConfig(atoms=[AtomConfig(symbol="He", coords=center.tolist())])
    opt = NESConfig(
        system=system,
        states=2,
        layers=1,
        width=3,
        projection="singlet_odd",
        integration="atomic_sobol",
        radial_order=2,
    )
    rng = np.random.default_rng(932)
    with jax.enable_x64():
        net = NESNetwork(opt)
        p = net.initialize(rng)
        guide = Guide(net.atoms, net.charges, net.ne, np.array([1.0, 4.0]))
        root = infer_ground(
            net, p, ResponseConfig(fit_samples=1024, batch_size=128), guide, rng
        )
        assert root.initial_energy is not None and root.energy <= root.initial_energy
        assert root.coefficients.shape == (2,)
        assert root.radial_coefficients is not None
        assert root.radial_coefficients.shape == (5,)
        fields = NESFields(net, p, root, (0, 2))
        y = jnp.asarray(rng.normal(size=(2, 3)))
        x = y + center
        v, w, spin = jax.jit(fields.fields)(x)
        np.testing.assert_allclose(spin, 0, atol=1e-12)
        assert np.isfinite(w).all()
        np.testing.assert_allclose(v[1:3], -v[0] * y.sum(0)[jnp.array([0, 2])])
        _, states = net.frozen_amplitudes(p, x, derivatives=False)
        np.testing.assert_allclose(v[3:5], states)
        # The first radial product has equal core exponents and no powers.
        channels = v[5:].reshape(2, -1)
        expected = y.sum(0) * jnp.exp(-2 * jnp.linalg.norm(y, axis=1).sum())
        np.testing.assert_allclose(channels[:, 0], expected[jnp.array([0, 2])])
        reflected = fields.values(jnp.asarray(center) - y)
        np.testing.assert_allclose(reflected[1:], -v[1:], atol=1e-12)
        np.testing.assert_allclose(reflected[0], v[0], atol=1e-12)


def test_action_ordered_projection_preserves_exact_low_mode() -> None:
    # The high mode has sampled leakage onto an exact low mode.
    v = np.eye(3)[:, :2]
    w = np.array([[0.78, 0.1], [0.0, 3.0], [0.0, 1.0]])
    s, t = v.T @ v, v.T @ w
    model = nes_projection(s, t, 1, 1e-10)
    exact = np.diag([0.78, 3.0])
    # An invariant subspace gives the physical poles and source strengths.
    resolved = action_ordered_projection(model, exact, exact @ exact)
    np.testing.assert_allclose(resolved.energy, [0.78, 3.0])
    np.testing.assert_allclose(resolved.dipoles[:, 0] ** 2, [1.0, 0.0], atol=1e-13)
    improved = action_ordered_projection(model, t, w.T @ w)
    assert abs(improved.energy[0] - 0.78) < abs(model.energy[0] - 0.78)
    np.testing.assert_allclose(
        improved.vectors @ improved.dipoles, [[1], [0]], atol=1e-13
    )


def test_radial_config_rejects_incompatible_spaces() -> None:
    with pytest.raises(ValueError, match="opposite spins and Sobol"):
        NESConfig(radial_order=2)
    with pytest.raises(ValueError, match="derivative screening"):
        NESConfig(
            system=AtomBuilder(symbol="He")(),
            radial_order=2,
            projection="singlet_odd",
            integration="atomic_sobol",
            second_order_columns=(10,),
        )


def test_molecular_sobol_integrates_two_center_density() -> None:
    system = MoleculeConfig(
        atoms=[AtomConfig(symbol="H", coords=[0, 0, z]) for z in (-0.7, 0.7)]
    )
    net = NESNetwork(NESConfig(system=system, integration="molecular_sobol"))
    rng = np.random.default_rng(301)
    x, logq = molecular_sobol(net, rng, 65536)
    distance = np.linalg.norm(x[:, :, None] - np.asarray(net.atoms), axis=3)
    core = np.exp(-2 * distance).mean(2) / np.pi
    tail = np.exp(-distance / 8).mean(2) / (8 * np.pi * 8**3)
    # A specific assignment of a compact and a diffuse electron integrates to one.
    weight = core[:, 0] * tail[:, 1] * np.exp(-logq)
    np.testing.assert_allclose(weight.mean(), 1, atol=0.003)
    np.testing.assert_allclose(weight @ x[:, 0, 2] ** 2 / len(x), 1 + 0.7**2, atol=0.02)


def test_heteronuclear_replacements_preserve_fermionic_exchange() -> None:
    system = MoleculeConfig(
        atoms=[
            AtomConfig(symbol="Li", coords=[0, 0, 0]),
            AtomConfig(symbol="H", coords=[0, 0, 3]),
        ]
    )
    rng = np.random.default_rng(83)
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(
                system=system,
                states=2,
                determinants=2,
                width=4,
                layers=1,
                envelope_scales=(0.25,),
                radial_order=2,
                integration="molecular_sobol",
            )
        )
        p = net.initialize(rng)
        assert net.radial is not None
        root = GroundRoot(
            -8.0,
            np.array([0.7, -0.2]),
            np.array([0.0, 0.0, 2.0]),
            np.zeros(2),
            np.zeros(2),
            1.0,
            radial_coefficients=rng.normal(size=1 + len(net.radial.even)),
        )
        fields = NESFields(net, p, root, (0, 2))
        x = jnp.asarray(rng.normal(size=(4, 3)))
        # Compare against explicit one-column replacements on both spin blocks.
        blocks = net.orbitals(p, x)
        replacement = net.orbitals(
            {**p, "log_decay": p["log_decay"] + jnp.log(0.25)}, x
        )
        expected = jnp.zeros(2)
        for i, block in enumerate(blocks):
            for j in range(block.shape[-1]):
                modified = list(blocks)
                modified[i] = block.at[..., j].set(replacement[i][..., j])
                expected += net.combine(tuple(modified))
        value = fields.values(x)
        np.testing.assert_allclose(value[5:7], expected, atol=1e-14)
        assert np.linalg.norm(value[7:]) > 1e-10
        for permutation in [[1, 0, 2, 3], [0, 1, 3, 2]]:
            np.testing.assert_allclose(
                fields.values(x[jnp.array(permutation)]), -value, atol=1e-14
            )


def test_projected_multicenter_response_inverts_about_molecular_center() -> None:
    center = np.array([1.0, -1.0, 0.25])
    system = MoleculeConfig(
        atoms=[
            AtomConfig(symbol="H", coords=(center + np.array([0, 0, z])).tolist())
            for z in (-0.7, 0.7)
        ]
    )
    rng = np.random.default_rng(630)
    with jax.enable_x64():
        net = NESNetwork(
            NESConfig(
                system=system,
                states=2,
                width=4,
                layers=1,
                projection="singlet_odd",
                integration="molecular_sobol",
                envelope_scales=(0.5,),
                radial_order=1,
            )
        )
        p = net.initialize(rng)
        assert net.radial is not None
        root = GroundRoot(
            -1.0,
            np.array([1.0, 0.0]),
            2 * center,
            np.zeros(2),
            np.zeros(2),
            1.0,
            radial_coefficients=rng.normal(size=1 + len(net.radial.even)),
        )
        fields = NESFields(net, p, root, (0, 2))
        x = jnp.asarray(rng.normal(size=(2, 3)))
        v, w, spin = jax.jit(jax.vmap(fields.fields))(
            jnp.stack((x + center, -x + center))
        )
        np.testing.assert_allclose(spin, 0, atol=1e-12)
        for a in (v, w):
            np.testing.assert_allclose(a[0, 0], a[1, 0], atol=1e-12)
            np.testing.assert_allclose(a[0, 1:], -a[1, 1:], atol=1e-12)
            assert np.isfinite(a).all()


def test_residual_split_in_the_retained_validation_metric() -> None:
    rng = np.random.default_rng(312)
    v, w = rng.normal(size=(2, 90, 7))
    # The source columns span the first two directions before mixing.
    u = np.zeros((7, 5))
    u[:2, :2] = np.eye(2)
    u[:, 2:] = rng.normal(size=(7, 3))
    u = u @ rng.normal(size=(5, 5))
    model = Ritz(np.linspace(0.2, 0.9, 5), u, rng.normal(size=(5, 2)))
    z = np.array([0.28 + 0.01j, 0.73 + 0.01j])
    diagnostic = response_defect(model, z, v.T @ v, v.T @ w, w.T @ w)
    basis, tri = np.linalg.qr(v @ u)
    c = u @ model.amplitudes(z)
    r = w @ c - z[:, None, None] * (v @ c) - v[:, :2]
    inside = basis @ (basis.T @ r)
    mass = np.linalg.norm(v[:, :2], axis=0)
    for key, diff in (
        ("in_space_residual", inside),
        ("out_of_space_residual", r - inside),
    ):
        np.testing.assert_allclose(
            diagnostic[key], (np.linalg.norm(diff, axis=1) / mass).T
        )
    outside = (w @ u - basis @ (basis.T @ w @ u)) @ np.linalg.inv(tri)
    floor = np.linalg.svd(outside, compute_uv=False)[-1]
    np.testing.assert_allclose(diagnostic["minimum_action_leakage"], floor)
    assert np.all(
        diagnostic["leakage_residual_floor"]
        <= diagnostic["out_of_space_residual"] + 1e-10
    )
    with pytest.raises(ValueError, match="contain the sources"):
        response_defect(
            Ritz(model.energy, u[::-1], model.dipoles), z, v.T @ v, v.T @ w, w.T @ w
        )


def test_small_residuals_across_a_band_and_multiple_prefixes() -> None:
    rng = np.random.default_rng(55)
    v = rng.normal(size=(512, 11))
    energy = np.linspace(0.1, 1.1, 11)
    w = v * energy + rng.normal(scale=1e-7, size=v.shape)
    fields = ValidationFields.from_fields(v, w)
    z = np.linspace(0.05, 0.35, 51) + 0.003j
    for m in (6, 11):
        c = np.eye(m, 2) / (energy[None, :m, None] - z[:, None, None])
        _, rho = fields.measure(c, z)
        direct = w[:, :m] @ c - (v[:, :m] @ c) * z[:, None, None] - v[:, :2]
        expected = np.linalg.norm(direct, axis=1) / np.linalg.norm(v[:, :2], axis=0)
        np.testing.assert_allclose(rho, expected, rtol=1e-8)
