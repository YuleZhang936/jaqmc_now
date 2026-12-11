# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.frequency import (
    band_loss,
    projected_space,
    rational_coefficients,
    simpson_grid,
)
from jaqmc_contrib_lit.frequency_run import field_moments, measurements


def test_frequency_expansion_and_joint_gradients() -> None:
    rng = np.random.default_rng(18)
    with jax.enable_x64():
        grid, weight = simpson_grid(0.75, 1.05, 0.003)
        assert len(grid) == 201
        for n in range(4):
            np.testing.assert_allclose(
                weight @ grid**n, (1.05 ** (n + 1) - 0.75 ** (n + 1)) / ((n + 1) * 0.3)
            )
        z = jnp.asarray(grid + 0.003j)
        p = jnp.array([0.8, 0.95])
        pure = jnp.array([[[1.0], [0.0]]])
        np.testing.assert_allclose(
            rational_coefficients(pure, p, z)[:, 0, 0], 1 / (p[0] - z), rtol=2e-14
        )
        raw = rng.normal(size=(9, 9))
        a = jnp.asarray((raw + raw.T) / 2)
        src = jnp.asarray(rng.normal(size=(9, 2)))
        mix = jnp.asarray(rng.normal(size=(5, 2, 2)) * 0.04)
        theta = jnp.asarray(rng.normal(size=(9, 3)))

        def objective(theta: jax.Array, mix: jax.Array, poles: jax.Array) -> jax.Array:
            v = jnp.column_stack((src, jnp.tanh(theta)))
            return band_loss(mix, poles, v, a @ v, z, jnp.asarray(weight))

        params = (theta, mix, p)
        grads = jax.grad(objective, argnums=(0, 1, 2))(*params)
        for i, param in enumerate(params):
            shift = rng.normal(size=param.shape)
            plus = list(params)
            minus = list(params)
            eps = 1e-7
            plus[i] = param + eps * shift
            minus[i] = param - eps * shift
            finite = (objective(*plus) - objective(*minus)) / (2 * eps)
            np.testing.assert_allclose(jnp.sum(grads[i] * shift), finite, rtol=2e-6)
        c = rational_coefficients(mix, p, jnp.array([1e12 * 1j]))
        np.testing.assert_allclose(-1e12j * c[0], np.eye(5, 2), atol=5e-13)


def test_full_projected_space_and_rank_deficiency() -> None:
    rng = np.random.default_rng(712)
    a = rng.normal(size=(8, 8))
    a = (a + a.T) / 2
    v = rng.normal(size=(8, 8))
    v = np.column_stack((v, v[:, 0], v[:, 4]))
    w = a @ v
    g = np.ones(8) / np.sqrt(8)
    z = np.linspace(0.3, 0.7, 17) + 0.003j
    model = projected_space(v, w, g, 2, 1e-10)
    assert len(model.energy) == 8
    c = model.vectors @ model.amplitudes(z)
    x = np.linalg.solve(
        a - z[:, None, None] * np.eye(8), np.broadcast_to(v[:, :2], (len(z), 8, 2))
    )
    n, r, s = measurements(v, w, g, c, z)
    np.testing.assert_allclose(n, (abs(x) ** 2).sum(1), rtol=1e-11)
    np.testing.assert_allclose(s, (v[:, :2] ** 2).sum(0))
    assert np.max(r) < 1e-10


def test_full_be_networks_are_independent_and_antisymmetric() -> None:
    from jaqmc_contrib_lit.frequency import FrequencyBank
    from jaqmc_contrib_lit.ground import Ground

    from jaqmc.app.molecule.data import MoleculeData
    from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow

    parent = MoleculeTrainWorkflow.from_config(
        [
            {
                "system": {"module": "atom", "symbol": "Be"},
                "wf": {
                    "ndets": 2,
                    "hidden_dims_single": [8, 8],
                    "hidden_dims_double": [4, 4],
                },
            }
        ]
    )
    system = parent.system() if callable(parent.system) else parent.system
    parent.wf.nspins = system.electron_spins
    rng = np.random.default_rng(21)
    with jax.enable_x64():
        x = jnp.asarray(rng.normal(size=(4, 3)))
        data = MoleculeData(
            electrons=x, atoms=jnp.zeros((1, 3)), charges=jnp.array([4.0])
        )
        params = jax.tree.map(
            lambda value: value.astype(jnp.float64),
            parent.wf.init_params(data, jax.random.key(21)),
        )
        g = Ground(system, parent.wf, data, params, -14.6, 0)
        bank = FrequencyBank(g, (2,))
        p = bank.initialize(3, rng)
        b = bank.values(p, x)
        np.testing.assert_allclose(
            bank.values(p, x.at[:2].set(x[:2][::-1])), -b, rtol=1e-11, atol=1e-16
        )
        kernel = jax.tree.leaves(p["params"]["orbital_layer"])[0]
        orig = jax.tree.leaves(params["params"]["orbital_layer"])[0]
        np.testing.assert_equal(np.any(kernel != orig, axis=1).sum(-1), np.ones((3, 2)))
        changed = jax.tree.map(lambda v: v.at[1].multiply(1.1), p)
        after = bank.values(changed, x)
        np.testing.assert_array_equal(after[np.array([0, 2])], b[np.array([0, 2])])
        assert float(abs(after[1] - b[1])) > 1e-12
        v, w = bank.fields(p, x)
        h = 1e-4
        shifts = h * np.eye(12).reshape(12, 4, 3)
        neighbors = jax.vmap(lambda q: bank.values(p, q))(
            jnp.asarray(np.concatenate((x + shifts, x - shifts)))
        )
        fd = bank.potential(x) * v - 0.5 * (neighbors.sum(0) - 24 * v) / h**2
        np.testing.assert_allclose(w, fd, rtol=2e-5, atol=2e-8)


def test_frequency_controls_match_direct_real_least_squares() -> None:
    from jaqmc_contrib_lit.frequency_diagnostics import (
        fixed_pole_fit,
        minimum_residual,
    )

    rng = np.random.default_rng(9)
    v = rng.normal(size=(15, 4))
    h = rng.normal(size=(15, 15))
    w = (h + h.T) @ v
    poles = np.array([0.47, 0.62, 0.83, 0.97])
    gamma = rng.normal(size=(4, 4, 2))
    z = np.linspace(0.5, 0.95, 17) + 0.021j
    weight = np.linspace(1, 2, len(z))
    weight /= weight.sum()
    qr = np.linalg.qr(np.column_stack((w, v)), mode="r")
    qw, qv = np.hsplit(qr, 2)
    zz = np.r_[z, 0.711 + 0.021j]
    fit, rank = fixed_pole_fit(qv, qw, z, weight, poles, gamma, zz)
    f = poles / (z[:, None] * (poles - z[:, None]))
    matrix = (
        (w - z[:, None, None] * v)[:, :, None, :]
        * f[:, None, :, None]
        * np.sqrt(weight)[:, None, None, None]
    ).reshape(-1, 16)
    rhs = ((w[:, :2] / z[:, None, None]) * np.sqrt(weight)[:, None, None]).reshape(
        -1, 2
    )
    g, *_ = np.linalg.lstsq(
        np.vstack((matrix.real, matrix.imag)),
        np.vstack((rhs.real, rhs.imag)),
        rcond=None,
    )
    target = (
        np.einsum(
            "qk,kja->qja",
            poles / (zz[:, None] * (poles - zz[:, None])),
            g.reshape(4, 4, 2),
        )
        - np.eye(4, 2) / zz[:, None, None]
    )
    assert rank == len(poles)
    zero, zero_rank = fixed_pole_fit(qv, qw, z, weight, np.zeros_like(poles), gamma, zz)
    assert zero_rank == 0
    np.testing.assert_allclose(zero, -np.eye(4, 2) / zz[:, None, None])
    np.testing.assert_allclose(fit, target, atol=3e-10)
    free = minimum_residual(qv, qw, zz, 2)
    for i, node in enumerate(zz):
        d = w - node * v
        np.testing.assert_allclose(d.conj().T @ (d @ free[i] - v[:, :2]), 0, atol=1e-11)
    for fields in (fit, free):
        raw = field_moments(v, w, 2.0, fields, zz)
        thin = field_moments(qv, qw, 2.0, fields, zz)
        for got, expected in zip(thin, raw, strict=True):
            np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_residual_enrichment_selects_orthogonal_real_targets() -> None:
    from jaqmc_contrib_lit.frequency_enrichment import residual_targets

    rng = np.random.default_rng(237)
    v = rng.normal(size=(24, 6))
    h = rng.normal(size=(24, 24))
    w = (h + h.T) @ v
    stack = np.column_stack((w, v))
    fit = np.linalg.qr(stack, mode="r")
    weighted = stack * rng.uniform(0.4, 1.2, size=(24, 1))
    dev = np.linalg.qr(weighted, mode="r")
    z = np.linspace(0.3, 1.7, 21) + 0.025j
    target, indices, axis = residual_targets(fit, 1, dev, z, 2, 3, 1e-10)
    np.testing.assert_allclose(v.T @ (stack @ target), 0, atol=2e-11)
    t = weighted @ target
    norm = (weighted[:, 6:8] ** 2).sum() / 2
    np.testing.assert_allclose(t.T @ t / norm, np.eye(3), atol=1e-11)
    assert np.all((indices >= 0) & (indices < len(z))) and np.all(
        (axis >= 0) & (axis < 2)
    )

    invariant = np.linalg.qr(np.column_stack((2 * v, v)), mode="r")
    with pytest.raises(ValueError, match="fewer independent directions"):
        residual_targets(invariant, 1, invariant, z, 2, 1, 1e-10)
