# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
from jaqmc_contrib_lit.bounds import (
    Objective,
    bound_loss_gradient,
    fit_bounds,
    measure_bounds,
    minimum_action,
)
from jaqmc_contrib_lit.frequency import simpson_grid


def test_nested_bounds_converge_to_exact_resolvent() -> None:
    rng = np.random.default_rng(413)
    energies = np.linspace(-0.5, 2, 9)
    v = rng.normal(size=(9, 9))
    w = energies[:, None] * v
    omega, eta = energies[4], 0.013
    exact = v[:, 0] / (energies - omega - 1j * eta)
    lit = np.vdot(exact, exact).real
    lower, upper = [], []
    for dim in (1, 4, 9):
        vs, ws = v[:, :dim], w[:, :dim]
        coeff = fit_bounds(vs, ws, omega, eta)
        complex_fit = np.linalg.lstsq(
            ws - (omega + 1j * eta) * vs, v[:, 0], rcond=None
        )[0]
        np.testing.assert_allclose(
            coeff[:, 0] + 1j * coeff[:, 1], complex_fit, rtol=1e-10
        )
        m = measure_bounds(vs, ws, omega, eta, coeff)
        lower.append(m.lower)
        upper.append(m.upper)
        direct = (energies - omega - 1j * eta) * (
            vs @ (coeff[:, 0] + 1j * coeff[:, 1])
        ) - v[:, 0]
        np.testing.assert_allclose(
            m.rho_squared,
            np.vdot(direct, direct).real / (v[:, 0] @ v[:, 0]),
            atol=1e-14,
        )
        np.testing.assert_allclose(m.gap_mismatch, 0, atol=1e-14)
        if dim < 9:
            assert m.lower < lit < m.upper
            assert abs(m.harmonic_lit / lit - 1) <= m.relative_half_width
        else:
            np.testing.assert_allclose(
                vs @ coeff, np.c_[exact.real, exact.imag], atol=2e-11
            )
            np.testing.assert_allclose([m.lower, m.upper, m.response_norm_squared], lit)
    assert np.all(np.diff(lower) > 0) and np.all(np.diff(upper) < 0)
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_bounds(v[:, [0, 0]], w[:, [0, 0]], omega, eta)


def test_held_out_skew_and_invalid_interval() -> None:
    rng = np.random.default_rng(701)
    v, w = rng.normal(size=(2, 16, 4))
    c = fit_bounds(v, w, 0.43, 0.2)
    # Independent field rows need not produce a self-adjoint empirical Hamiltonian.
    w = 20 * rng.normal(size=v.shape)
    m = measure_bounds(v, w, 0.43, 0.2, c)
    assert m.lower < 0 and not m.interval_valid
    assert np.isnan([m.harmonic_lit, m.relative_half_width, m.log_ratio]).all()
    assert abs(m.skew_correction) > 1e-4
    np.testing.assert_allclose(m.skew_correction, m.gap_mismatch, rtol=1e-11)

    v = np.eye(2)
    w = np.array([[0.0, 1.0], [0.0, 0.0]])
    c = fit_bounds(v, w, 0, 1)
    inverted = measure_bounds(v, w, 0, 1, c)
    np.testing.assert_allclose([inverted.lower, inverted.upper], [1, 0.5])
    assert not inverted.interval_valid and np.isnan(inverted.harmonic_lit)


@pytest.mark.parametrize("objective", ["log_ratio", "difference"])
def test_profiled_field_gradient(objective: Objective) -> None:
    rng = np.random.default_rng(49)
    v, w = rng.normal(size=(2, 17, 6))
    z = np.array([0.11, 0.42, 0.87])
    weights = np.array([1.0, 4.0, 1.0])
    _, dv, dw = bound_loss_gradient(v, w, z, 0.07, weights, objective, frozen=2)
    for _ in range(8):
        hv, hw = rng.normal(size=(2, *v.shape))
        hv[:, :2] = hw[:, :2] = 0
        eps = 1e-6
        plus, minus = [
            bound_loss_gradient(v + h * hv, w + h * hw, z, 0.07, weights, objective, 2)[
                0
            ]
            for h in (eps, -eps)
        ]
        np.testing.assert_allclose(
            np.sum(dv * hv[:, 2:] + dw * hw[:, 2:]),
            (plus - minus) / (2 * eps),
            rtol=1e-6,
            atol=3e-8,
        )


def test_he_frozen_space_first_line() -> None:
    path = Path(__file__).parents[1] / "examples/closed_shell/frozen_he/fields.npz"
    with np.load(path) as data:
        fits = data["fit"][-1] / np.sqrt(data["fit_g2"][-1, :, None, None])
        blind = data["blind"] / np.sqrt(data["blind_g2"][:, None, None])
    w, v = np.hsplit(np.vstack(blind) / np.sqrt(len(blind)), 2)
    omega, eta = 0.77975, 0.003
    m = minimum_action(v, w, omega + eta * 1j)
    cap = (1.01 * np.linalg.norm(v[:, 0]) / m) ** 2
    np.testing.assert_allclose([m, cap], [0.1924522273, 21.18402723])
    records = []
    for factor in fits:
        fw, fv = np.hsplit(factor, 2)
        c = fit_bounds(fv, fw, omega, eta)
        held = [
            measure_bounds(bv, bw, omega, eta, c)
            for bw, bv in map(lambda b: np.hsplit(b, 2), blind)
        ]
        records.append(
            np.mean(
                [
                    [r.lower, r.upper, r.response_norm_squared, np.sqrt(r.rho_squared)]
                    for r in held
                ],
                axis=0,
            )
        )
    np.testing.assert_allclose(
        np.median(records, axis=0),
        [7.040282, 45491.021822, 0.961482, 0.729476],
        rtol=1e-6,
    )
    grid, weights = simpson_grid(0.750, 0.810, eta)
    assert len(grid) == 41 and not np.isclose(grid, omega).any()
    np.testing.assert_allclose(weights[[0, 1, 2, -1]], np.array([1, 4, 2, 1]) / 120)


def test_ferminet_parameter_gradient_with_fixed_importance_weights() -> None:
    import jax
    import jax.numpy as jnp
    from jaqmc_contrib_lit.frequency import FrequencyBank
    from jaqmc_contrib_lit.ground import Ground

    from jaqmc.app.molecule.data import MoleculeData
    from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow

    model = MoleculeTrainWorkflow.from_config(
        [
            {
                "system": {"module": "atom", "symbol": "He"},
                "wf": {
                    "ndets": 2,
                    "hidden_dims_single": [4],
                    "hidden_dims_double": [2],
                },
            }
        ]
    )
    system = model.system() if callable(model.system) else model.system
    model.wf.nspins = system.electron_spins
    rng = np.random.default_rng(451)
    with jax.enable_x64():
        x = rng.normal(size=(9, 2, 3))
        data = MoleculeData(
            electrons=jnp.asarray(x[0]),
            atoms=jnp.zeros((1, 3)),
            charges=jnp.array([2.0]),
        )
        params = jax.tree.map(
            lambda leaf: leaf.astype(jnp.float64),
            model.wf.init_params(data, jax.random.key(3)),
        )
        bank = FrequencyBank(Ground(system, model.wf, data, params, -2.9, 0), (2,))
        p = bank.initialize(1, rng)
        s, act, _ = bank.source_fields(x, np.zeros(3))
        weights = rng.uniform(0.5, 1.5, size=(len(x), 1))
        gain = 4.3
        nodes, quad = np.array([0.75, 0.88]), np.array([3.0, 1.0])

        def fields(network: dict) -> tuple[np.ndarray, np.ndarray]:
            v, w = bank.batched_fields(network, x)
            return np.column_stack((s, v * gain)) * weights, np.column_stack(
                (act, w * gain)
            ) * weights

        v, w = fields(p)
        _, dv, dw = bound_loss_gradient(v, w, nodes, 0.03, quad, "log_ratio")
        grad = bank.pull_fields(p, x, weights * gain, dv, dw, batch_size=4)
        direction = jax.tree.map(lambda leaf: rng.normal(size=leaf.shape), p)
        derivative = sum(jax.tree.leaves(jax.tree.map(jnp.vdot, grad, direction)))
        eps = 1e-6
        values = []
        for h in (eps, -eps):
            trial = jax.tree.map(lambda a, d: a + h * d, p, direction)
            vt, wt = fields(trial)
            values.append(
                bound_loss_gradient(vt, wt, nodes, 0.03, quad, "log_ratio")[0]
            )
        np.testing.assert_allclose(
            derivative, (values[0] - values[1]) / (2 * eps), rtol=1e-6, atol=3e-8
        )
