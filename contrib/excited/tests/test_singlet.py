# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent checks of symmetry, Coulomb operators and angular factors."""

import numpy as np
import pytest
from jaqmc_contrib_excited.atomic import atomic_space, kernels
from jaqmc_contrib_excited.singlet import Hidden, integrate
from jaqmc_contrib_excited.subspace import interior


def test_coulomb_ground_expectation() -> None:
    charge = 2.0
    alpha = 1.7
    exponents = np.array([[alpha, alpha, 0.0]])
    s, h = kernels(exponents, exponents, charge, "S")
    assert (h / s).item() == pytest.approx(
        alpha**2 - 2 * charge * alpha + 5 * alpha / 8
    )
    with pytest.raises(ValueError, match="Non-integrable"):
        kernels(exponents, -2 * exponents, charge, "P")


def test_exact_kernel_against_exchange_grid() -> None:
    # A constant tanh hidden unit becomes an exponential with an exact integral.
    hidden = Hidden(
        2.0,
        np.array([[1.2], [2.0]]),
        np.zeros((3, 1)),
        np.array([np.arctanh(0.5)]),
        np.array([0.12]),
    )
    grid = integrate(hidden, 21)
    feature = np.array([[1.2, 2.0, 0.0]])
    gs, hg = kernels(feature, feature, 2.0, "S")
    sp, hp = kernels(feature, feature, 2.0, "P")
    dipole, gradient = kernels(feature, feature, 2.0, "SP")
    for num, exact in (
        (grid.hg / grid.sg, hg / gs),
        (grid.hp[0, 0] / grid.sp[0, 0], hp / sp),
        (grid.dipole[0, 0] / grid.sg, dipole / gs),
        (grid.derivative[0, 0] / grid.sg, gradient / gs),
    ):
        np.testing.assert_allclose(num, exact, rtol=2e-5)
    assert grid.sp.shape == (3, 3)
    np.testing.assert_allclose(grid.hp, grid.hp.T, atol=1.0e-5, rtol=2.0e-5)


def test_helium_high_states() -> None:
    # Wiese & Fuhr, Table 14. Selection uses the total-energy shift alone.
    model = atomic_space(2.0, 7, 7612)
    states = interior(model.overlap, model.hamiltonian, -2.011, 3, seed=8)
    gaps, length, velocity = model.transitions(states)
    reference = np.array([0.0086306, 0.0054073, 0.0036108])
    np.testing.assert_allclose(
        gaps,
        np.array([195274.9067, 196079.0858, 196601.3985]) / 219474.63137,
        atol=1.0e-3,
    )
    np.testing.assert_allclose(length, reference, rtol=0.01)
    np.testing.assert_allclose(velocity, reference, rtol=0.01)


def test_cartesian_action_and_derivative() -> None:
    hidden = Hidden.initialize(2.0, 4, seed=7, radial=3)
    pos = np.array([[0.7, -0.2, 0.1], [0.3, 0.4, 0.5]])

    def evaluate(x: np.ndarray) -> np.ndarray:
        r, s = np.linalg.norm(x, axis=1)
        u = np.linalg.norm(x[0] - x[1])
        a, b = hidden.decay
        tanh = np.tanh(np.array([r, s, u]) @ hidden.kernel + hidden.bias)
        f = np.exp(-a * r - b * s) * tanh
        p = np.exp(-(0.07 + (0.2 + 1j) * hidden.frequency) * r - 2 * s)
        return np.concatenate((f, np.outer(x[0], np.r_[f, p.real, p.imag]).ravel()))

    r, s = np.linalg.norm(pos, axis=1)
    u = np.linalg.norm(pos[0] - pos[1])
    _, hf, _, direct, exchange, derivative = hidden.fields(
        *[np.array([[v]]) for v in (r, s, u)]
    )
    step = 1.0e-4
    basis = np.eye(6).reshape(6, 2, 3)
    forward = np.array([evaluate(pos + step * b) for b in basis])
    backward = np.array([evaluate(pos - step * b) for b in basis])
    lap = (forward + backward - 2 * evaluate(pos)).sum(0) / step**2
    action = -lap / 2 + (-2 / r - 2 / s + 1 / u) * evaluate(pos)
    expected = np.r_[
        hf[0], (pos[0, :, None] * direct + pos[1, :, None] * exchange).ravel()
    ]
    np.testing.assert_allclose(action, expected, atol=2.0e-7)
    jac = (forward - backward)[:, 4:].reshape(2, 3, 3, -1).sum(0) / (2 * step)
    np.testing.assert_allclose(
        np.trace(jac, axis1=0, axis2=1) / 3, derivative[0], atol=1.0e-8
    )
