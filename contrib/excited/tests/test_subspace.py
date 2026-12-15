# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Physical and numerical invariants for bound-state subspace calculations."""

import numpy as np
import pytest
from jaqmc_contrib_excited.subspace import diagonalize, interior, measure


def test_nonorthogonal_interior() -> None:
    energies = np.array([-3.0, -1.0, -0.7, -0.41, -0.35, -0.27, -0.02, 0.5])
    change = np.random.default_rng(4).normal(size=(len(energies), 10))
    change *= np.geomspace(1.0e-6, 1.0e4, 10)
    s = change.T @ change
    h = change.T @ (energies[:, None] * change)
    result = interior(s, h, -0.33, 3, seed=72)
    np.testing.assert_allclose(result.energies, energies[3:6], atol=1.0e-10)
    np.testing.assert_allclose(
        result.vectors.T @ s @ result.vectors, np.eye(3), atol=1.0e-10
    )
    with pytest.raises(ValueError, match="rank"):
        interior(s, h, -0.33, 9, seed=72)
    with pytest.raises(RuntimeError, match="tolerance"):
        interior(s, h, -0.33, 3, seed=72, max_steps=1)


def test_transition_gauges_and_degeneracy() -> None:
    h = np.diag([-1.0, -0.5, -0.5])
    d = np.zeros((3, 3, 3))
    d[0, 0, 1] = d[0, 1, 0] = 1
    d[2, 0, 2] = d[2, 2, 0] = 2
    g = d @ h - h @ d
    rotation = np.array([[1.0, 0, 0], [0, -0.6, 0.8], [0, 0.8, 0.6]])
    ansatz = np.diag([1.0, 2.0, 3.0]) @ rotation
    s = ansatz.T @ ansatz
    matrix = ansatz.T @ h @ ansatz
    states = diagonalize(s, matrix)
    data = measure(
        states.vectors,
        s,
        matrix,
        ansatz.T @ h @ h @ ansatz,
        ansatz.T @ d @ ansatz + 2 * s,
        ansatz.T @ g @ ansatz,
    )
    assert data.length.sum() == pytest.approx(5 / 3)
    np.testing.assert_allclose(data.velocity, data.length)
    np.testing.assert_allclose(data.residuals, 0, atol=2.0e-8)
    assert data.orthogonality_error < 1.0e-12
