# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test signed mode refinement with independent physical rows."""

import numpy as np
import pytest
from jaqmc_contrib_lit.mode_fit import relax_modes
from jaqmc_contrib_lit.orbital import Ritz


def test_mode_solve_matches_augmented_least_squares_and_preserves_metric() -> None:
    rng = np.random.default_rng(23)
    v = rng.normal(size=(50, 7))
    w = rng.normal(size=v.shape)
    s, t, k = v.T @ v, v.T @ w, w.T @ w
    eye = np.eye(7)
    u = eye[:, 2:4]
    norm = np.linalg.norm(v @ u, axis=0)
    e = (u * (t @ u)).sum(0) / norm**2
    offset = np.array([[0.3], [-0.4]])
    model = Ritz(e, u, u.T @ s[:, :1] / norm[:, None] + offset)
    candidates = eye[:, [0, 1, 2, 3, 4, 4, 5, 6]]
    update = relax_modes(model, candidates, eye[:, 1:2], s, t, k, penalty=0.2)
    d = update.trial
    assert d.shape == (7, 4)
    np.testing.assert_allclose(eye[:, 1:4].T @ s @ d, 0, atol=1e-12)
    np.testing.assert_allclose(d.T @ s @ d, np.eye(4), atol=1e-12)
    expected = u.copy()
    for j, shift in enumerate(e):
        a = w - shift * v
        coef = np.linalg.lstsq(
            np.vstack((a @ d, 0.2 * v @ d)),
            np.r_[-a @ u[:, j], np.zeros(len(v))],
            rcond=None,
        )[0]
        expected[:, j] += d @ coef
    x = update.model.vectors
    # Cholesky normalization is upper triangular in the input order.
    change = np.linalg.lstsq(expected, x, rcond=None)[0]
    np.testing.assert_allclose(expected @ change, x, atol=1e-12)
    np.testing.assert_allclose(change[1, 0], 0, atol=1e-12)
    np.testing.assert_allclose(x.T @ s @ x, u.T @ s @ u)
    np.testing.assert_allclose(update.model.energy, (x * (t @ x)).sum(0) / norm**2)
    np.testing.assert_allclose(
        update.model.dipoles, x.T @ s[:, :1] / norm[:, None] + offset
    )
    np.testing.assert_allclose(
        update.movement, (np.linalg.norm(v @ (x - u), axis=0) / norm) ** 2
    )
    flat = relax_modes(model, u, eye[:, 1:2], s, t, k, penalty=0.2)
    np.testing.assert_equal(flat.model.vectors, u)
    assert flat.trial.shape == (7, 0)
    with pytest.raises(ValueError, match="positive"):
        relax_modes(model, candidates, eye[:, 1:2], s, t, k, penalty=0.0)
