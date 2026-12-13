# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check projected neural corrections against explicit sampled discrepancies."""

import numpy as np
from jaqmc_contrib_lit.nes_projection import nes_projection, orthogonal_extension
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.residual_growth import (
    ground_corrections,
    grow_response,
    residual_pivots,
)


def test_correction_matches_direct_rows_with_out_of_span_action() -> None:
    rng = np.random.default_rng(731)
    v, w = rng.normal(size=(2, 43, 12))
    s, t, k = v.T @ v, v.T @ w, w.T @ w
    old = nes_projection(s[:4, :4], t[:4, :4], 1, 1e-10)
    extra = orthogonal_extension(s, old.vectors, 1e-9)
    model = Ritz(old.energy, np.pad(old.vectors, ((0, 8), (0, 0))), old.dipoles)
    z = np.linspace(0.01, 0.7, 101) + 0.03j
    step = grow_response(model, extra, s, t, k, z, count=2)
    u = v @ model.vectors
    q = np.eye(len(v)) - u @ u.T
    assert len(step.indices) == 2
    for i, correction in zip(step.indices, step.corrections.T, strict=True):
        a = w - z[i] * v
        c = model.vectors @ model.amplitudes(z)[i, :, 0]
        target = q @ (v[:, 0] - a @ c)
        expected = extra @ np.linalg.lstsq(q @ a @ extra, target, rcond=None)[0]
        np.testing.assert_allclose(correction, expected, atol=1e-12)
        np.testing.assert_allclose(
            step.scores[i], np.linalg.norm(target) / (z[i].imag * np.linalg.norm(v @ c))
        )
    union = np.column_stack((step.model.vectors, step.remaining))
    np.testing.assert_allclose(union.T @ s @ union, np.eye(12), atol=1e-11)
    np.testing.assert_allclose(
        step.model.vectors @ step.model.dipoles, np.eye(12, 1), atol=1e-11
    )


def test_shared_expansion_recovers_a_missing_pole() -> None:
    a = np.array([[0.2, 0.05], [0.05, 0.4]])
    z = np.linspace(0.1, 0.45, 71) + 0.003j
    model = Ritz(np.array([0.2]), np.eye(2, 1), np.ones((1, 1)))
    step = grow_response(model, np.eye(2)[:, 1:], np.eye(2), a, a @ a, z, peaks=1)
    assert step.indices.tolist() == [20]
    actual = step.model.vectors @ step.model.amplitudes(z)
    expected = np.linalg.solve(a - z[:, None, None] * np.eye(2), np.eye(2, 1))
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    assert step.remaining.shape == (2, 0)
    done = grow_response(step.model, step.remaining, np.eye(2), a, a @ a, z)
    assert not done.indices.size


def test_pivots_skip_duplicate_weak_residuals() -> None:
    z = np.arange(5) + 0.1j
    c = np.array([[1.0, 0, 1, 0, 1], [0, 2, 0, 3, 0]], complex)
    pivots, scores = residual_pivots(c, np.diag([1.0, 0.01]), z, 3, peaks=2)
    np.testing.assert_allclose(scores, [10, 1, 10, 1, 10])
    assert pivots.tolist() == [1, 0]


def test_ground_updates_satisfy_projected_and_least_squares_equations() -> None:
    rng = np.random.default_rng(345)
    v = rng.normal(size=(40, 6))
    v[:, -1] = v[:, 2] + v[:, 3]
    w = v @ np.diag(np.arange(6.0)) + 0.25 * rng.normal(size=v.shape)
    w[:, -1] = w[:, 2] + w[:, 3]
    s, t, k = v.T @ v, v.T @ w, w.T @ w
    c, rank = ground_corrections(s, t, k)
    assert rank == 4
    np.testing.assert_allclose(np.linalg.norm(v @ c, axis=0), 1.0, atol=1e-10)
    shift = t[0, 0] / s[0, 0]
    op = w - shift * v
    d = np.eye(6)[:, 1:]
    d[0] = -s[0, 1:] / s[0, 0]
    np.testing.assert_allclose((v @ d).T @ (op @ c[:, 0]), 0, atol=1e-10)
    np.testing.assert_allclose((op @ d).T @ (op @ c[:, 1]), 0, atol=1e-10)
