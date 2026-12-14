# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare the compressed band fit against constrained row-wise least squares."""

import numpy as np
import pytest
from jaqmc_contrib_lit.band_fit import (
    dress_low_band,
    locked_projection,
    project_low_band,
    solve_band,
)
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms


@pytest.mark.parametrize("limit", [2, 32])
def test_band_fit_error_on_asymmetric_actions(limit: int) -> None:
    rng = np.random.default_rng(123)
    n, split = 44, 5
    v, _ = np.linalg.qr(rng.normal(size=(85, n)))
    energy = np.linspace(0.12, 1.55, n)
    a = v * energy + 0.013 * rng.normal(size=v.shape)
    u, _ = np.linalg.qr(rng.normal(size=(n, n)))
    raw = v @ u.T
    action = a @ u.T
    model = Ritz(energy, u, u[:1].T)
    forms = ResponseForms.project(u, 1, raw.T @ raw, raw.T @ action, action.T @ action)
    z = np.linspace(0.08, 0.26, 99) + 0.003j
    result = solve_band(model, forms, z, energy[split - 1], tolerance=1e-7, limit=limit)
    computed = u.T @ result.coefficients
    expected = model.amplitudes(z)[:, :, 0].T.copy()
    for i, shift in enumerate(z):
        op = a - shift * v
        rhs = raw[:, 0] - op[:, :split] @ expected[:split, i]
        expected[split:, i] = np.linalg.lstsq(op[:, split:], rhs, rcond=None)[0]
    relative = np.linalg.norm(computed - expected, axis=0) / np.linalg.norm(
        computed, axis=0
    )
    np.testing.assert_array_less(relative, result.relative_bound + 1e-11)
    assert result.relative_bound.max() <= 1e-7
    assert len(result.indices) > 0
    if limit == 2:
        assert len(result.direct) > 0
    else:
        assert len(result.direct) == 0
        assert len(result.indices) < n - split


def test_reproject_band_preserves_source_and_treats_only_low_block() -> None:
    t = np.array([[0.2, 0.02, 5], [0.04, 0.3, 5], [0.23, 0.71, 4]])
    m = Ritz(np.array([0.18, 0.32, 0.8]), np.eye(3), np.array([[1.0], [0.5], [0.1]]))
    r = project_low_band(m, t, 0.45)
    h = r.vectors @ np.diag(r.energy) @ r.vectors.T
    np.testing.assert_allclose(
        h, [[0.2, 0.03, 0], [0.03, 0.3, 0], [0, 0, 0.8]], atol=1e-14
    )
    np.testing.assert_allclose(r.vectors @ r.dipoles, m.dipoles)
    forms = ResponseForms.project(r.vectors, 1, np.eye(3), t, t.T @ t)
    z = np.array([0.3, 0.4]) + 0.003j
    expected = (r.vectors @ r.amplitudes(z))[:, :, 0].T
    result = solve_band(r, forms, z, np.inf)
    np.testing.assert_allclose(result.coefficients, expected)
    assert not len(result.indices)
    with pytest.raises(ValueError, match="common positive width"):
        solve_band(r, forms, z + np.array([0, 0.01j]), 0.45)


def test_low_mode_dressing_matches_direct_full_action_minimum() -> None:
    rng = np.random.default_rng(673)
    v, _ = np.linalg.qr(rng.normal(size=(31, 9)))
    energies = np.arange(1, 10) * 0.1
    action = v * energies + 0.03 * rng.normal(size=v.shape)
    dipole = rng.normal(size=(9, 1))
    m = Ritz(energies, np.eye(9), dipole)
    forms = ResponseForms.project(
        m.vectors, 1, v.T @ v, v.T @ action, action.T @ action
    )
    result = dress_low_band(m, forms, 0.15)
    shifted = action - energies[0] * v
    b = np.linalg.lstsq(shifted[:, 1:], -shifted[:, 0], rcond=None)[0]
    expected = np.r_[1, b]
    expected /= np.linalg.norm(expected)
    actual = result.vectors[:, 0]
    np.testing.assert_allclose(abs(expected @ actual), 1.0, atol=1e-12)
    np.testing.assert_allclose(result.energy[0], (v @ expected) @ (action @ expected))
    np.testing.assert_allclose(result.vectors.T @ result.vectors, np.eye(9), atol=1e-12)
    np.testing.assert_allclose(result.vectors @ result.dipoles, dipole)


def test_locked_projection_recovers_exact_complement_and_spectral_weight() -> None:
    rng = np.random.default_rng(1851)
    fields = rng.normal(size=(21, 6))
    overlap = fields.T @ fields
    u = np.linalg.inv(np.linalg.cholesky(overlap).T)
    energies = np.array([0.1, 0.35, 0.38, 0.39, 0.42, 0.61])
    h = fields @ (u * energies) @ np.linalg.inv(u)
    dipoles = u.T @ overlap[:, :1]
    fixed = Ritz(energies[:1], u[:, :1], dipoles[:1] * 1.05)
    span = rng.normal(size=(6, 6))
    result = locked_projection(fixed, span, overlap, fields.T @ h, h.T @ h)
    np.testing.assert_allclose(result.energy, energies)
    z = np.linspace(0.05, 0.62, 70) + 0.003j
    x = result.vectors @ result.amplitudes(z)[:, :, 0].T
    source = np.eye(6)[:, :1] + 0.05 * u[:, :1] @ dipoles[:1]
    np.testing.assert_allclose(
        h @ x - (fields @ x) * z,
        np.broadcast_to(fields @ source, (21, len(z))),
        atol=1e-10,
    )
    y = (abs(fields @ x) ** 2).sum(0)
    np.testing.assert_allclose(y, (source.T @ overlap @ x)[0].imag / z.imag)
    reverse = Ritz(result.energy[::-1], result.vectors[:, ::-1], result.dipoles[::-1])
    all_fixed = locked_projection(reverse, span, overlap, fields.T @ h, h.T @ h)
    np.testing.assert_allclose(all_fixed.energy, energies)
    np.testing.assert_allclose(all_fixed.vectors, result.vectors)
    with pytest.raises(ValueError, match="trial span"):
        locked_projection(fixed, u[:, 1:], overlap, fields.T @ h, h.T @ h)
