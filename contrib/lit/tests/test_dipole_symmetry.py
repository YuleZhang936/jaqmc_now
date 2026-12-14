# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check angular selection rules on polynomial probes."""

import numpy as np
import pytest
from jaqmc_contrib_lit.dipole_symmetry import angular_moments, dipole_image


def test_polar_vector_projection_and_spin_reversal() -> None:
    rng = np.random.default_rng(98)
    origin = np.array([[0.5, 0.3, -0.1]])
    # A fixed spin pair on a translated axis tests the z component
    # against a constant, quadrupole, octupole and spin-odd functions.
    x = origin + np.broadcast_to([[0, 0, 1.0], [0, 0, 0]], (131072, 2, 3))
    y, weight = dipole_image(x, origin, (1, 1), rng)
    y -= origin
    z = y[:, :, 2].sum(1)
    a, b = y.sum(1)[:, :2].T
    np.testing.assert_allclose(np.linalg.norm(y, axis=(1, 2)), 1, atol=1e-13)
    polynomials = np.column_stack(
        (
            np.ones_like(z),
            a,
            b,
            z,
            3 * z * z - 1,
            (5 * z**3 - 3 * z) / 2,
            y[:, 0, 2] - y[:, 1, 2],
        )
    )
    np.testing.assert_allclose(
        weight @ polynomials / len(x), [0, 0, 0, 1, 0, 0, 0], atol=0.015
    )
    axial = np.vstack((origin, origin + np.array([0, 0, 2])))
    y, weight = dipole_image(x, axial, (1, 1), rng)
    np.testing.assert_equal(weight, 1.0)
    np.testing.assert_allclose((y - origin)[:, :, 2].sum(1), 1)
    with pytest.raises(ValueError, match="axis"):
        dipole_image(x, np.eye(3), (1, 1), rng)


def test_projected_regional_grams_match_signed_complex_residuals() -> None:
    rng = np.random.default_rng(7)
    values, actions = rng.normal(size=(2, 24, 4))
    weights = rng.choice([-1.5, 1.5], size=12)
    radius = np.arange(12)
    ordinary, projected = angular_moments(
        np.column_stack((values, actions)), radius, weights, np.array([3.0, 9.0])
    )
    c = rng.normal(size=4) + 1j * rng.normal(size=4)
    b = (0.4 + 0.003j) * c
    b[0] += 1
    residual = actions @ c - values @ b
    left, right = np.split(residual, 2)
    for region, ix in enumerate((slice(0, 4), slice(4, 10), slice(10, None))):
        direct = (abs(left[ix]) ** 2 + abs(right[ix]) ** 2).sum() / 2
        cross = np.vdot(left[ix], weights[ix] * right[ix]).real
        for (s, t, k), expected in (
            (ordinary[region], direct),
            (projected[region], cross),
        ):
            norm = np.vdot(c, k @ c).real + np.vdot(b, s @ b - 2 * t @ c).real
            np.testing.assert_allclose(norm, expected, atol=1e-12)
