# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent fixed-nuclei H2+ benchmark with a complex radial contour."""

import numpy as np
from scipy import linalg


def parallel_response(
    omega: np.ndarray,
    eta: float,
    separation: float,
    radial: int,
    angular: int,
    angle: float,
    rate: float,
) -> np.ndarray:
    """Return the axial LIT from Laguerre and Legendre expansions at fixed R."""
    # xi = 1 + c*t, nu = cos(theta) in prolate coordinates. Multiplication
    # by t and nu is tridiagonal in orthonormal Laguerre and Legendre bases.
    # Padding by three retains all intermediate degrees in the dipole matrix.
    half = separation / 2
    c = np.exp(1j * angle) / rate
    k = np.arange(1, radial + 3)
    t = np.diag(2 * np.arange(radial + 3) + 1) - np.diag(k, 1) - np.diag(k, -1)
    xi = np.eye(radial + 3) + c * t
    degrees = np.arange(1, angular + 3)
    offdiag = degrees / np.sqrt(4 * degrees**2 - 1)
    nu = np.diag(offdiag, 1) + np.diag(offdiag, -1)
    xi2, nu2 = xi @ xi, nu @ nu
    # d/dxi of exp(-t/2) L_n(t). Common constant factors in the volume
    # element cancel. After contour rotation the bilinear form uses transpose.
    eye = np.eye(radial)
    derivative = -(np.triu(np.ones_like(eye), 1) + 0.5 * eye) / c
    kinetic = derivative.T @ (xi2[:radial, :radial] - eye) @ derivative
    radial_h = kinetic / (2 * half**2) - 2 * xi[:radial, :radial] / half

    def matrices(parity: int) -> tuple[np.ndarray, np.ndarray]:
        orders = np.arange(parity, angular, 2)
        identity = np.eye(len(orders))
        rotation = np.diag(orders * (orders + 1) / (2 * half**2))
        h = np.kron(identity, radial_h) + np.kron(rotation, eye)
        s = np.kron(identity, xi2[:radial, :radial]) - np.kron(
            nu2[np.ix_(orders, orders)], eye
        )
        return h, s

    even, metric = matrices(0)
    e, u = linalg.eig(linalg.solve(metric, even))
    index = np.argmin(e.real)
    ground = u[:, index]
    ground /= np.sqrt(ground @ metric @ ground)
    # The source is z times the ground in the volume element xi^2 - nu^2.
    cross = np.ix_(np.arange(1, angular, 2), np.arange(0, angular, 2))
    dipole = np.kron(nu[cross], (xi @ xi2)[:radial, :radial]) - np.kron(
        (nu @ nu2)[cross], xi[:radial, :radial]
    )
    source = half * dipole @ ground
    odd, overlap = matrices(1)
    poles, vectors = linalg.eig(linalg.solve(overlap, odd))
    amplitude = linalg.solve(vectors, linalg.solve(overlap, source))
    strength = (source @ vectors) * amplitude
    gap = poles - e[index]
    np.testing.assert_allclose(2 * gap @ strength, 1.0, atol=1e-8, rtol=0)
    return (strength @ (1 / (gap[:, None] - omega - 1j * eta))).imag / eta
