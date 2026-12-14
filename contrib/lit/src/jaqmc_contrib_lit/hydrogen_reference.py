# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exact dipole benchmark shared by independent spectral calculations."""

import numpy as np
from scipy.integrate import quad_vec


def hydrogen(omega: np.ndarray, eta: float) -> np.ndarray:
    """Return the H 1s transform from bound and continuum oscillator strengths."""
    n = np.arange(2.0, 20001.0)
    energy = (1.0 - 1 / n**2) / 2
    strengths = (
        (256.0 / 3)
        * n**-3
        * np.exp((2 * n - 4) * np.log1p(-1 / n) - (2 * n + 4) * np.log1p(1 / n))
    )
    weights = strengths / (2 * energy)
    lines = np.zeros(len(omega))
    for b in range(0, len(n), 512):
        sl = slice(b, b + 512)
        lines += 1 / ((omega[:, None] - energy[sl]) ** 2 + eta**2) @ weights[sl]

    def continuum(k: float) -> np.ndarray:
        e = 0.5 * (1 + k * k)
        density = (
            256
            / 3
            * np.exp(-4 * np.arctan(k) / k)
            / ((1 + k * k) ** 4 * (-np.expm1(-2 * np.pi / k)))
        )
        # dE = k dk. Include two independent normalization integrals.
        return np.r_[
            k * density,
            k * density / (2 * e),
            k * density / (2 * e) / ((omega - e) ** 2 + eta**2),
        ]

    integral, _ = quad_vec(continuum, 0, np.inf, epsrel=1e-10)
    np.testing.assert_allclose(
        integral[:2] + np.asarray([strengths.sum(), weights.sum()]), 1.0, rtol=1e-8
    )
    return integral[2:] + lines
