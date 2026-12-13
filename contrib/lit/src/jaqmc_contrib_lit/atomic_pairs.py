# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Angular integration of exponential pair packets for two-electron atoms."""

import numpy as np
from scipy import linalg
from scipy.special import roots_legendre
from scipy.stats import qmc

from jaqmc_contrib_lit.residual_fit import resolve_fields

type Geometry = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _geometry(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, weight: np.ndarray
) -> Geometry:
    r, s, t = u + w, v + w, u + v
    measure = np.sqrt(16 * np.pi**2 * r * s * t * weight)
    return r[:, None], s[:, None], t[:, None], measure[:, None]


def pair_quadrature(order: int, scale: float = 1.0) -> Geometry:
    """Return a composite Gauss rule over a symmetry-reduced perimetric box."""
    a, b = roots_legendre(order)
    steps = np.array([0.0, 0.25, 1.0, 4.0, 15.0, 60.0, 240.0, 960.0]) * scale

    def grid(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        half = np.diff(edges)[:, None] / 2
        return (edges[:-1, None] + half * (a + 1)).ravel(), (b * half).ravel()

    x, wx = grid(steps)
    y, wy = grid(steps[:5])
    u, v, w = np.meshgrid(x, y, y, indexing="ij")
    weight = wx[:, None, None] * wy[None, :, None] * wy[None, None, :]
    mask = u >= v
    return _geometry(u[mask], v[mask], w[mask], weight[mask] * (1 + (u > v)[mask]))


def pair_scramble(power: int, seed: int, scale: float = 1.0) -> Geometry:
    """Return a full-octant validation rule with no radial cutoff."""
    points = qmc.Sobol(4, scramble=True, seed=seed).random_base2(power)
    rates = np.array([0.08, 0.35, 1.0, 2.0, 4.0, 9.0]) / scale
    branch = (points[:, 0] * 2 * len(rates)).astype(int)
    u, v, w = -np.log1p(-points[:, 1:]).T
    u /= rates[branch // 2]
    v *= scale / 2.5
    w *= scale / 3
    swap = branch % 2 == 1
    u[swap], v[swap] = v[swap], u[swap]

    def density(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        broad = (np.exp(-x[:, None] * rates) * rates).mean(1)
        return broad * (2.5 / scale) * np.exp(-2.5 * y / scale)

    proposal = (
        0.5 * (density(u, v) + density(v, u)) * (3 / scale) * np.exp(-3 * w / scale)
    )
    return _geometry(u, v, w, 1 / (len(u) * proposal))


def pair_fields(
    geometry: Geometry,
    rates: np.ndarray,
    charge: float,
    *,
    scalar: bool,
    inverse_mass: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate symmetrized hidden units and full unshifted Coulomb actions.

    Vector rows are the two nonzero in-plane components divided by the
    square root of three. Their inner product equals the angular average
    of a single laboratory polarization. Scalar rows require no rotation.
    The optional inverse nuclear mass is in electron mass units. It multiplies
    the kinetic energy of the common translation of both electron coordinates.

    Returns:
        Quadrature weighted values and Hamiltonian actions.
    """
    r, s, t, weight = geometry
    u, v, w = rates.T
    a, b, c = (w + u - v) / 2, (w + v - u) / 2, (u + v - w) / 2
    cosine = (r * r + s * s - t * t) / (2 * r * s)

    def one(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = weight * np.exp(-a * x - b * y - c * t)
        h = (
            (a - charge) / x
            + (b - charge) / y
            + (2 * c + 1) / t
            - 0.5 * (a * a + b * b + 2 * c * c)
            - c * (a * (x - y * cosine) + b * (y - x * cosine)) / t
        ) * f
        if inverse_mass:
            # Common translation leaves the interelectronic distance fixed.
            h += (
                inverse_mass
                * f
                * (a / x + b / y - 0.5 * (a * a + b * b + 2 * a * b * cosine))
            )
        if not scalar:
            h += f * ((1 + inverse_mass) * a / x + c / t)
        return f, h

    f, h = one(r, s)
    g, k = one(s, r)
    if scalar:
        return f + g, h + k
    if inverse_mass:
        h += inverse_mass * b * g / r
        k += inverse_mass * b * f / s
    # Differentiating the Cartesian prefactor of the exchanged term
    # also contributes to the coefficient of the first electron.
    return angular_components(geometry, f, g), angular_components(
        geometry, h - g * c / t, k - f * c / t
    )


def angular_components(geometry: Geometry, f: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Return the angular factors of an in-plane vector with radial weights."""
    r, s, t, _ = geometry
    cosine = (r * r + s * s - t * t) / (2 * r * s)
    sine = np.sqrt(np.maximum(0.0, 1 - cosine**2))
    return np.vstack((r * f + s * cosine * g, s * sine * g)) / np.sqrt(3.0)


def scalar_readout(
    v: np.ndarray, w: np.ndarray, tolerance: float
) -> tuple[float, np.ndarray]:
    """Return a ground estimate refined by minimizing the shifted action.

    The initial energy is the lowest Rayleigh quotient. Each update minimizes
    the shifted norm at fixed joint field norm, then normalizes the resulting
    wavefunction and remeasures its energy.
    """
    u = resolve_fields(v, w, tolerance)
    values, actions = v @ u, w @ u
    h = values.T @ actions
    energy = float(
        linalg.eigvalsh(0.5 * (h + h.T), values.T @ values, subset_by_index=[0, 0])[0]
    )
    for _ in range(3):
        delta = actions - energy * values
        _, modes = linalg.eigh(delta.T @ delta, subset_by_index=[0, 0])
        coeff = u @ modes[:, 0]
        coeff /= np.linalg.norm(v @ coeff)
        energy = float((v @ coeff) @ (w @ coeff))
    return energy, coeff
