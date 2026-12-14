# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Couple a sampled many-electron response to a separated ionic channel."""

import numpy as np
from scipy import linalg, special


def axial_potential(
    radius: np.ndarray, sites: np.ndarray, weights: np.ndarray, maximum: int
) -> np.ndarray:
    """Return axial Legendre coefficients of the Coulomb potential at each radius.

    A site may be a nucleus or one sample of an ionic electron. Sites inside
    and outside each evaluation sphere contribute different radial powers.
    The origin and axes must be the same as in the outgoing channel.

    Raises:
        ValueError: Invalid radial grid, charge data or expansion order.
    """
    if (
        radius.ndim != 1
        or not np.all(radius > 0)
        or sites.shape != (len(weights), 3)
        or weights.ndim != 1
        or maximum < 0
    ):
        raise ValueError("Expected positive radii and weighted three-dimensional sites")
    d = linalg.norm(sites, axis=1)
    order = d.argsort()
    d = d[order]
    j = np.searchsorted(d, radius)
    cosine = np.divide(sites[order, 2], d, out=np.zeros_like(d), where=d > 0)
    coefficients = []
    for degree in range(maximum + 1):
        charge = weights[order] * special.eval_legendre(degree, cosine)
        inside = np.r_[0, np.cumsum(charge * d**degree)][j]
        inverse = np.divide(
            charge, d ** (degree + 1), where=d > 0, out=np.zeros_like(charge)
        )
        outside = np.r_[np.cumsum(inverse[::-1])[::-1], 0][j]
        coefficients.append(inside / radius ** (degree + 1) + outside * radius**degree)
    return np.stack(coefficients)


def separated_channel(
    sites: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    *,
    maximum: int,
    count: int,
    cutoff: float,
    gate: float,
    exterior: float,
) -> np.ndarray:
    r"""Return overlap, Hamiltonian and exterior mass for one normalized ion.

    The direct product omits exchange of the distant electron with the ion.
    The radial factors and axial normalization follow :func:`channel_waves`.
    Integration by parts gives kinetic energy from first derivatives.
    Angular integration includes all multipoles up to twice the maximum
    orbital degree. Higher terms vanish in this finite angular projection.

    Args:
        sites: Nuclear and sampled electronic positions relative to the center.
        weights: Signed potential coefficients, negative for nuclei.
        threshold: Ion energy relative to the neutral ground state.
        maximum: One for p waves only, otherwise include zero through maximum.
        count: Radial sine count per degree.
        cutoff: Outer cutoff in the softened coordinate.
        gate: Inner damping length.
        exterior: Length in the smooth exterior weight :math:`1-e^{-(r/R)^8}`.

    Raises:
        ValueError: Nonpositive sizes or invalid radial cutoffs.
    """
    if maximum < 1 or count < 1 or not (0 < gate < exterior < cutoff) or cutoff <= 1:
        raise ValueError("Expected positive sizes and ordered radial scales")
    nodes, quadrature = special.roots_legendre(12)
    blocks = max(2 * count, int(np.ceil(cutoff / 3)))
    step = np.sqrt(cutoff**2 - 1) / blocks
    r = step * (np.arange(blocks)[:, None] + (1 + nodes) / 2).ravel()
    wr = np.tile(quadrature, blocks) * step / 2
    potential = axial_potential(r, sites, weights, 2 * maximum)
    cosine, wa = special.roots_legendre(2 * maximum + 1)
    poly = np.stack(
        [special.eval_legendre(degree, cosine) for degree in range(2 * maximum + 1)]
    )
    d = np.hypot(1, r)
    k = np.pi / cutoff * np.arange(1, count + 1)
    window = 1 - (d / cutoff) ** 8
    inner = np.exp(-((d / gate) ** 4))
    f = (1 - inner) * window**3 / d
    df = (
        4 * (d / gate) ** 3 * inner * window**3 / gate
        - 24 * (1 - inner) * window**2 * (d / cutoff) ** 7 / cutoff
        - f
    ) / d
    phase = d[:, None] * k
    u = np.sin(phase) * f[:, None]
    du = (np.cos(phase) * k * f[:, None] + np.sin(phase) * df[:, None]) * (r / d)[
        :, None
    ]
    levels = [1] if maximum == 1 else list(range(maximum + 1))
    mass = []
    action = []
    outer = []
    values = []
    for degree in levels:
        y = (2 if degree > 1 else 1) * (r / d) ** degree
        col = (r * np.sqrt(wr * 4 * np.pi / (2 * degree + 1)) * y)[:, None]
        g = col * (du + (degree / r / d**2)[:, None] * u)
        a = col * u
        values.append(a)
        mass.append(a.T @ a)
        outer.append(a.T @ (-np.expm1(-((r[:, None] / exterior) ** 8)) * a))
        action.append(
            0.5 * g.T @ g
            + a.T @ ((threshold + 0.5 * degree * (degree + 1) / r[:, None] ** 2) * a)
        )
    h = linalg.block_diag(*action)
    for i, degree in enumerate(levels):
        for j, m in enumerate(levels):
            p = (
                (wa * poly[degree] * poly[m])
                @ poly.T
                * 0.5
                * np.sqrt((2 * degree + 1) * (2 * m + 1))
            )
            block = values[i].T @ ((p @ potential)[:, None] * values[j])
            h[i * count : (i + 1) * count, j * count : (j + 1) * count] += block
    return np.stack(
        (linalg.block_diag(*mass), (h + h.T) / 2, linalg.block_diag(*outer))
    )


def match_exterior(
    grams: np.ndarray, q: np.ndarray, channel: np.ndarray, fraction: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return weak moments with a separated direct term in the outer channel.

    The last columns of the sampled basis are the open ionic waves in
    the order of the supplied direct product. Project every trial onto
    the exterior modes in the sampled metric. Replace only the term with
    two projected factors. Keep both cross terms and all short-range terms.
    The original physical Grams remain unchanged for residual estimation.

    Raises:
        ValueError: Invalid exterior fraction or incompatible moments.
    """
    if (
        not 0 <= fraction <= 1
        or channel.ndim != 3
        or channel.shape[0] != 3
        or channel.shape[1] != channel.shape[2]
        or channel.shape[1] > len(q)
    ):
        raise ValueError(
            "Expected three aligned channel matrices and a fraction in [0,1]"
        )
    s, t, _ = grams
    direct, h, outer = channel
    n = len(direct)
    vals, b = linalg.eigh(direct)
    keep = vals > 1e-5 * vals[-1]
    stable = b[:, keep] / np.sqrt(vals[keep])
    ratios, rotation = linalg.eigh(stable.T @ outer @ stable)
    p = stable @ rotation[:, ratios > fraction]
    mass = q.T @ s @ q
    action = q.T @ t @ q
    if p.shape[1]:
        block = s[-n:, -n:]
        projection = p @ linalg.solve(p.T @ block @ p, p.T @ s[-n:] @ q, assume_a="pos")
        mass += projection.T @ (direct - block) @ projection
        action += projection.T @ (h - t[-n:, -n:]) @ projection
    return (mass + mass.T) / 2, action, p.shape[1]


def weighted_projection(action: np.ndarray, leakage: np.ndarray) -> np.ndarray:
    r"""Return a symmetric projection weighted by squared action leakage.

    In eigenvectors of the leakage Gram, estimates of entry :math:`ij`
    from column :math:`j` have weight inverse to its leakage eigenvalue.
    This minimizes a column-weighted Frobenius distance to the measured
    action. The eigenvalues are a noise proxy. No independence of sampled
    errors is required for the matrix minimization.

    Raises:
        ValueError: Incompatible matrices or indefinite leakage Gram.
    """
    if (
        action.ndim != 2
        or action.shape[0] != action.shape[1]
        or leakage.shape != action.shape
        or not len(action)
    ):
        raise ValueError("Expected aligned square weak action and leakage")
    values, v = linalg.eigh((leakage + leakage.T) / 2)
    scale = max(1.0, float(values[-1]))
    if values[0] < -1e-8 * scale:
        raise ValueError("Expected positive semidefinite leakage")
    w = np.maximum(values, 1e-12 * scale)
    a = v.T @ action @ v
    sym = (w[:, None] * a + w * a.T) / (w[:, None] + w)
    result = v @ sym @ v.T
    return (result + result.T) / 2
