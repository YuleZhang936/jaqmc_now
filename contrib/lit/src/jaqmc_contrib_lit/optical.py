# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Constrained corrections to driven wavefunctions in the physical norm."""

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.adaptive_defect import ReducedDefect


def optical_correction(
    defect: ReducedDefect,
    z: np.ndarray,
    cross: np.ndarray,
    source: np.ndarray,
    offset: np.ndarray,
    *,
    penalty: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Minimize the complex squared residual on the optical constraint sphere.

    For a parent :math:`X` and real columns :math:`B`, the correction
    :math:`B a` must satisfy
    :math:`a^\dagger S a + 2\Re(a^\dagger d) + g = 0` with
    :math:`S=B^T B` and :math:`d=B^T X-i B^T\Phi/(2\eta)`.
    Translation in orthonormal coordinates gives a sphere. The global
    minimizer has a positive semidefinite shifted Hessian. If the linear
    term vanishes in the lowest eigenspace, the missing radius can lie
    entirely in this eigenspace.

    Args:
        defect: Sampled quadratic for the candidate columns.
        z: Frequencies with positive half-widths.
        cross: Column overlaps with the parent at each frequency.
        source: Real overlaps of each column with the dipole source.
        offset: Parent norm squared minus optical intensity at each shift.
            Zero enforces equality of the changes in the two intensities.
        penalty: Energy scale multiplying the correction norm.

    Returns:
        Complex coefficients and real Lagrange multipliers. A singleton
        sphere returns positive infinity for the multiplier.

    Raises:
        ValueError: Invalid inputs, dependent columns or infeasible constraint.
    """
    n = len(source)
    if (
        not n
        or source.shape != (n,)
        or not np.isrealobj(source)
        or z.ndim != 1
        or not len(z)
        or not (z.imag > 0).all()
        or defect.grams.shape != (3, n, n)
        or cross.shape != (n, len(z))
        or defect.rhs.shape != cross.shape
        or offset.shape != z.shape
        or not np.isrealobj(offset)
        or penalty < 0
        or not all(np.isfinite(t).all() for t in (cross, source, offset, z, penalty))
    ):
        raise ValueError(
            "Expected finite, aligned optical data and nonnegative penalty"
        )
    s = defect.grams[0]
    try:
        chol = linalg.cholesky((s + s.T) / 2, lower=True)
    except linalg.LinAlgError as error:
        raise ValueError(
            "Expected independent directions in the overlap metric"
        ) from error
    q = linalg.solve_triangular(chol.T, np.eye(n), lower=False)
    center = (q.T @ (cross - 0.5j * source[:, None] / z.imag)).T
    norm = (abs(center) ** 2).sum(1)
    radius_sq = norm - offset
    if (radius_sq < -1e-12 * np.maximum(norm, 1)).any():
        raise ValueError("Optical constraint is infeasible in this space")
    radius_sq = np.maximum(radius_sq, 0)
    rhs = (q.T @ defect.rhs).T
    transformed = ReducedDefect(q.T @ defect.grams @ q, rhs.T, defect.baseline)
    normal = transformed.normal(z, np.arange(n), penalty)
    values, vectors = np.linalg.eigh((normal + normal.conj().swapaxes(1, 2)) / 2)
    adjoint = vectors.conj().swapaxes(1, 2)
    b = (adjoint @ rhs[..., None])[..., 0]
    p = (adjoint @ center[..., None])[..., 0]
    force = b + values * p
    gaps = values - values[:, :1]
    tol = 32 * np.finfo(float).eps
    low = gaps <= tol * np.maximum(1, abs(values[:, :1]))
    negligible = abs(force) <= tol * (abs(b) + abs(values * p) + 1)
    limit = np.divide(force, gaps, out=np.zeros_like(force), where=~low)
    hard = (~(low & ~negligible).any(1)) & ((abs(limit) ** 2).sum(1) <= radius_sq)
    # Solve only on the positive definite branch of the secular equation.
    # Its variable is the distance from the leftmost admissible pole.
    regular = ~hard & (radius_sq > 0)
    step = -p.copy()
    multiplier = np.full(len(z), np.inf)
    if regular.any():
        size = radius_sq[regular]
        power = abs(force[regular]) ** 2
        gap = gaps[regular]
        left = np.zeros(len(size))
        right = np.sqrt(power.sum(1) / size)
        for _ in range(72):
            middle = (left + right) / 2
            outside = (power / (gap + middle[:, None]) ** 2).sum(1) > size
            left = np.where(outside, middle, left)
            right = np.where(outside, right, middle)
        distance = (left + right) / 2
        multiplier[regular] = distance - values[regular, 0]
        step[regular] = (b[regular] - multiplier[regular, None] * p[regular]) / (
            gap + distance[:, None]
        )
    # On the singular boundary add the remaining length in a lowest mode.
    hard &= radius_sq > 0
    if hard.any():
        y = limit[hard]
        y[:, 0] += np.sqrt(np.maximum(radius_sq[hard] - (abs(y) ** 2).sum(1), 0))
        step[hard] = y - p[hard]
        multiplier[hard] = -values[hard, 0]
    return q @ (vectors @ step[..., None])[..., 0].T, multiplier
