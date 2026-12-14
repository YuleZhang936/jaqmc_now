# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Enrich a shared response by the reducible part of its physical defect."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy import linalg


@dataclass
class DefectStep:
    """Cumulative raw directions and amplitudes with this round's pivot grid."""

    directions: np.ndarray
    amplitudes: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    gain_bound: np.ndarray


def refine_defect(
    initial: np.ndarray,
    trial: np.ndarray,
    overlap: np.ndarray,
    action: np.ndarray,
    squared: np.ndarray,
    z: np.ndarray,
    selection: np.ndarray,
    *,
    penalty: float,
    rounds: int,
    width: int,
    drive: np.ndarray | None = None,
) -> Iterator[DefectStep]:
    r"""Reduce the regularized full equation residual in nested real spaces.

    The first raw column is the original source. Corrections preserve its fitted
    overlap with the initial response. The independent trial columns may
    include existing high-energy directions. They are whitened with the
    regularized squared action at the middle of the selection interval.
    Each round pivots the real and imaginary negative gradients, divided
    by the initial response norm at the corresponding shift.

    Args:
        initial: Raw response coefficients with one column per shift.
        trial: Independent raw columns eligible for correction.
        overlap: Sampled overlap matrix.
        action: One-sided matrix of overlaps with the shifted Hamiltonian.
        squared: Gram matrix of Hamiltonian images.
        z: Complex shifts with positive imaginary parts.
        selection: Grid indices allowed to contribute new directions.
        penalty: Positive energy scale multiplying the correction norm.
        rounds: Maximum number of enrichments.
        width: Maximum number of new real directions per enrichment.
        drive: Optional raw coefficients of an effective source after
            separating explicit poles. Defaults to the first column.
            The overlap constraint always uses the original source.

    Yields:
        A cumulative correction minimizing the squared residual plus
        :math:`\lambda^2\|\delta X\|^2` for every shift. The raw solution
        is ``initial + directions @ amplitudes``. The gain bound limits the
        remaining decrease of this sampled objective in the full trial
        space with the same source constraint and penalty.

    Raises:
        ValueError: Invalid shapes, shifts, selection or iteration controls.
    """
    s, t, k = overlap, action, squared
    n = len(s)
    if (
        z.ndim != 1
        or not np.isfinite(z).all()
        or np.any(z.imag <= 0)
        or initial.shape != (n, len(z))
        or trial.ndim != 2
        or len(trial) != n
        or selection.ndim != 1
        or not selection.size
        or not np.issubdtype(selection.dtype, np.integer)
        or np.any((selection < 0) | (selection >= len(z)))
        or not np.isfinite(penalty)
        or penalty <= 0
        or min(rounds, width) < 1
    ):
        raise ValueError(
            "Expected valid shifts, trial, selection and positive controls"
        )
    if drive is not None and (drive.shape != (n,) or not np.isfinite(drive).all()):
        raise ValueError("Expected one finite drive coefficient per field")
    if not trial.shape[1]:
        return

    # A single real constraint preserves both source quadratures.
    projection = s[0] @ trial
    if np.any(projection):
        trial = trial @ linalg.null_space(projection[None])
    if not trial.shape[1]:
        return
    center = (z[selection].real.min() + z[selection].real.max()) / 2
    gram = k - center * (t + t.T) + (center**2 + penalty**2) * s
    metric = trial.T @ gram @ trial
    chol = linalg.cholesky((metric + metric.T) / 2, lower=True)
    d = linalg.solve_triangular(chol, trial.T, lower=True).T

    # For A_z = W - z B, rhs = -(A_z d)* (A_z initial - Phi).
    v = s @ initial
    norm = np.sqrt(np.maximum((initial.conj() * v).sum(0).real, 0))
    forcing = t[0] if drive is None else t.T @ drive
    source = s[0] if drive is None else s @ drive
    rhs = d.T @ (
        forcing[:, None]
        - z.conj() * source[:, None]
        - k @ initial
        + z * (t.T @ initial)
        + z.conj() * (t @ initial)
        - abs(z) ** 2 * v
    )
    gradient = rhs
    q = np.empty((d.shape[1], 0))
    scale = np.where(norm[selection] > 0, norm[selection], 1)
    floor = 1e-12 * max(1.0, float(np.max(abs(rhs[:, selection]) / scale)))
    for _ in range(rounds):
        g = gradient[:, selection] / scale
        scores = linalg.norm(g, axis=0)
        # Reorthogonalize before pivoting so earlier directions cannot
        # consume new slots when the normal residual is near roundoff.
        parts = np.column_stack((g.real, g.imag))
        parts -= q @ (q.T @ parts)
        pivots = []
        for _ in range(min(width, len(d.T) - q.shape[1])):
            lengths = linalg.norm(parts, axis=0)
            pivot = int(np.argmax(lengths))
            if lengths[pivot] <= floor:
                break
            column = parts[:, pivot].copy()
            column -= q @ (q.T @ column)
            column /= linalg.norm(column)
            q = np.column_stack((q, column))
            pivots.append(selection[pivot % len(selection)])
            parts -= np.outer(column, column @ parts)
        if not pivots:
            break

        directions = d @ q
        # The midpoint metric is the identity in whitened coordinates.
        h = t @ directions
        left = d.T @ h
        right = d.T @ (t.T @ directions)
        mass = d.T @ (s @ directions)
        linear = z - center
        quadratic = abs(z) ** 2 - center**2
        a = q.T @ left
        b = q.T @ mass
        normal = (
            np.eye(q.shape[1])
            - linear[:, None, None] * a.T
            - linear.conj()[:, None, None] * a
            + quadratic[:, None, None] * b
        )
        normal = (normal + normal.conj().swapaxes(1, 2)) / 2
        coeff = np.linalg.solve(normal, (q.T @ rhs).T[..., None])[:, :, 0].T
        gradient = (
            rhs
            - q @ coeff
            + linear * (right @ coeff)
            + linear.conj() * (left @ coeff)
            - quadratic * (mass @ coeff)
        )
        # Changing the shift shears the augmented residual [A_z d, penalty*d].
        # The norm of the inverse shear bounds the inverse normal metric.
        ratio = abs(linear) / penalty
        inverse = (np.hypot(2, ratio) + ratio) / 2
        gain_bound = (inverse * linalg.norm(gradient, axis=0)) ** 2
        yield DefectStep(directions, coeff, np.asarray(pivots), scores, gain_bound)


def stable_subspace(
    trial: np.ndarray, overlaps: np.ndarray, tolerance: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    r"""Limit fluctuations of the fit metric on all retained combinations.

    For the group Gram matrices in pooled orthonormal coordinates,
    diagonalize the mean square of their deviations from identity.
    Keeping eigenvalues up to :math:`\tau^2/(m-1)` bounds each of the
    :math:`m` group deviations in the resulting span by :math:`\tau`.
    The bound follows from their zero sum and Cauchy-Schwarz.

    Returns:
        Retained orthonormal columns and all root mean square deviations
        in ascending order.

    Raises:
        ValueError: Fewer than two groups or invalid relative tolerance.
    """
    if len(overlaps) < 2 or not 0 < tolerance < 1:
        raise ValueError("Expected multiple groups and tolerance between zero and one")
    if not trial.shape[1]:
        return trial, np.empty(0)
    grams = np.stack([trial.T @ s @ trial for s in overlaps])
    pooled = grams.mean(0)
    chol = linalg.cholesky((pooled + pooled.T) / 2, lower=True)
    transform = linalg.solve_triangular(chol.T, np.eye(len(pooled)), lower=False)
    deviation = transform.T @ (grams - pooled) @ transform
    variance = (deviation.swapaxes(1, 2) @ deviation).mean(0)
    eigenvalues, q = linalg.eigh(variance)
    keep = eigenvalues <= tolerance**2 / (len(grams) - 1)
    return trial @ (transform @ q[:, keep]), np.sqrt(np.maximum(eigenvalues, 0))


def corrected_moments(
    initial: np.ndarray,
    moments: np.ndarray,
    directions: np.ndarray,
    amplitudes: np.ndarray,
    grams: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Update response and defect norms for a low-rank change in coefficients.

    Args:
        initial: Initial raw coefficients on the grid.
        moments: Two rows of squared response and defect norms for the
            initial coefficients on this same sample.
        directions: Real correction columns in raw coordinates.
        amplitudes: Complex correction coefficients on the grid.
        grams: Overlap, one-sided action and squared-action matrices.
        z: Complex frequency grid.

    Returns:
        Updated squared response and defect norms for a single source
        in the first raw column.
    """
    # Polarization gives the exact change as twice the real inner product
    # of the increment with the midpoint. Apply each large Gram matrix
    # only to the short block of directions.
    midpoint = initial + (directions @ amplitudes) / 2
    s, t, k = grams
    ds = directions.T @ s
    dt = directions.T @ t
    dw = (t @ directions).T
    dx = ds @ midpoint
    dr = (
        (directions.T @ k) @ midpoint
        - z * (dw @ midpoint)
        - z.conj() * (dt @ midpoint)
        + abs(z) ** 2 * dx
        - dw[:, :1]
        + z.conj() * ds[:, :1]
    )
    increments = np.stack((dx, dr))
    return moments + 2 * (amplitudes.conj() * increments).sum(1).real
