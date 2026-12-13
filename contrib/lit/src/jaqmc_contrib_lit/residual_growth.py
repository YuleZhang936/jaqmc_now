# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared real-space expansion by projected complex residual corrections."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.signal import find_peaks

from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    orthogonal_extension,
)
from jaqmc_contrib_lit.orbital import Ritz


@dataclass
class GrowthStep:
    """Fitted spectrum, unused trial directions and the selected shifts."""

    model: Ritz
    remaining: np.ndarray
    indices: np.ndarray
    scores: np.ndarray
    corrections: np.ndarray


def residual_pivots(
    amplitudes: np.ndarray,
    leakage: np.ndarray,
    z: np.ndarray,
    count: int,
    peaks: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose independent defects per unit broadened response across all shifts.

    For sources in the retained space, only the Hamiltonian contributes to
    the orthogonal defect. Pivoted Cholesky works on its frequency Gram
    matrix without forming a square array of the grid size.

    Returns:
        Indices and initial relative out-of-space errors on the entire grid.
    """
    c = amplitudes
    scale = z.imag * np.linalg.norm(c, axis=0)
    c = np.divide(c, scale, out=np.zeros_like(c), where=scale > 0)
    image = leakage @ c
    diagonal = (c.conj() * image).sum(0).real
    scores = np.sqrt(np.maximum(diagonal, 0))
    cutoff = max(1.0, float(diagonal.max())) * 1e-12
    factors = np.zeros((len(z), count), complex)
    # Reserve distinct low resonances before the unconstrained pivots.
    priority = list(find_peaks(np.linalg.norm(amplitudes, axis=0))[0][:peaks])
    chosen = []
    for j in range(count):
        while priority and diagonal[priority[0]] <= cutoff:
            priority.pop(0)
        i = int(priority.pop(0)) if priority else int(np.argmax(diagonal))
        if diagonal[i] <= cutoff:
            break
        chosen.append(i)
        column = c.conj().T @ image[:, i] - factors[:, :j] @ factors[i, :j].conj()
        factors[:, j] = column / np.sqrt(diagonal[i])
        diagonal = diagonal - abs(factors[:, j]) ** 2
        diagonal[i] = 0
    return np.asarray(chosen, dtype=int), scores


def grow_response(
    model: Ritz,
    trial: np.ndarray,
    overlap: np.ndarray,
    action: np.ndarray,
    squared: np.ndarray,
    z: np.ndarray,
    *,
    count: int = 4,
    peaks: int = 0,
) -> GrowthStep:
    """Fit a shared correction to Q(A-z)Q delta = -Q R at adaptive shifts.

    The input Ritz vectors and trial directions are mutually orthonormal
    in the fit overlap. The first raw column is the source and belongs to
    the retained space. The output retains all existing directions and
    adds independent real and imaginary parts of the corrections.

    Returns:
        A new Ritz system, the orthogonal trial remainder, and fit diagnostics.

    Raises:
        ValueError: The model has multiple sources or incompatible fields.
    """
    u = model.vectors
    if (
        model.dipoles.shape[1] != 1
        or len(u) != len(trial)
        or not 0 <= peaks <= count
        or count < 1
        or not len(z)
        or np.any(z.imag <= 0)
    ):
        raise ValueError(
            "Expected one source, compatible columns and positive broadening"
        )
    amplitudes = model.amplitudes(z)[:, :, 0].T
    hu = action @ u
    h = u.T @ hu
    ku = squared @ u
    leakage = u.T @ ku - h.T @ h
    indices, scores = residual_pivots(
        amplitudes, (leakage + leakage.T) / 2, z, count, peaks
    )
    if not len(indices) or not trial.shape[1]:
        return GrowthStep(
            model, trial, indices[:0], scores, np.empty((len(u), 0), complex)
        )
    # Reproject after rank selection. Near-dependent orbital tangents
    # amplify roundoff in the first projection onto the parent.
    trial = trial - u @ (u.T @ overlap @ trial)
    metric = trial.T @ overlap @ trial
    chol = linalg.cholesky((metric + metric.T) / 2, lower=True)
    trial = linalg.solve_triangular(chol, trial.T, lower=True).T
    hd = action @ trial
    p = u.T @ hd
    g = trial.T @ (squared @ trial) - p.T @ p
    t = trial.T @ hd
    cross = trial.T @ ku - p.T @ h
    b = trial.T @ hu
    metric = trial.T @ overlap @ trial
    coeff = []
    for i in indices:
        shift = z[i]
        gram = g - shift * t.T - shift.conjugate() * t + abs(shift) ** 2 * metric
        rhs = (shift.conjugate() * b - cross) @ amplitudes[:, i]
        coeff.append(linalg.solve((gram + gram.conj().T) / 2, rhs, assume_a="pos"))
    delta = np.column_stack(coeff)
    directions = np.column_stack((delta.real, delta.imag))
    norms = linalg.norm(directions, axis=0)
    directions = np.divide(
        directions,
        norms,
        out=np.zeros_like(directions),
        where=norms > 1e-12 * norms.max(),
    )
    q, r, _ = linalg.qr(directions, pivoting=True)
    rank = int((np.abs(np.diag(r)) > 1e-8).sum())
    if not rank:
        return GrowthStep(model, trial, indices, scores, trial @ delta)
    grown = np.column_stack((u, trial @ q[:, :rank]))
    # Recondition accumulated roundoff before diagonalizing the enlarged span.
    s = grown.T @ overlap @ grown
    factor = linalg.cholesky((s + s.T) / 2, lower=True)
    grown = linalg.solve_triangular(factor, grown.T, lower=True).T
    seed = Ritz(np.zeros(grown.shape[1]), grown, grown.T @ overlap[:, :1])
    refined = action_ordered_projection(seed, action, squared)
    return GrowthStep(refined, trial @ q[:, rank:], indices, scores, trial @ delta)


def ground_corrections(
    s: np.ndarray, t: np.ndarray, k: np.ndarray, tolerance: float = 1e-6
) -> tuple[np.ndarray, int]:
    """Solve one projected and one least-squares ground correction.

    The first column is the starting ground state. Each trial correction
    is orthogonal to it on the fit sample. Both solves keep the initial
    Rayleigh energy fixed and normalize the corrected state afterwards.

    Returns:
        Normalized coefficients for the projected and least-squares updates and
        the rank of the retained complement.
    """
    anchor = np.eye(len(s), 1)[:, 0] / np.sqrt(s[0, 0])
    d = orthogonal_extension(s, anchor[:1, None], tolerance)
    d -= np.outer(anchor, anchor @ s @ d)
    metric = d.T @ s @ d
    chol = linalg.cholesky((metric + metric.T) / 2, lower=True)
    d = linalg.solve_triangular(chol, d.T, lower=True).T
    energy = anchor @ t @ anchor
    a = t - energy * s
    squared = k - energy * (t + t.T) + energy**2 * s
    updates = []
    for matrix in (a, squared):
        # Using the unsymmetrized projected equation keeps the sampled
        # right hand side zero for a pointwise exact anchor.
        rhs = d.T @ matrix @ anchor
        delta = linalg.solve(d.T @ matrix @ d, -rhs)
        updates.append(anchor + d @ delta)
    c = np.column_stack(updates)
    c /= np.sqrt(np.diag(c.T @ s @ c))
    return c, d.shape[1]
