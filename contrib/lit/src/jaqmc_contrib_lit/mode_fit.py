# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Improve resonant wavefunctions in a shared space of signed products."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.orbital import Ritz


@dataclass
class ModeUpdate:
    """New poles, their movement and the independent shared search space."""

    model: Ritz
    movement: np.ndarray
    trial: np.ndarray


def relax_modes(
    initial: Ritz,
    candidates: np.ndarray,
    frozen: np.ndarray,
    overlap: np.ndarray,
    action: np.ndarray,
    squared: np.ndarray,
    *,
    penalty: float,
    tolerance: float = 1e-8,
) -> ModeUpdate:
    r"""Minimize the shifted action of each low mode in a common complement.

    The first raw column is the dipole source for a unit-norm ground
    state. Each search direction
    is orthogonal to the input modes and the additional frozen vectors.
    A positive penalty limits the squared change in the physical norm.
    The final triangular transform restores the input overlap matrix.
    Changes of Rayleigh energies and normalized source overlaps use
    paired differences on the same samples.

    Returns:
        Updated modes in input order, squared norm changes and search span.

    Raises:
        ValueError: Invalid penalty or rank tolerance, or multiple sources.
    """
    if (
        not np.isfinite(penalty)
        or penalty <= 0
        or not 0 < tolerance < 1
        or initial.dipoles.shape[1] != 1
    ):
        raise ValueError(
            "Expected a positive penalty, a relative tolerance and one source"
        )
    s, t, k = overlap, action, squared
    u = initial.vectors
    anchors = np.column_stack((u, frozen))
    cross = anchors.T @ s
    projected = candidates - anchors @ linalg.solve(
        cross @ anchors, cross @ candidates, assume_a="pos"
    )
    gram = projected.T @ s @ projected
    diag = gram.diagonal()
    keep = diag > np.finfo(float).eps * len(s) * np.maximum(
        (candidates * (s @ candidates)).sum(0), 0
    )
    if not keep.any():
        return ModeUpdate(initial, np.zeros(u.shape[1]), projected[:, :0])
    normalized = projected[:, keep] / np.sqrt(diag[keep])
    gram = normalized.T @ s @ normalized
    eig, q = linalg.eigh((gram + gram.T) / 2)
    keep = eig > tolerance * eig[-1]
    d = normalized @ (q[:, keep] / np.sqrt(eig[keep]))
    # Form all linear and quadratic terms before looping over target energies.
    basis = np.column_stack((u, d))
    a, b, c = (d.T @ (m @ basis) for m in (k, t + t.T, s))
    n = u.shape[1]
    tentative = u.copy()
    for j, energy in enumerate(initial.energy):
        shifted = a - energy * b + energy**2 * c
        normal = shifted[:, n:] + penalty**2 * c[:, n:]
        coef = linalg.solve((normal + normal.T) / 2, -shifted[:, j], assume_a="pos")
        tentative[:, j] += d @ coef
    return restore_metric(initial, tentative, s, t, d)


def restore_metric(
    initial: Ritz,
    tentative: np.ndarray,
    overlap: np.ndarray,
    action: np.ndarray,
    trial: np.ndarray,
) -> ModeUpdate:
    """Restore the fit overlap and update the two observables by paired differences.

    Args:
        initial: Reference modes with normalized dipole estimates.
        tentative: Unnormalized replacements in the same raw coordinates.
        overlap: Raw overlap with one dipole source at index zero,
            normalized to unit ground-state norm.
        action: One-sided shifted Hamiltonian matrix.
        trial: Search directions to retain for further refinement.

    Returns:
        Metric-matched modes, relative squared movements and search span.
    """
    u = initial.vectors
    s, t = overlap, action
    metric = u.T @ s @ u
    chol = linalg.cholesky(tentative.T @ s @ tentative)
    transform = linalg.solve_triangular(chol, linalg.cholesky(metric))
    v = tentative @ transform
    norm = metric.diagonal()
    delta = v - u
    # Evaluate the difference without subtracting two nearly equal energies.
    de = (delta * (t @ v + t.T @ u)).sum(0) / norm
    dd = delta.T @ s[:, :1] / np.sqrt(norm[:, None])
    return ModeUpdate(
        Ritz(initial.energy + de, v, initial.dipoles + dd),
        (delta * (s @ delta)).sum(0) / norm,
        trial,
    )


def transport_modes(
    initial: Ritz,
    tentative: np.ndarray,
    anchors: np.ndarray,
    overlap: np.ndarray,
) -> Ritz:
    """Move the mode shapes while preserving overlaps with fixed fields.

    The anchor projection of each input mode is kept exactly. An upper
    triangular map restores the input Gram in the orthogonal complement.
    Energies and residues remain the estimates of the input model.

    Args:
        initial: Reference poles and modes.
        tentative: Updated shapes in the same raw coordinates.
        anchors: Fields to preserve, such as the dipole source and ground state.
        overlap: Positive metric on the anchor and residual subspaces.

    Returns:
        Poles with the transported wavefunctions.
    """
    cross = anchors.T @ overlap
    both = np.column_stack((initial.vectors, tentative))
    projected = anchors @ linalg.solve(cross @ anchors, cross @ both, assume_a="pos")
    old, new = np.split(both - projected, 2, axis=1)
    transform = linalg.solve_triangular(
        linalg.cholesky(new.T @ overlap @ new),
        linalg.cholesky(old.T @ overlap @ old),
    )
    return Ritz(
        initial.energy, initial.vectors - old + new @ transform, initial.dipoles
    )


def couple_modes(
    initial: Ritz,
    candidates: np.ndarray,
    frozen: np.ndarray,
    grams: np.ndarray,
    *,
    penalty: float,
) -> Ritz:
    r"""Return a jointly rediagonalized spectrum after relaxing each Ritz field.

    Project the common correction block off the input modes and frozen
    columns in the measured overlap. Each mode minimizes the shifted
    squared action plus a penalty on its displacement. The small Ritz
    problem retains the original orthonormal metric and energies, adding
    only paired changes. Both cross terms use the action on the original
    fields by self-adjointness. Dipole increments use the measured first
    column of the overlap. Inputs and outputs are real.

    Raises:
        ValueError: Invalid penalty, readout dimension or empty correction space.
    """
    if (
        not np.isfinite(penalty)
        or penalty <= 0
        or initial.dipoles.shape[1] != 1
        or not candidates.shape[1]
    ):
        raise ValueError("Expected a positive penalty, one source and candidate fields")
    s, t, k = grams
    u = initial.vectors
    anchors = np.column_stack((frozen, u))
    cross = anchors.T @ s
    d = candidates - anchors @ linalg.solve(
        cross @ anchors, cross @ candidates, assume_a="pos"
    )
    a, b, f = d.T @ grams @ d
    e = initial.energy[:, None, None]
    normal = f - e * (b + b.T) + (e**2 + penalty**2) * a
    normal = (normal + normal.swapaxes(1, 2)) / 2
    h = d.T @ t @ u
    # The cross term involving overlap vanishes by construction.
    rhs = initial.energy * (h + d.T @ t.T @ u) - d.T @ k @ u
    y = np.linalg.solve(normal, rhs.T[..., None])[:, :, 0].T
    mass = np.eye(len(e)) + y.T @ a @ y
    mixed = y.T @ h
    weak = np.diag(initial.energy) + mixed + mixed.T + y.T @ b @ y
    energy, rotation = linalg.eigh((weak + weak.T) / 2, (mass + mass.T) / 2)
    delta = d @ y
    dipole = initial.dipoles + delta.T @ s[:, :1]
    return Ritz(energy, (u + delta) @ rotation, rotation.T @ dipole)
