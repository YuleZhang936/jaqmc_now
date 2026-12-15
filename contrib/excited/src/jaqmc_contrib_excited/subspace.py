# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ritz analysis and independent measurements of a frozen, real trial space."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve


@dataclass(frozen=True)
class Ritz:
    """Orthonormal Ritz states as columns in the original trial space."""

    energies: np.ndarray
    vectors: np.ndarray


def _orthogonalize(
    overlap: np.ndarray, hamiltonian: np.ndarray, cutoff: float
) -> tuple[np.ndarray, np.ndarray]:
    """Whiten a nonorthogonal space and remove numerically redundant directions.

    Returns:
        Whitening matrix and symmetrized Hamiltonian in whitened coordinates.

    Raises:
        ValueError: Invalid cutoff or trial function norm.
    """
    if not 0 < cutoff < 1:
        raise ValueError("Expected a relative cutoff in (0, 1)")
    scale = np.sqrt(np.diag(overlap))
    if not np.all(scale > 0):
        raise ValueError("Each trial function must have positive norm")
    metric = overlap / scale[:, None] / scale
    values, vectors = eigh((metric + metric.T) * 0.5)
    keep = values > cutoff * values[-1]
    basis = vectors[:, keep] / scale[:, None] / np.sqrt(values[keep])
    projected = basis.T @ hamiltonian @ basis
    return basis, (projected + projected.T) * 0.5


def diagonalize(
    overlap: np.ndarray,
    hamiltonian: np.ndarray,
    cutoff: float = 1e-11,
    *,
    lowest: int | None = None,
) -> Ritz:
    """Solve for low roots or the complete Ritz spectrum.

    Returns:
        Energies and orthonormal columns in the original representation.
    """
    basis, projected = _orthogonalize(overlap, hamiltonian, cutoff)
    subset = None if lowest is None else (0, lowest - 1)
    energies, rotation = eigh(projected, subset_by_index=subset)
    return Ritz(energies, basis @ rotation)


def interior(
    overlap: np.ndarray,
    hamiltonian: np.ndarray,
    shift: float,
    count: int,
    *,
    seed: int,
    cutoff: float = 1e-11,
    tolerance: float = 1e-10,
    max_steps: int = 150,
) -> Ritz:
    """Iterate a block of columns nearest to a total energy in the trial space.

    Factor the whitened shifted matrix once. Only the small block is
    diagonalized. The stopping criterion is a projected residual in Ha.

    Returns:
        The converged Ritz states in increasing energy order.

    Raises:
        ValueError: The block size exceeds the retained rank or is nonpositive.
        RuntimeError: Iteration failed to reach the requested tolerance.
    """
    basis, h = _orthogonalize(overlap, hamiltonian, cutoff)
    if not 1 <= count <= len(h):
        raise ValueError("Block size must fit the retained metric rank")
    factors = lu_factor(h - shift * np.eye(len(h)))
    block = np.random.default_rng(seed).normal(size=(len(h), count))
    for _ in range(max_steps):
        block, _ = np.linalg.qr(lu_solve(factors, block))
        energies, rotate = eigh(block.T @ h @ block)
        states = block @ rotate
        residual = h @ states - energies * states
        if np.max(np.linalg.norm(residual, axis=0)) < tolerance:
            return Ritz(energies, basis @ states)
    raise RuntimeError("Interior iteration failed to reach the projected tolerance")


@dataclass(frozen=True)
class Observations:
    """Ground and excited energies, residuals and oscillator strengths."""

    energies: np.ndarray
    residuals: np.ndarray
    length: np.ndarray
    velocity: np.ndarray
    orthogonality_error: float


def measure(
    vectors: np.ndarray,
    overlap: np.ndarray,
    hamiltonian: np.ndarray,
    action_norm: np.ndarray,
    dipole: np.ndarray,
    gradient: np.ndarray,
) -> Observations:
    """Evaluate fixed ground-first Ritz columns with fresh integrals in atomic units.

    Returns:
        Energies, residual norms, both gauges and the overlap defect.

    Raises:
        ValueError: Invalid validation norms, gaps or action integrals.
    """
    norm = np.diag(vectors.T @ overlap @ vectors)
    if np.any(norm <= 0):
        raise ValueError("Nonpositive validation norm")
    states = vectors / np.sqrt(norm)
    metric = states.T @ overlap @ states
    energies = np.diag(states.T @ hamiltonian @ states)
    gaps = energies[1:] - energies[0]
    if np.any(gaps <= 0):
        raise ValueError("Validation lost the ground state")
    variance = np.diag(states.T @ action_norm @ states) - energies**2
    if np.min(variance) < -1e-9:
        raise ValueError("Inconsistent action and energy integrals")
    # Subtract the ground state expectation to remove spurious origin dependence
    # from finite-sample nonorthogonality on a fresh integration grid.
    transitions = states[:, 1:] - np.outer(states[:, 0], metric[0, 1:])
    moments = states[:, 0] @ dipole @ transitions
    momenta = states[:, 0] @ gradient @ transitions
    return Observations(
        energies,
        np.sqrt(np.maximum(0, variance)),
        2 / 3 * gaps * np.sum(moments**2, axis=0),
        2 / 3 / gaps * np.sum(momenta**2, axis=0),
        float(np.max(np.abs(metric - np.eye(len(energies))))),
    )
