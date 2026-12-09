# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Variational one-electron orbitals with multicenter Coulomb cusps."""

import numpy as np
from pyscf import dft, gto
from scipy.linalg import eigh


def cusp_jet(
    mol: gto.Mole, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the common electron-nucleus cusp factor and logarithmic derivatives.

    Returns:
        Factor, gradient of its logarithm and Laplacian divided by the factor.
    """
    rel = points[:, None] - mol.atom_coords()
    r = np.linalg.norm(rel, axis=-1)
    z = mol.atom_charges()
    u = 1 / (1 + z * r)
    value = np.exp(-(z * r * u).sum(1))
    gradient = -np.einsum("bad,ba->bd", rel, z * u * u / r)
    lap = (-2 * z * u**3 / r).sum(1) + (gradient**2).sum(1)
    return value, gradient, lap


def confined_jet(
    mol: gto.Mole,
    points: np.ndarray,
    origin: np.ndarray,
    radius: float,
    jet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the same compact orbital envelope in ion and response calculations.

    Returns:
        Confined orbital values, Cartesian gradients and Laplacians.
    """
    rel = points - origin
    r = np.maximum(np.linalg.norm(rel, axis=1), 1e-300)
    t = np.clip(2 * r / radius - 1, 0, 1)
    w = (1 - t) ** 3 * (1 + 3 * t + 6 * t * t)
    dw = -30 * t * t * (1 - t) ** 2 * 2 / radius
    ddw = -60 * t * (1 - t) * (1 - 2 * t) * (2 / radius) ** 2
    gradient = rel * (dw / r)[:, None]
    lap = ddw + 2 * dw / r
    if mol.nelectron == 1:
        f, g, dd = cusp_jet(mol, points)
        lap = f * (lap + 2 * (g * gradient).sum(1) + w * dd)
        gradient = f[:, None] * (gradient + w[:, None] * g)
        w = f * w
    dd = (
        (jet[4] + jet[7] + jet[9]) * w[:, None]
        + 2 * np.einsum("bd,dbi->bi", gradient, jet[1:4])
        + lap[:, None] * jet[0]
    )
    grad = w[None, :, None] * jet[1:4] + gradient.T[:, :, None] * jet[0]
    return w[:, None] * jet[0], grad, dd


def one_electron_states(
    mol: gto.Mole, roots: int, origin: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve the one-electron molecular Hamiltonian on an atom-centered grid.

    Returns:
        Absolute energies, cusp-weighted AO coefficients, transition moments
        of first and second order and ionic equation defects in Hartree.

    Raises:
        ValueError: The requested roots exceed the independent basis dimension.
    """
    grid = dft.gen_grid.Grids(mol)
    grid.level = 5
    grid.build(with_non0tab=False)
    overlap = np.zeros((mol.nao, mol.nao))
    hamiltonian = np.zeros_like(overlap)
    squared = np.zeros_like(overlap)
    strong = np.zeros_like(overlap)
    position = np.zeros((3, *overlap.shape))
    second = np.zeros((3, 3, *overlap.shape))
    for start in range(0, len(grid.coords), 512):
        points = grid.coords[start : start + 512]
        w = grid.weights[start : start + 512]
        jet = mol.eval_gto("GTOval_sph_deriv2", points)
        val, gradient, dd = confined_jet(mol, points, origin, radius, jet)
        potential = mol.energy_nuc() - (
            mol.atom_charges()
            / np.linalg.norm(points[:, None] - mol.atom_coords(), axis=-1)
        ).sum(1)
        h = potential[:, None] * val - 0.5 * dd
        weighted = w[:, None] * val
        overlap += weighted.T @ val
        hamiltonian += weighted.T @ (potential[:, None] * val)
        for derivative in gradient:
            hamiltonian += 0.5 * derivative.T @ (w[:, None] * derivative)
        strong += weighted.T @ h
        squared += h.T @ (w[:, None] * h)
        rel = points - origin
        for i in range(3):
            first = weighted * rel[:, [i]]
            position[i] += first.T @ val
            for j in range(i + 1):
                second[i, j] += first.T @ (rel[:, [j]] * val)
    vals, vectors = eigh(overlap)
    keep = vals > vals[-1] * 1e-8
    if keep.sum() < roots:
        raise ValueError("Too few independent orbitals for the requested ionic roots")
    orth = vectors[:, keep] / np.sqrt(vals[keep])
    hamiltonian = (hamiltonian + hamiltonian.T) / 2
    energy, coeff = eigh(orth.T @ hamiltonian @ orth, subset_by_index=(0, roots - 1))
    coeff = orth @ coeff
    defect = np.sqrt(
        np.maximum(
            np.diag(coeff.T @ squared @ coeff)
            - 2 * energy * np.diag(coeff.T @ strong @ coeff)
            + energy**2,
            0,
        )
    )
    moments = coeff.T @ position @ coeff
    moments2 = coeff.T @ second @ coeff
    for i in range(3):
        for j in range(i):
            moments2[j, i] = moments2[i, j]
    return (
        energy,
        coeff,
        moments.transpose(1, 2, 0),
        moments2.transpose(2, 3, 0, 1),
        defect,
    )
