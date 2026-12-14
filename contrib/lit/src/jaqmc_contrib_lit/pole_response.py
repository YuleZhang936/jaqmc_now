# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolve signed bound modes from a grid of complex response wavefunctions."""

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.orbital import Ritz


def extract_modes(
    model: Ritz, response: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, Ritz]:
    r"""Recover isolated residues while retaining the model's energy and phase.

    Subtract the complete known pole expansion. In a window of two
    half-widths around each resolved pole, remove a local quadratic in
    :math:`z` from the field and all pole columns. Fit their residues
    together over the stacked windows. The residues and
    polynomial coefficients are real. Only modes with a nonzero dipole,
    a complete window and both neighboring gaps above two half-widths
    can be separated here. The returned vectors include the original modes.

    Args:
        model: Ordered real pole model with one dipole component.
        response: Corrected complex coefficients, one column per shift.
        z: Increasing frequency grid with constant positive imaginary part.

    Returns:
        Indices into the model and the corresponding extracted modes.

    Raises:
        ValueError: Invalid model, mismatched grids or insufficient resolution.
    """
    energy, dipole = model.energy, model.dipoles
    if (
        z.ndim != 1
        or len(z) < 3
        or not np.all(np.isfinite(z))
        or not np.all(np.diff(z.real) > 0)
        or z.imag[0] <= 0
        or not np.allclose(z.imag, z.imag[0], atol=0, rtol=1e-12)
        or energy.ndim != 1
        or not len(energy)
        or not np.all(np.diff(energy) >= 0)
        or dipole.shape != (len(energy), 1)
        or model.vectors.shape != (len(response), len(energy))
        or response.shape != (len(response), len(z))
    ):
        raise ValueError("Expected a single source, ordered poles and a common width")
    eta = z.imag[0]
    edges = np.r_[z.real[0], energy, z.real[-1]]
    isolated = np.minimum(np.diff(edges)[:-1], np.diff(edges)[1:]) > 2 * eta
    indices = np.flatnonzero(
        isolated
        & (energy >= z.real[0] + 2 * eta)
        & (energy <= z.real[-1] - 2 * eta)
        & (dipole[:, 0] != 0)
    )
    remainder = response - model.vectors @ model.amplitudes(z)[:, :, 0].T
    vectors = model.vectors[:, indices].astype(float)
    design, values = [], []
    kernel = eta / (energy[indices] - z[:, None])
    for i in indices:
        grid = (z - energy[i]) / eta
        mask = abs(grid.real) <= 2
        h = grid[mask]
        if len(h) < 3:
            raise ValueError("Insufficient grid resolution to separate a pole")
        smooth = np.column_stack((np.ones_like(h), h, h**2))
        data = np.column_stack((kernel[mask], remainder[:, mask].T))
        q, _ = linalg.qr(np.vstack((smooth.real, smooth.imag)), mode="economic")
        both = np.vstack((data.real, data.imag))
        projected = both - q @ (q.T @ both)
        design.append(projected[:, : len(indices)])
        values.append(projected[:, len(indices) :])
    if len(indices):
        coeff, _, rank, _ = linalg.lstsq(
            np.vstack(design), np.vstack(values), cond=1e-10
        )
        if rank != len(indices):
            raise ValueError("Unresolved pole combination")
        vectors += coeff.T * (eta / dipole[indices, 0])
    return indices, Ritz(energy[indices], vectors, dipole[indices])


def replace_modes(
    response: np.ndarray, z: np.ndarray, old: Ritz, new: Ritz
) -> np.ndarray:
    """Return the response after exchanging poles and retaining the background."""
    return response + (
        new.vectors @ new.amplitudes(z)[:, :, 0].T
        - old.vectors @ old.amplitudes(z)[:, :, 0].T
    )
