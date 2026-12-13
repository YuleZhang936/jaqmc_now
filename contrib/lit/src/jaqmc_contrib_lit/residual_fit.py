# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Least-squares solution of the full driven equation in a common real span."""

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms


def resolve_fields(
    values: np.ndarray, actions: np.ndarray, tolerance: float
) -> np.ndarray:
    """Whiten real sampled columns twice to resolve near dependencies.

    The first pass limits the gain on unresolved singular directions. The
    second uses the original rows again, so a squared condition number in
    the first Gram matrix does not set the final rank. The metric includes
    the Hamiltonian action to retain directions with small norm but large
    curvature. The cutoff acts on the singular values of the scaled fields.

    Returns:
        A map from the conditioned basis to the original columns.

    Raises:
        ValueError: No independent directions or invalid tolerance.
    """
    if not 0 < tolerance < 1:
        raise ValueError("Expected a positive relative tolerance below one")
    mass = (values**2).sum(0) + (actions**2).sum(0)
    if not np.any(mass > 0):
        raise ValueError("Empty field span")
    scale = np.sqrt(np.where(mass > 0, mass, 1.0))
    v, w = values / scale, actions / scale
    e, q = linalg.eigh(v.T @ v + w.T @ w)
    if tolerance >= 1e-6:
        keep = e > tolerance**2 * e[-1]
        return q[:, keep] / np.sqrt(e[keep]) / scale[:, None]
    floor = 1e-12 * e[-1]
    u = q / np.sqrt(np.maximum(e, floor)) / scale[:, None]
    v, w = values @ u, actions @ u
    t, r = linalg.eigh(v.T @ v + w.T @ w)
    # Below the first floor the second-pass squared singular values are
    # expressed in units of that floor. Cap the combined gain at 1e12.
    keep = t > max(tolerance**2 * e[-1] / floor, 1e-12)
    return (u @ r[:, keep]) / np.sqrt(t[keep])


def fit_residual(
    values: np.ndarray,
    actions: np.ndarray,
    source: np.ndarray,
    z: np.ndarray,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, int]:
    """Fit complex responses before any independent validation.

    Returns:
        Complex coefficients indexed by original feature and frequency, and
        the effective dimension of the joint amplitude and action span.
    """
    center = z.real.mean()
    shifted = actions - center * values
    u = resolve_fields(values, shifted, tolerance)
    v, w = values @ u, shifted @ u
    s, t, k = v.T @ v, v.T @ w, w.T @ w
    p, q = v.T @ source, w.T @ source
    coeff = np.empty((v.shape[1], len(z)), dtype=complex)
    for i, delta in enumerate(z - center):
        gram = k - delta * t.T - delta.conjugate() * t + abs(delta) ** 2 * s
        coeff[:, i] = linalg.solve(gram, q - delta.conjugate() * p, assume_a="pos")
    return u @ coeff, u.shape[1]


def relax_response(
    model: Ritz, forms: ResponseForms, z: np.ndarray, cutoff: float
) -> np.ndarray:
    """Minimize the driven residual over all Ritz amplitudes above a cutoff.

    The constrained amplitudes come from the fit alone. The high-energy
    part compensates for the full action defect of those amplitudes,
    including action outside the retained Ritz space.

    Args:
        model: Ritz system in energy order.
        forms: Fit moments projected into the same Ritz coordinates.
        z: Complex excitation energies.
        cutoff: Maximum protected energy, in Hartree.

    Returns:
        Complex coefficients by frequency, raw field and source.
    """
    split = np.searchsorted(model.energy, cutoff, side="right")
    c = model.amplitudes(z)
    if split < len(model.energy):
        s, t, k = forms.overlap, forms.action, forms.squared
        high = slice(split, None)
        for i, shift in enumerate(z):
            gram = (
                k[high]
                - shift * t.T[high]
                - shift.conjugate() * t[high]
                + abs(shift) ** 2 * s[high]
            )
            rhs = (
                forms.action_source[high]
                - shift.conjugate() * forms.source[high]
                - gram[:, :split] @ c[i, :split]
            )
            c[i, high] = linalg.solve(gram[:, high], rhs, assume_a="pos")
    return model.vectors @ c
