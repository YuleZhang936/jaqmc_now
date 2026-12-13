# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Adaptive projection of the high-energy least-squares solve over a band."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms


@dataclass
class BandSolution:
    """Raw single-source coefficients and fit-only linear solver diagnostics."""

    coefficients: np.ndarray
    indices: np.ndarray
    direct: np.ndarray
    relative_bound: np.ndarray


def solve_band(
    model: Ritz,
    forms: ResponseForms,
    z: np.ndarray,
    cutoff: float,
    *,
    tolerance: float = 1e-7,
    limit: int = 64,
) -> BandSolution:
    """Share high-energy solves across shifts at a single broadening.

    The high normal matrix at the right edge supplies a common metric.
    Its first derivative bounds the smallest eigenvalue throughout the
    interval because the quadratic term is a positive overlap. The
    stopping criterion bounds coefficient error relative to the computed
    Ritz amplitudes for the sampled normal equations in exact arithmetic.
    Unresolved frequencies receive a direct solve.

    Returns:
        Raw coefficients by field and frequency, selected snapshot indices,
        direct fallback indices and final relative coefficient error bounds.

    Raises:
        ValueError: Invalid shifts, solver controls or source count.
    """
    if (
        z.ndim != 1
        or not len(z)
        or not np.all(np.isfinite(z))
        or z.imag[0] <= 0
        or np.any(z.imag != z.imag[0])
        or tolerance <= 0
        or limit < 1
        or model.dipoles.shape[1] != 1
    ):
        raise ValueError(
            "Expected one source, a common positive width and positive solver controls"
        )
    split = int(np.searchsorted(model.energy, cutoff, side="right"))
    c = model.amplitudes(z)[:, :, 0].T.copy()
    selected = []
    bound = np.zeros(len(z))
    fallback = np.empty(0, dtype=int)
    if split == len(c):
        return BandSolution(model.vectors @ c, fallback, fallback, bound)
    high = slice(split, None)
    s, t, k = forms.overlap, forms.action, forms.squared
    edge = z[np.argmax(z.real)]
    delta = edge.real - z.real
    # The right-hand side includes the fixed low-pole amplitudes.
    low = c[:split]
    rhs = (
        forms.action_source[high]
        - forms.source[high] * z.conj()
        - k[high, :split] @ low
        + z * (t.T[high, :split] @ low)
        + z.conj() * (t[high, :split] @ low)
        - abs(z) ** 2 * (s[high, :split] @ low)
    )
    a = s[high, high]
    h = t[high, high]
    gram = k[high, high] - edge * h.T - edge.conjugate() * h + abs(edge) ** 2 * a
    gram = (gram + gram.conj().T) / 2
    linear = h + h.T - 2 * edge.real * a
    factor = linalg.cholesky(gram, lower=True)
    transform = linalg.solve_triangular(factor.conj().T, np.eye(len(gram)), lower=False)
    linear_fit = transform.conj().T @ linear @ transform
    mass = transform.conj().T @ a @ transform
    b = transform.conj().T @ rhs
    slope = linalg.eigvalsh(linear_fit, subset_by_index=(0, 0))[0]
    floor = 1 + delta * slope
    gain = 1 / np.sqrt(linalg.eigvalsh(gram, subset_by_index=(0, 0))[0])
    # Build a Galerkin approximation in whitened coordinates. Enrich
    # with independent residuals rather than equally spaced snapshots.
    q = np.empty((len(gram), 0), complex)
    r = b
    c[high] = 0
    while True:
        denominator = floor * np.linalg.norm(c, axis=0)
        bound = np.divide(
            gain * np.linalg.norm(r, axis=0),
            denominator,
            out=np.full(len(z), np.inf),
            where=denominator > 0,
        )
        eligible = np.flatnonzero((bound > tolerance) & (floor > 0))
        remaining = min(limit, len(gram)) - q.shape[1]
        if not len(eligible) or remaining < 1:
            break
        block = []
        scores = bound.copy()
        scores[floor <= 0] = 0
        # Pick separated maxima on the grid to avoid repeated work
        # around one resonance within the same update.
        for _ in range(min(6, remaining)):
            i = int(np.argmax(scores))
            if scores[i] <= tolerance:
                break
            u = delta[i]
            mat = np.eye(len(gram)) + u * (linear_fit + u * mass)
            y = linalg.solve(mat, r[:, i], assume_a="pos")
            block.append(y)
            selected.append(i)
            scores[abs(delta - u) <= np.ptp(delta) / 32] = 0
        y = np.column_stack(block)
        y /= np.maximum(np.linalg.norm(y, axis=0), np.finfo(float).tiny)
        for _ in range(2):
            y -= q @ (q.conj().T @ y)
        extension, sv, _ = linalg.svd(y, full_matrices=False)
        if sv[0] < 1e-13:
            break
        # Reject nearly parallel directions before reorthogonalizing the union.
        q, _ = linalg.qr(
            np.column_stack((q, extension[:, sv > 1e-13])), mode="economic"
        )
        dq = linear_fit @ q
        aq = mass @ q
        u = delta[:, None, None]
        reduced = np.eye(q.shape[1]) + u * (q.conj().T @ dq + u * (q.conj().T @ aq))
        coeff = np.linalg.solve(reduced, (q.conj().T @ b).T[:, :, None])[:, :, 0].T
        c[high] = (transform @ q) @ coeff
        r = b - q @ coeff - delta * (dq @ coeff) - delta**2 * (aq @ coeff)
    fallback = np.flatnonzero(bound > tolerance)
    for i in fallback.tolist():
        u = delta[i]
        c[high, i] = linalg.solve(
            gram + u * (linear + u * a), rhs[:, i], assume_a="pos"
        )
    bound[fallback] = 0
    return BandSolution(
        model.vectors @ c, np.asarray(selected, dtype=int), fallback, bound
    )


def project_low_band(model: Ritz, action: np.ndarray, cutoff: float) -> Ritz:
    """Return a Hermitian projection within the selected low Ritz subspace.

    The first pass has selected a subspace using the full action norm.
    The second pass uses both orders of the sampled Hamiltonian only
    inside this subspace. The remaining directions stay unchanged.
    """
    split = int(np.searchsorted(model.energy, cutoff, side="right"))
    q = model.vectors[:, :split]
    h = q.T @ action @ q
    energy, rotation = linalg.eigh((h + h.T) / 2)
    all_energy = np.r_[energy, model.energy[split:]]
    u = np.column_stack((q @ rotation, model.vectors[:, split:]))
    d = np.vstack((rotation.T @ model.dipoles[:split], model.dipoles[split:]))
    order = np.argsort(all_energy)
    return Ritz(all_energy[order], u[:, order], d[order])


def dress_low_band(model: Ritz, forms: ResponseForms, cutoff: float) -> Ritz:
    """Reduce the action defect of each low mode using the high complement.

    Each real correction minimizes the squared shifted action at unit
    amplitude of one low mode and zero amplitude of the other low modes.
    An orthogonal change of basis keeps the full trial span. Only the
    corrected low block receives a new Rayleigh-Ritz solve. The original
    high energies serve only to identify the complement for constrained
    least squares. They are not poles of the rotated high block.

    Returns:
        An ordered Ritz system with unchanged projected source function.
    """
    n = int(np.searchsorted(model.energy, cutoff, side="right"))
    if not n:
        return model
    eye = np.eye(len(model.energy))
    columns = eye[:, :n].copy()
    s, t, k = forms.overlap, forms.action, forms.squared
    if n < len(eye):
        h = t + t.T
        for i, e in enumerate(model.energy[:n]):
            gram = k[n:, n:] - e * h[n:, n:] + e**2 * s[n:, n:]
            rhs = k[n:, i] - e * h[n:, i] + e**2 * s[n:, i]
            columns[n:, i] = linalg.solve((gram + gram.T) / 2, -rhs, assume_a="pos")
    q, _ = linalg.qr(columns, mode="full")
    low = q[:, :n]
    block = low.T @ t @ low
    energies, rotation = linalg.eigh((block + block.T) / 2)
    q[:, :n] = low @ rotation
    all_energy = np.r_[energies, model.energy[n:]]
    order = np.argsort(all_energy)
    q = q[:, order]
    return Ritz(all_energy[order], model.vectors @ q, q.T @ model.dipoles)
