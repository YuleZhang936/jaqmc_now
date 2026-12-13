# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Source-preserving overlap truncation and independent NES response validation."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.orbital import Ritz


def nes_projection(
    overlap: np.ndarray, action: np.ndarray, sources: int, tolerance: float
) -> Ritz:
    """Protect the joint source span and diagonalize the normalized complement.

    Returns:
        Excitation energies, Ritz vectors in the raw basis and transition dipoles.
    """
    return nested_projections(overlap, action, sources, tolerance, (len(overlap),))[0]


def orthogonal_extension(
    s: np.ndarray, prior: np.ndarray, tolerance: float
) -> np.ndarray:
    """Return normalized new columns orthogonal to a retained prefix."""
    start = len(prior)
    # The preceding Ritz vectors are orthonormal in this same sample metric.
    cross = prior @ (prior.T @ s[:start, start:])
    gram = s[start:, start:] - s[start:, :start] @ cross
    diag = np.diag(gram)
    active = diag > np.finfo(float).eps * len(s) * np.diag(s)[start:]
    scale = np.sqrt(diag[active])
    normalized = gram[np.ix_(active, active)] / scale[:, None] / scale
    values, vectors = linalg.eigh((normalized + normalized.T) / 2)
    keep = values > tolerance * values.max(initial=0.0)
    tail = np.zeros((len(diag), keep.sum()))
    tail[active] = vectors[:, keep] / scale[:, None] / np.sqrt(values[keep])
    return np.vstack((-cross @ tail, tail))


def nested_projections(
    overlap: np.ndarray,
    action: np.ndarray,
    sources: int,
    tolerance: float,
    ends: tuple[int, ...],
) -> list[Ritz]:
    """Protect the sources and all previously retained modes at each prefix.

    Returns:
        A Galerkin eigensystem for every requested column prefix.

    Raises:
        ValueError: A requested physical source has zero norm.
    """
    if np.any(np.diag(overlap)[:sources] <= 0):
        raise ValueError("Zero dipole source in NES projection")
    values, vectors = linalg.eigh(overlap[:sources, :sources])
    keep = values > np.finfo(float).eps * sources * values[-1]
    prior = vectors[:, keep] / np.sqrt(values[keep])
    models = []
    for end in ends:
        start = len(prior)
        s = overlap[:end, :end]
        extra = orthogonal_extension(s, prior, tolerance)
        transform = np.column_stack((np.pad(prior, ((0, end - start), (0, 0))), extra))
        h = transform.T @ action[:end, :end] @ transform
        metric = transform.T @ s @ transform
        energies, rotation = linalg.eigh((h + h.T) / 2, (metric + metric.T) / 2)
        prior = transform @ rotation
        models.append(Ritz(energies, prior, prior.T @ s[:, :sources]))
    return models


def action_ordered_projection(
    model: Ritz, action: np.ndarray, squared: np.ndarray
) -> Ritz:
    """Estimate a symmetric Hamiltonian in order of increasing action norm.

    For exact integration the two estimates of each off-diagonal entry
    coincide. With sampled fields we use the action on the lower-norm mode,
    retaining both estimates for degenerate singular values.

    Returns:
        Orthonormal Ritz basis with the original source projection.
    """
    u = model.vectors
    gram = u.T @ squared @ u
    values, modes = linalg.eigh((gram + gram.T) / 2)
    q = u @ modes
    h = q.T @ action @ q
    tied = np.isclose(values[:, None], values[None, :], rtol=1e-10, atol=1e-12)
    lower = np.tril(h, -1)
    symmetric = np.where(tied, (h + h.T) / 2, lower + lower.T)
    energy, rotation = linalg.eigh(symmetric)
    return Ritz(energy, q @ rotation, rotation.T @ modes.T @ model.dipoles)


def folded_projection(
    model: Ritz, shifted_gram: np.ndarray, half_width: float
) -> tuple[Ritz, np.ndarray]:
    """Resolve a spectral window using the full action before Rayleigh-Ritz.

    Args:
        model: Orthonormal Ritz basis of one retained derivative prefix.
        shifted_gram: Gram matrix of the sampled columns
            ``W - center * V``, including any later prefixes.
        half_width: Maximum RMS deviation from the window center in Hartree.

    Returns:
        Ritz model on the selected modes and the original dipole sources,
        and the selected squared deviations in Hartree squared.

    Raises:
        ValueError: The requested window has zero or negative width.
    """
    if half_width <= 0:
        raise ValueError("Folded spectrum requires a positive window width")
    u = model.vectors
    # Squaring the small projected Hamiltonian would lose the component
    # of each action outside the retained space.
    gram = u.T @ shifted_gram[: len(u), : len(u)] @ u
    values, modes = linalg.eigh(
        (gram + gram.T) / 2, subset_by_value=(-np.inf, half_width**2)
    )
    # Preserve the joint source span even if it overlaps the selected modes.
    sources = linalg.orth(model.dipoles)
    basis = linalg.orth(np.column_stack((sources, modes)))
    h = basis.T @ (model.energy[:, None] * basis)
    energy, rotation = linalg.eigh((h + h.T) / 2)
    transform = basis @ rotation
    return Ritz(energy, u @ transform, transform.T @ model.dipoles), values


def minimum_residual(
    v: np.ndarray, w: np.ndarray, models: list[Ritz], shift: complex, tolerance: float
) -> tuple[list[np.ndarray], list[int], np.ndarray]:
    """Fit independent least-squares coefficients in each retained Ritz space.

    QR of the augmented fields preserves the least-squares norms for all
    prefixes. The SVD acts on the reduced operator, avoiding normal equations.

    Returns:
        Raw coefficients, effective ranks and in-sample residuals for each fit.
    """
    axes = models[0].dipoles.shape[1]
    augmented = np.column_stack((w - shift * v, v[:, :axes]))
    (r,) = linalg.qr(augmented, mode="r", overwrite_a=True)
    rhs = r[: v.shape[1] + axes, -axes:]
    results, ranks, residuals = [], [], []
    mass = linalg.norm(rhs, axis=0)
    for model in models:
        u = model.vectors
        operator = r[: len(rhs), : len(u)] @ u
        y, _, rank, _ = linalg.lstsq(
            operator, rhs, cond=tolerance, lapack_driver="gelsd"
        )
        results.append(u @ y)
        ranks.append(rank)
        residuals.append(linalg.norm(operator @ y - rhs, axis=0) / mass)
    return results, ranks, np.asarray(residuals)


@dataclass
class ValidationFields:
    """Weighted blind fields and their Gram matrices for repeated frozen fits."""

    v: np.ndarray
    w: np.ndarray
    overlap: np.ndarray
    action: np.ndarray
    squared: np.ndarray

    @classmethod
    def from_fields(cls, v: np.ndarray, w: np.ndarray) -> "ValidationFields":
        return cls(v, w, v.T @ v, v.T @ w, w.T @ w)

    @cached_property
    def _reduced(self) -> tuple[np.ndarray, np.ndarray]:
        # The left orthogonal factor of [V, W] preserves all residual norms.
        (upper,) = linalg.qr(np.column_stack((self.v, self.w)), mode="r")
        r = upper[: upper.shape[1]].copy()
        m = self.v.shape[1]
        return r[:, :m], r[:, m:]

    def measure(
        self, coeff: np.ndarray, z: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return norms and relative strong residuals for all sources and shifts."""
        n, m, axes = coeff.shape
        c = coeff.transpose(1, 0, 2).reshape(m, -1)
        u = (
            (coeff * z[:, None, None] + np.eye(m, axes))
            .transpose(1, 0, 2)
            .reshape(m, -1)
        )

        def form(left: np.ndarray, matrix: np.ndarray, right: np.ndarray) -> np.ndarray:
            return (left.conj() * (matrix[:m, :m] @ right)).sum(0).real

        norm = form(c, self.overlap, c)
        diagonal = form(c, self.squared, c) + form(u, self.overlap, u)
        residual = diagonal - 2 * form(u, self.action, c)
        # Re-evaluate near cancellation before squaring. For broad sweeps,
        # amortize one thin QR across all shifts and independent readouts.
        small = np.flatnonzero(residual <= 1e-8 * diagonal)
        v, w = self.v, self.w
        if len(small) > v.shape[1] and len(v) > 2 * v.shape[1]:
            v, w = self._reduced
        for offset in range(0, len(small), 32):
            idx = small[offset : offset + 32]
            diff = w[:, :m] @ c[:, idx] - v[:, :m] @ u[:, idx]
            residual[idx] = (abs(diff) ** 2).sum(0)
        mass = np.diag(self.overlap)[:axes]
        return norm.reshape(n, axes), np.sqrt(residual.reshape(n, axes) / mass)


def response_defect(
    model: Ritz,
    z: np.ndarray,
    overlap: np.ndarray,
    action: np.ndarray,
    squared: np.ndarray,
) -> dict:
    """Separate the sampled residual inside and outside the retained NES space.

    Returns:
        Relative residual components, the smallest action leakage in Hartree,
        and its necessary residual floor at each measured response norm.

    Raises:
        ValueError: The validation metric loses rank or omits a dipole source.
    """
    u = model.vectors
    ns = model.dipoles.shape[1]
    s = u.T @ overlap @ u
    t = u.T @ action @ u
    k = u.T @ squared @ u
    mass = np.diag(overlap)[:ns]
    eigen, rotation = linalg.eigh((s + s.T) / 2)
    if eigen[0] <= len(s) * np.finfo(float).eps * eigen[-1] or np.any(mass <= 0):
        raise ValueError("Unresolved validation metric for the retained response")
    # In validation coordinates T need not be symmetric. The action escaping
    # the retained space is the Schur complement K - T^T S^{-1} T.
    q = rotation / np.sqrt(eigen)
    h = q.T @ t @ q
    leak = q.T @ k @ q - h.T @ h
    leak = (leak + leak.T) / 2
    d = q.T @ (u.T @ overlap[:, :ns])
    if not np.allclose((d * d).sum(0), mass, rtol=1e-7, atol=0):
        raise ValueError("The response space must contain the sources")
    c = (np.sqrt(eigen)[:, None] * rotation.T) @ model.amplitudes(z)
    inside = h @ c - z[:, None, None] * c - d
    leakage = np.sqrt(max(0.0, float(linalg.eigvalsh(leak, subset_by_index=[0, 0])[0])))
    outside2 = (c.conj() * (leak @ c)).sum(1).real
    return dict(
        minimum_action_leakage=leakage,
        leakage_residual_floor=(leakage * linalg.norm(c, axis=1) / np.sqrt(mass)).T,
        in_space_residual=(linalg.norm(inside, axis=1) / np.sqrt(mass)).T,
        out_of_space_residual=np.sqrt(np.maximum(0.0, outside2) / mass).T,
    )
