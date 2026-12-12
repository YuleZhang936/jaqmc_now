# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Source-preserving overlap truncation and independent NES response validation."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.orbital import Ritz


def nes_projection(
    overlap: np.ndarray, action: np.ndarray, sources: int, tolerance: float
) -> Ritz:
    """Protect the joint source span and diagonalize the normalized complement.

    Returns:
        Excitation energies, Ritz vectors in the raw basis and transition dipoles.

    Raises:
        ValueError: A requested physical source has zero norm.
    """
    s = overlap
    if np.any(np.diag(s)[:sources] <= 0):
        raise ValueError("Zero dipole source in NES projection")
    values, vectors = linalg.eigh(s[:sources, :sources])
    keep = values > np.finfo(float).eps * sources * values[-1]
    source = vectors[:, keep] / np.sqrt(values[keep])
    cross = source @ (source.T @ s[:sources, sources:])
    gram = s[sources:, sources:] - s[sources:, :sources] @ cross
    diag = np.diag(gram)
    active = diag > np.finfo(float).eps * len(s) * np.diag(s)[sources:]
    scale = np.sqrt(diag[active])
    normalized = gram[np.ix_(active, active)] / scale[:, None] / scale
    values, vectors = linalg.eigh((normalized + normalized.T) / 2)
    keep = values > tolerance * values.max(initial=0.0)
    tail = np.zeros((len(diag), keep.sum()))
    tail[active] = vectors[:, keep] / scale[:, None] / np.sqrt(values[keep])
    transform = np.block(
        [
            [source, -cross @ tail],
            [np.zeros((len(diag), source.shape[1])), tail],
        ]
    )
    h = transform.T @ action @ transform
    metric = transform.T @ s @ transform
    energies, rotation = linalg.eigh((h + h.T) / 2, (metric + metric.T) / 2)
    u = transform @ rotation
    return Ritz(energies, u, u.T @ s[:, :sources])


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
            return (left.conj() * (matrix @ right)).sum(0).real

        norm = form(c, self.overlap, c)
        diagonal = form(c, self.squared, c) + form(u, self.overlap, u)
        residual = diagonal - 2 * form(u, self.action, c)
        # Re-evaluate near cancellation directly with the original weighted fields.
        small = np.flatnonzero(residual <= 1e-8 * diagonal)
        for offset in range(0, len(small), 32):
            idx = small[offset : offset + 32]
            diff = self.w @ c[:, idx] - self.v @ u[:, idx]
            residual[idx] = (abs(diff) ** 2).sum(0)
        mass = np.diag(self.overlap)[:axes]
        return norm.reshape(n, axes), np.sqrt(residual.reshape(n, axes) / mass)
