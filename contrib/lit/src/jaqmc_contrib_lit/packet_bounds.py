# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Complementary dipole functionals evaluated on independent quadrature."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg


@dataclass
class ResponseForms:
    """Full-space moments pulled back to a retained packet basis."""

    overlap: np.ndarray
    action: np.ndarray
    squared: np.ndarray
    source: np.ndarray
    action_source: np.ndarray
    mass: np.ndarray

    @classmethod
    def project(
        cls,
        vectors: np.ndarray,
        axes: int,
        overlap: np.ndarray,
        action: np.ndarray,
        squared: np.ndarray,
    ) -> "ResponseForms":
        """Return reduced moments, keeping the measured out-of-space action."""
        u = vectors
        return cls(
            u.T @ overlap @ u,
            u.T @ action @ u,
            u.T @ squared @ u,
            u.T @ overlap[:, :axes],
            u.T @ action[:axes].T,
            np.diag(overlap)[:axes],
        )

    def readouts(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper stationary vectors, sharing one factor per shift."""
        h = self.action + self.action.T
        coeff = []
        for shift in z:
            q = self.squared - shift.real * h + abs(shift) ** 2 * self.overlap
            rhs = np.column_stack(
                (
                    self.source,
                    self.action_source - shift.real * self.source,
                )
            )
            factor = linalg.cho_factor((q + q.T) / 2)
            coeff.append(linalg.cho_solve(factor, rhs))
        u, y = np.split(np.asarray(coeff), 2, axis=-1)
        return u, y

    def measure(
        self, z: np.ndarray, u: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate the two functionals and sampled self-adjointness defect.

        The exact integral of the last term is zero. With sampled moments add
        it to upper minus lower before comparing with the squared equation
        residual divided by the squared broadening.

        Returns:
            Three arrays indexed by frequency and source.
        """
        omega, width = z.real[:, None], z.imag[:, None]

        def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return (a * b).sum(axis=1)

        def quadratic(c: np.ndarray) -> np.ndarray:
            return (
                dot(c, self.squared @ c)
                - 2 * omega * dot(c, self.action @ c)
                + abs(z[:, None]) ** 2 * dot(c, self.overlap @ c)
            )

        lower = 2 * dot(u, self.source) - quadratic(u)
        coupling = dot(y, self.action_source) - omega * dot(y, self.source)
        upper = (self.mass - 2 * coupling + quadratic(y)) / width**2
        skew = 2 * dot(y, (self.action.T - self.action) @ u)
        return lower, upper, skew


def packet_bounds(data: dict, z: np.ndarray) -> dict:
    """Refit complementary readouts on the pooled span and freeze for validation.

    Returns:
        Independent group estimates of the lower and upper functionals,
        their averages and the implied strong residual of the paired solution.
        Finite quadrature does not enforce variational ordering.
    """
    count = len(data["ground_validation"])
    axes = data["pooled_dipoles"].shape[1]

    def forms(name: str) -> ResponseForms:
        return ResponseForms.project(
            data["pooled_vectors"],
            axes,
            data[f"{name}_overlap"],
            data[f"{name}_action"],
            data[f"{name}_squared"],
        )

    u, y = forms("pooled").readouts(z)
    groups = np.asarray([forms(f"blind_{i}").measure(z, u, y) for i in range(count)])
    lower, upper, skew = groups.mean(0).transpose(0, 2, 1)
    gap = upper - lower + skew
    source = data["source_strength"][:, None]
    return dict(
        variational_lower=lower,
        variational_upper=upper,
        variational_skew=skew,
        variational_by_group=groups,
        variational_relative_residual=z.imag * np.sqrt(np.maximum(gap, 0) / source),
    )
