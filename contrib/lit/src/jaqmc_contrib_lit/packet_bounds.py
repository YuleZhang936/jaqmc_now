# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Complementary dipole functionals evaluated on independent quadrature."""

from dataclasses import dataclass

import numpy as np
from scipy import linalg, optimize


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

    def minimum_residual_at_strength(
        self, z: complex, axis: int, lower: float, upper: float
    ) -> tuple[float, np.ndarray]:
        """Minimize the full complex residual over a range of response norms.

        This diagnostic uses one measured metric for both the squared norm
        and the residual. Coefficients optimized on validation data must
        never be used for prediction.

        Args:
            z: Complex excitation energy.
            axis: Source column index in these forms.
            lower: Minimum allowed squared norm of the response.
            upper: Maximum allowed squared norm.

        Returns:
            Minimum source-relative residual and a minimizing coefficient vector.

        Raises:
            ValueError: The interval, source or measured action is invalid.
        """
        mass = self.mass[axis]
        if not (0 < lower <= upper < np.inf and mass > 0):
            raise ValueError("Expected a positive source and bounded positive strength")
        t = self.action
        gram = self.squared - z * t.T - z.conjugate() * t + abs(z) ** 2 * self.overlap
        source = self.action_source[:, axis] - z.conjugate() * self.source[:, axis]
        values, modes = linalg.eigh(
            (gram + gram.conj().T) / 2, (self.overlap + self.overlap.T) / 2
        )
        if values[0] <= 0:
            raise ValueError("The measured shifted action must be positive definite")
        proj = modes.conj().T @ source
        y = proj / values
        strength = float(np.vdot(y, y).real)
        if not lower <= strength <= upper:
            target = np.clip(strength, lower, upper)
            radius = np.sqrt(target)
            # Write the multiplier as beta - lambda_min. Nonnegative beta
            # makes the Lagrangian convex even on the inner boundary.
            gaps = values - values[0]
            minimum = gaps == 0
            y = np.divide(proj, gaps, out=np.zeros_like(proj), where=~minimum)
            if not proj[minimum].any() and linalg.norm(y) <= radius:
                # The source misses the bottom eigenspace. Complete the
                # norm there without changing the stationary equation.
                y[0] = np.sqrt(max(0.0, target - np.vdot(y, y).real))
            else:

                def mismatch(beta: float) -> float:
                    if beta == 0:
                        return (
                            np.inf if proj[minimum].any() else linalg.norm(y) - radius
                        )
                    return linalg.norm(proj / (gaps + beta)) - radius

                beta = optimize.brentq(
                    mismatch, 0.0, 2 * linalg.norm(proj) / radius, xtol=1e-24
                )
                y = proj / (gaps + beta)
        defect = mass + np.vdot(y, values * y - 2 * proj).real
        return float(np.sqrt(max(0.0, defect) / mass)), modes @ y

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
