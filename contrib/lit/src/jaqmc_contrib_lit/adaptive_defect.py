# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Allocate a shared response space across competing physical channels."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.defect import refine_defect


def propose_block(
    initial: np.ndarray,
    grams: np.ndarray,
    z: np.ndarray,
    selection: np.ndarray,
    *,
    penalty: float,
    width: int,
    tolerance: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a source-orthogonal block and its pivot indices for one channel.

    The first rows of each Gram correspond to the frozen solution, starting
    with the source. Only new columns enter the rank screen. Normalize by
    their regularized action norm before comparing eigenvalues.

    Raises:
        ValueError: Invalid input shapes or numerical thresholds.
    """
    n = len(initial)
    if (
        grams.ndim != 3
        or grams.shape[0] != 3
        or grams.shape[1] != grams.shape[2]
        or len(grams[0]) <= n
        or not 0 < tolerance < 1
        or not np.isfinite(penalty)
        or penalty <= 0
        or z.ndim != 1
        or selection.ndim != 1
        or not np.issubdtype(selection.dtype, np.integer)
        or not selection.size
        or np.any((selection < 0) | (selection >= len(z)))
        or width < 1
    ):
        raise ValueError("Expected a nonempty trial block and valid controls")
    center = (z[selection].real.min() + z[selection].real.max()) / 2
    s, t, k = grams[:, n:, n:]
    metric = k - center * (t + t.T) + (center**2 + penalty**2) * s
    scale = np.sqrt(np.maximum(0, metric.diagonal()))
    scale[scale == 0] = 1
    eigen, q = linalg.eigh(metric / scale[:, None] / scale)
    keep = eigen > tolerance * max(0, eigen[-1])
    independent = q[:, keep] / scale[:, None] / np.sqrt(eigen[keep])
    step = next(
        refine_defect(
            np.pad(initial, ((0, len(s)), (0, 0))),
            np.pad(independent, ((n, 0), (0, 0))),
            grams[0],
            grams[1],
            grams[2],
            z,
            selection,
            penalty=penalty,
            rounds=1,
            width=width,
        ),
        None,
    )
    if step is None:
        return np.empty((len(s), 0)), np.empty(0, dtype=int)
    return step.directions[n:], step.indices


@dataclass
class ReducedDefect:
    """Quadratic change in squared residual for a fixed set of proposed columns."""

    grams: np.ndarray
    rhs: np.ndarray
    baseline: np.ndarray

    @classmethod
    def from_grams(
        cls, initial: np.ndarray, grams: np.ndarray, z: np.ndarray
    ) -> "ReducedDefect":
        """Return the quadratic after contracting the frozen response once."""
        n = len(initial)
        s, t, k = grams
        target = z * initial
        target[0] += 1
        # R = W c - V target. Keep V*W one-sided on every sample.
        a = k[:, :n] @ initial - t.T[:, :n] @ target
        b = t[:, :n] @ initial - s[:, :n] @ target
        baseline = (initial.conj() * a[:n] - target.conj() * b[:n]).sum(0).real
        return cls(grams[:, n:, n:].copy(), z.conj() * b[n:] - a[n:], baseline)

    def normal(self, z: np.ndarray, cols: np.ndarray, penalty: float) -> np.ndarray:
        """Return the reduced Hermitian normal matrices for selected channels."""
        s, t, k = self.grams[:, cols[:, None], cols]
        shift = z[:, None, None]
        return k - shift * t.T - shift.conj() * t + (abs(shift) ** 2 + penalty**2) * s

    def solve(
        self, z: np.ndarray, indices: np.ndarray, cols: np.ndarray, penalty: float
    ) -> np.ndarray:
        """Return the amplitudes using only the specified fitting shifts."""
        rhs = self.rhs[cols][:, indices]
        matrix = self.normal(z[indices], cols, penalty)
        return np.linalg.solve(matrix, rhs.T[..., None])[:, :, 0].T

    def gain(
        self,
        z: np.ndarray,
        indices: np.ndarray,
        cols: np.ndarray,
        amplitudes: np.ndarray,
    ) -> float:
        """Return the equally weighted mean fractional drop in squared defect."""
        rhs = self.rhs[cols][:, indices]
        normal = self.normal(z[indices], cols, 0.0)
        difference = 2 * rhs - (normal @ amplitudes.T[..., None])[:, :, 0].T
        return float(
            np.mean(
                (amplitudes.conj() * difference).sum(0).real / self.baseline[indices]
            )
        )


@dataclass
class ChannelStep:
    """Chosen group, cumulative columns, refitted coefficients and candidate gains."""

    group: int
    columns: np.ndarray
    amplitudes: np.ndarray
    gains: np.ndarray


def select_channels(
    fit: ReducedDefect,
    tuning: list[ReducedDefect],
    z: np.ndarray,
    selection: np.ndarray,
    labels: np.ndarray,
    *,
    penalty: float,
    rounds: int,
) -> Iterator[ChannelStep]:
    """Select a common group per round and refit all accepted complex amplitudes.

    Scores are relative to the frozen solution. A candidate must improve
    every tuning metric compared with the last accepted solution. Rank by
    the smaller improvement if multiple metrics are supplied. Only after
    acceptance are amplitudes computed at the other shifts.

    Yields:
        The accepted group, cumulative solution and scores of all proposals.
        Rows of the score matrix are indexed by contiguous integer labels.
        A previously selected group is marked by a missing score.

    Raises:
        ValueError: Invalid controls, candidate labels or selection data.
    """
    groups = np.unique(labels)
    if (
        not tuning
        or not np.isfinite(penalty)
        or penalty <= 0
        or rounds < 1
        or labels.shape != (len(fit.rhs),)
        or not np.issubdtype(labels.dtype, np.integer)
        or not np.array_equal(groups, np.arange(len(groups)))
        or z.ndim != 1
        or selection.ndim != 1
        or not np.issubdtype(selection.dtype, np.integer)
        or not selection.size
        or np.any((selection < 0) | (selection >= len(z)))
        or np.any(z.imag <= 0)
        or not np.isfinite(z).all()
        or any(
            item.rhs.shape != (len(labels), len(z))
            or item.grams.shape != (3, len(labels), len(labels))
            or item.baseline.shape != z.shape
            or np.any(item.baseline[selection] <= 0)
            or not np.isfinite(item.baseline[selection]).all()
            for item in [fit, *tuning]
        )
    ):
        raise ValueError("Expected aligned blocks, positive defect and valid controls")
    remaining = list(range(len(groups)))
    selected = np.empty(0, dtype=int)
    current = np.zeros(len(tuning))
    for _ in range(min(rounds, len(remaining))):
        gains = np.full((len(groups), len(tuning)), np.nan)
        best = 0.0
        choice = None
        for label in remaining:
            columns = np.r_[selected, np.flatnonzero(labels == label)]
            a = fit.solve(z, selection, columns, penalty)
            gains[label] = [item.gain(z, selection, columns, a) for item in tuning]
            improvement = float(np.min(gains[label] - current))
            if improvement > best:
                best = improvement
                choice = label
        if choice is None:
            return
        remaining.remove(choice)
        selected = np.r_[selected, np.flatnonzero(labels == choice)]
        current = gains[choice]
        yield ChannelStep(
            choice, selected, fit.solve(z, np.arange(len(z)), selected, penalty), gains
        )


def response_checks(
    grams: np.ndarray, c: np.ndarray, z: np.ndarray, lag: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Return a stationary LIT estimate and two sides of the resolvent identity.

    The response to a real source in the first column is given by the
    complex coefficients ``c``. For a real symmetric operator the functional
    :math:`2\Phi^T X-X^T(A-z)X` has zero first variation at the exact
    solution. Its imaginary part divided by the width gives the first
    estimate. The bilinear form uses the transpose without conjugation.

    The remaining outputs are the measured Hermitian overlap at shifts
    separated by ``lag`` steps and its prediction from the source overlaps.
    At zero lag this prediction reduces to the optical estimate.

    Raises:
        ValueError: Invalid grid, width or separation.
    """
    if (
        z.ndim != 1
        or not 0 <= lag < len(z)
        or np.any(z.imag <= 0)
        or c.shape != (len(grams[0]), len(z))
    ):
        raise ValueError("Expected matching response columns and a valid grid lag")
    s, t, _ = grams
    v = s @ c
    optical = v[0]
    stationary = (2 * optical - (c * (t @ c - z * v)).sum(0)).imag / z.imag
    end = len(z) - lag
    overlap = (c[:, :end].conj() * v[:, lag:]).sum(0)
    predicted = (optical[lag:] - optical[:end].conj()) / (z[lag:] - z[:end].conj())
    return stationary, overlap, predicted


def constrained_response(
    defect: ReducedDefect,
    z: np.ndarray,
    columns: np.ndarray,
    penalty: float,
    overlaps: np.ndarray,
) -> np.ndarray:
    """Return the optimal correction orthogonal to several measured responses.

    Each row of constraints holds the overlaps of the new directions with
    a parent response on one integration pool. The complex correction is
    orthogonal to the parent in each of these metrics. The first variation
    of the measured norm vanishes on every pool. Dependent constraints are
    removed by a relative singular value test on their small Schur matrix.

    Args:
        defect: Reduced equations on the pooled training data.
        z: Complex shifts.
        columns: Independent correction directions to retain.
        penalty: Norm penalty in energy units.
        overlaps: Arrays of shape (pools, directions, frequencies) containing
            the sampled inner products of each direction with the response.

    Raises:
        ValueError: Invalid constraint or penalty.
    """
    if (
        overlaps.ndim != 3
        or overlaps.shape[1:] != defect.rhs.shape
        or not len(overlaps)
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Expected aligned constraints and a positive penalty")
    cross = overlaps[:, columns, :].transpose(2, 1, 0)
    cross = cross / np.maximum(
        linalg.norm(cross, axis=1, keepdims=True), np.finfo(float).tiny
    )
    system = defect.normal(z, columns, penalty)
    rhs = np.concatenate((defect.rhs[columns].T[..., None], cross), axis=2)
    solutions = np.linalg.solve(system, rhs)
    free, d = solutions[:, :, :1], solutions[:, :, 1:]
    left = cross.conj().swapaxes(1, 2)
    gram = left @ d
    multipliers = np.linalg.pinv(gram, rcond=1e-11, hermitian=True) @ (left @ free)
    return (free - d @ multipliers)[:, :, 0].T
