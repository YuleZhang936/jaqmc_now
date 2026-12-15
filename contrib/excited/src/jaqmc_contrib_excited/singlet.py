# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Spin-singlet S and P readouts of a shared two-electron random-feature network.

The hidden activations are tanh units gated by exponential envelopes. Damped
Fourier features supply extra radial nodes. Only real readout weights are
optimized. The scalar output and the polar vector are symmetrized explicitly.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.polynomial.legendre import leggauss

from jaqmc_contrib_excited.subspace import diagonalize, interior


def quadrature(charge: float, order: int) -> np.ndarray:
    """Integrate the exchange wedge r >= s using perimetric coordinates.

    Returns:
        Rows of r, s, interelectronic distance and volume weight. The common
        factor for orientation and the second exchange wedge cancels.

    Raises:
        ValueError: Charge or quadrature order is out of range.
    """
    if order < 2 or charge <= 1:
        raise ValueError("Bound Rydberg quadrature needs charge > 1 and order >= 2")
    t, h = leggauss(order)
    extent = 32 / charge
    small = extent * ((1 + t) / 2) ** 2
    weight = h * extent * (1 + t) / 2
    edges = np.array([0, 2, 8, 32, 128, 320, 640]) * 2 / charge
    lengths = []
    weights = []
    for i, (a, b) in enumerate(pairwise(edges)):
        t, h = leggauss(order * (1 + i // 2))
        lengths.extend((a + b) / 2 + (b - a) / 2 * t)
        weights.extend((b - a) / 2 * h)
    d, y, w = [f.ravel() for f in np.meshgrid(lengths, small, small, indexing="ij")]
    v, vy, vw = [f.ravel() for f in np.meshgrid(weights, weight, weight, indexing="ij")]
    r, s, u = d + y + w, y + w, d + 2 * y
    return np.column_stack((r, s, u, v * vy * vw * r * s * u))


@dataclass(frozen=True)
class Hidden:
    """Frozen feature parameters shared across all states."""

    charge: float
    decay: np.ndarray
    kernel: np.ndarray
    bias: np.ndarray
    frequency: np.ndarray

    @classmethod
    def initialize(
        cls, charge: float, width: int, seed: int, radial: int = 20
    ) -> "Hidden":
        """Generate hidden weights before any energy or intensity is measured.

        Returns:
            Random gated units and fixed radial frequencies.
        """
        rng = np.random.default_rng(seed)
        decay = (
            np.stack((rng.uniform(0.22, 0.94, width), rng.uniform(0.57, 1.25, width)))
            * charge
        )
        kernel = rng.normal(size=(3, width)) * rng.uniform(0.05, 0.55, width)
        bias = rng.normal(size=width)
        return cls(
            charge, decay, kernel, bias, np.linspace(0.005, 0.17, radial) * charge
        )

    def fields(
        self, r: np.ndarray, s: np.ndarray, u: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        """Evaluate one electron ordering before singlet symmetrization.

        Returns:
            Scalar S and HS, radial P coefficient, two vector coefficients
            of HP, and orientation-averaged total z derivative of the z state.
        """
        z = self.charge
        a, b = self.decay
        h, j, k = self.kernel
        dot = (r * r + s * s - u * u) / 2
        g = np.tanh(r * h + s * j + u * k + self.bias)
        envelope = np.exp(-a * r - b * s)
        t = envelope * (1 - g * g)
        f = envelope * g
        fr = h * t - a * f
        fs = j * t - b * f
        fu = k * t
        cr = (r * r - dot) / (r * u)
        cs = (s * s - dot) / (s * u)
        # Half the Laplacian before adding the first radial derivatives.
        second = (
            (a * a + b * b) / 2 * f
            - (a * h + b * j + cr * a * k + cs * b * k) * t
            - (h * h + j * j + 2 * k * k + 2 * cr * h * k + 2 * cs * j * k) * g * t
        )
        hf = (-z / r - z / s + 1 / u) * f - second - fr / r - fs / s - 2 * fu / u
        rate = 0.035 * z + (0.2 + 1j) * self.frequency
        p = np.exp(-r * rate - z * s)
        hp = ((rate - z) / r + 1 / u - (rate**2 + z * z) / 2) * p

        def pack(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            return np.column_stack((x, y.real, y.imag))

        gradient = pack(
            f + (r * fr + dot / s * fs) / 3, p * (1 - (r * rate + dot / s * z) / 3)
        )
        # H(x F) = x HF - grad_x F. The exchange term gives the other vector.
        return (
            f,
            hf,
            pack(f, p),
            pack(hf - fr / r - fu / u, hp + rate * p / r),
            pack(fu / u, 0 * p),
            gradient,
        )


@dataclass(frozen=True)
class Integrals:
    """S and P overlaps, Hamiltonians, transitions and full action norms."""

    sg: np.ndarray
    hg: np.ndarray
    sp: np.ndarray
    hp: np.ndarray
    dipole: np.ndarray
    derivative: np.ndarray
    norm_g: np.ndarray
    norm_p: np.ndarray


def integrate(
    hidden: Hidden,
    order: int,
    readout: tuple[np.ndarray, np.ndarray] | None = None,
    *,
    ground_model: Hidden | None = None,
) -> Integrals:
    """Contract all hidden units in training or only the fixed outputs in validation.

    Returns:
        Real-space integrals from the selected quadrature order.
    """
    grid = quadrature(hidden.charge, order)
    total: list[np.ndarray] = []
    for start in range(0, len(grid), 1024):
        r, s, u, weight = grid[start : start + 1024].T[:, :, None]
        dot = (r * r + s * s - u * u) / 2
        f, h, v, a, b, d = hidden.fields(r, s, u)
        g, j, w, c, e, q = hidden.fields(s, r, u)
        if ground_model is not None:
            f, h = ground_model.fields(r, s, u)[:2]
            g, j = ground_model.fields(s, r, u)[:2]
        ground, hg, x, y, deriv = f + g, h + j, a + e, b + c, d + q
        if readout is not None:
            cg, cp = readout
            ground, hg = ground @ cg, hg @ cg
            v, w, x, y, deriv = (arr @ cp for arr in (v, w, x, y, deriv))
        # Average P_z products over orientations with <x_z y_z> = x.y/3.
        left = weight / 3 * (r * r * v + dot * w)
        right = weight / 3 * (s * s * w + dot * v)
        bra = weight * ground
        block = [
            bra.T @ ground,
            bra.T @ hg,
            left.T @ v + right.T @ w,
            left.T @ x + right.T @ y,
            ground.T @ (left + right),
            bra.T @ deriv,
            (weight * hg).T @ hg,
            (weight / 3 * (r * r * x + dot * y)).T @ x
            + (weight / 3 * (s * s * y + dot * x)).T @ y,
        ]
        if not total:
            total = block
        else:
            for lhs, rhs in zip(total, block, strict=True):
                np.add(lhs, rhs, out=lhs)
    return Integrals(*total)


@dataclass(frozen=True)
class BoundStates:
    """Independent grid results for a scalar ground state and one P block."""

    ground: float
    ground_residual: float
    gaps: np.ndarray
    residuals: np.ndarray
    length: np.ndarray
    velocity: np.ndarray
    orthogonality_error: float
    drift: float


def validate(
    data: Integrals, train_ground: float, train_energies: np.ndarray
) -> BoundStates:
    """Compute both gauges summed over the three magnetic substates.

    Returns:
        Normalized measurements and maximum absolute energy drift in Ha.

    Raises:
        ValueError: Invalid gaps or inconsistent moments.
    """
    sg = data.sg.item()
    sp = np.diag(data.sp)
    ground = data.hg.item() / sg
    e = np.diag(data.hp) / sp
    gaps = e - ground
    variance = np.append(
        data.norm_g.item() / sg - ground**2, np.diag(data.norm_p) / sp - e**2
    )
    if (
        np.any(gaps <= 0)
        or np.min(variance) < -1e-10
        or not np.isfinite(variance).all()
    ):
        raise ValueError("Unphysical validation integrals")
    residuals = np.sqrt(np.maximum(variance, 0))
    metric = data.sp / np.sqrt(np.outer(sp, sp))
    return BoundStates(
        ground,
        residuals[0],
        gaps,
        residuals[1:],
        2 * gaps * data.dipole[0] ** 2 / (sg * sp),
        2 * data.derivative[0] ** 2 / (gaps * sg * sp),
        float(np.max(np.abs(metric - np.eye(len(e))))),
        float(max(abs(ground - train_ground), np.max(abs(e - train_energies)))),
    )


def solve(
    hidden: Hidden,
    shift: float,
    count: int,
    *,
    seed: int,
    order: int,
    validation_order: int,
    cutoff: float = 1e-9,
) -> tuple[BoundStates, np.ndarray, np.ndarray]:
    """Train only the readouts and recompute observables on a finer grid.

    Returns:
        Validation measurements and the ground and excited readout weights.

    Raises:
        ValueError: The requested validation grid is too coarse.
    """
    if validation_order <= order:
        raise ValueError("Validation requires a finer grid")
    train = integrate(hidden, order)
    ground = diagonalize(train.sg, train.hg, cutoff, lowest=1)
    states = interior(train.sp, train.hp, shift, count, seed=seed, cutoff=cutoff)
    readout = (ground.vectors, states.vectors)
    validation = integrate(hidden, validation_order, readout)
    return validate(validation, ground.energies[0], states.energies), *readout
