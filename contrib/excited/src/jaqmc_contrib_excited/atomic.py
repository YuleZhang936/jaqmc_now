# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Deterministic two-electron singlet control with correlated exponential features.

Use the scalar 1 and vector z1 as prefactors, then add their particle-exchanged
partners. The common orientation volume and exchange normalization cancel from
all observables. This integration rule is specific to two-electron atoms.
"""

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
from numpy.polynomial.laguerre import laggauss
from scipy.stats import qmc

from jaqmc_contrib_excited.subspace import Ritz, diagonalize


def kernels(
    bra: np.ndarray, ket: np.ndarray, charge: float, channel: Literal["S", "P", "SP"]
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate overlap and H, or the z dipole and total z derivative.

    Each row contains the three rates for r1, r2 and r12. The contraction is
    bilinear. Complex conjugate pairs are combined into real functions outside
    this kernel. Perimetric coordinates r=x+w, s=y+w, u=x+y remove the triangle
    constraint. The volume factor r*s*u cancels the Coulomb denominators,
    leaving polynomials of degree at most five after angular averaging.

    Returns:
        A pair of operator matrices for the specified channel.

    Raises:
        ValueError: Unknown channel or non-integrable exponential pair.
    """
    if channel not in ("S", "P", "SP"):
        raise ValueError("Unknown symmetry channel")
    a, b, c = ket.T[:, None, :]
    nodes, weights = laggauss(3)
    overlap = np.zeros((len(bra), len(ket)), dtype=np.result_type(bra, ket, float))
    action = np.zeros_like(overlap)
    for swap in (False, True):
        i, j, k = bra.T[:, :, None]
        if swap:
            i, j = j, i
        px = 1 / (a + i + c + k)
        py = 1 / (b + j + c + k)
        pw = 1 / (a + i + b + j)
        if any(np.any(rate.real <= 0) for rate in (px, py, pw)):
            raise ValueError("Non-integrable exponential")
        for ix, iy, iw in product(range(3), repeat=3):
            x, y, w = nodes[ix] * px, nodes[iy] * py, nodes[iw] * pw
            r, s, u = x + w, y + w, x + y
            dot = (r * r + s * s - u * u) / 2
            weight = weights[ix] * weights[iy] * weights[iw] * px * py * pw * r * s * u
            if channel == "SP":
                overlap += weight * (r * r + dot) / 3
                action += weight * (1 - (a * r + b * dot / s) / 3)
                continue
            local = (
                -(a * a + b * b) / 2
                - c * c
                + (a - charge) / r
                + (b - charge) / s
                + (2 * c + 1) / u
                - a * c * (r * r - dot) / (r * u)
                - b * c * (s * s - dot) / (s * u)
            )
            if channel == "S":
                overlap += weight
                action += weight * local
            else:
                d, e = (dot, s * s) if swap else (r * r, dot)
                overlap += weight * d / 3
                action += weight * (d * (local + a / r) + c * (d - e) / u) / 3
    return overlap, action


def features(charge: float, power: int, seed: int) -> np.ndarray:
    """Generate square-integrable correlated exponential features without labels.

    Returns:
        One triple of exponential rates per feature.
    """
    points = qmc.Sobol(3, seed=seed).random_base2(power)
    outer = charge * 0.08 * 60 ** points[:, 0]
    inner = charge * 0.3 * 8 ** points[:, 1]
    pair = charge * (-0.48 + 1.5 * points[:, 2])
    return np.column_stack(
        (np.maximum(outer - pair, outer / 3), np.maximum(inner - pair, inner / 3), pair)
    )


@dataclass(frozen=True)
class AtomicSpace:
    """Singlet S and P matrices with the two gauge operators between them."""

    ground: Ritz
    overlap: np.ndarray
    hamiltonian: np.ndarray
    dipole: np.ndarray
    derivative: np.ndarray

    def transitions(self, states: Ritz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return gaps and both oscillator strengths summed over the P multiplet."""
        ground = self.ground.vectors[:, 0]
        gaps = states.energies - self.ground.energies[0]
        length = ground @ self.dipole @ states.vectors
        velocity = ground @ self.derivative @ states.vectors
        return gaps, 2 * gaps * length**2, 2 * velocity**2 / gaps


def atomic_space(
    charge: float, power: int, seed: int, cutoff: float = 1e-11
) -> AtomicSpace:
    """Assemble the two-electron control with extra damped radial sinusoids.

    Returns:
        An independently integrated reference space with a solved ground state.

    Raises:
        ValueError: The residual charge is nonpositive.
    """
    if not charge > 1:
        raise ValueError(
            "The bound Rydberg control requires a positive residual charge"
        )
    core = features(charge, power, seed)
    sg, hg = kernels(core, core, charge, "S")
    ground = diagonalize(sg, hg, cutoff, lowest=1)
    frequencies = charge * np.linspace(0.005, 0.17, 20)
    radial = np.zeros((len(frequencies), 3), complex)
    radial[:, 0] = 0.035 * charge + (0.2 + 1j) * frequencies
    radial[:, 1] = charge
    # Contract the real bank separately so its large pair block stays real.
    s, h = kernels(core, core, charge, "P")
    sd, hd = kernels(core, radial, charge, "P")
    sc, hc = kernels(radial, radial, charge, "P")
    sm, hm = kernels(radial.conj(), radial, charge, "P")

    def combine(
        real: np.ndarray, cross: np.ndarray, direct: np.ndarray, mixed: np.ndarray
    ) -> np.ndarray:
        top = np.column_stack((cross.real, cross.imag))
        tail = (
            np.block(
                [
                    [(mixed + direct).real, (mixed + direct).imag],
                    [(direct - mixed).imag, (mixed - direct).real],
                ]
            )
            / 2
        )
        return np.block([[real, top], [top.T, tail]])

    d, v = kernels(core, core, charge, "SP")
    dr, vr = kernels(core, radial, charge, "SP")
    return AtomicSpace(
        ground,
        combine(s, sd, sc, sm),
        combine(h, hd, hc, hm),
        np.column_stack((d, dr.real, dr.imag)),
        np.column_stack((v, vr.real, vr.imag)),
    )
