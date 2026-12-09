# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Coupled single-ionization exterior and its inner spline continuation."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.special import roots_legendre, sph_harm_y

from jaqmc_contrib_lit.config import ChannelConfig
from jaqmc_contrib_lit.ion import Ion


def harmonics(vectors: np.ndarray, lmax: int) -> np.ndarray:
    """Orthonormal real spherical harmonics ordered by (l, m).

    Returns:
        Harmonic values with a final axis of size (lmax + 1) squared.
    """
    theta = np.arccos(np.clip(vectors[..., 2], -1, 1))
    phi = np.arctan2(vectors[..., 1], vectors[..., 0])
    cols = []
    for ell in range(lmax + 1):
        for m in range(-ell, ell + 1):
            y = sph_harm_y(ell, abs(m), theta, phi)
            cols.append(
                y.real
                if m == 0
                else np.sqrt(2) * (-1.0) ** m * (y.imag if m < 0 else y.real)
            )
    return np.stack(cols, axis=-1)


@dataclass
class ChannelRows:
    """Angular/ionic factors divided by r and importance sampling amplitude."""

    r: np.ndarray
    value: np.ndarray
    lap: np.ndarray


class Channels:
    """Tensor product of ionic roots and outgoing spherical harmonics."""

    def __init__(self, ion: Ion, cfg: ChannelConfig):
        self.ion = ion
        self.cfg = cfg
        ell = np.repeat(np.arange(cfg.lmax + 1), 2 * np.arange(cfg.lmax + 1) + 1)
        self.ell = np.tile(ell, len(ion.energies))
        self.thresholds = np.repeat(ion.energies, len(ell))
        self.n = len(self.ell)
        z, wz = roots_legendre(cfg.lmax + 3)
        phi = np.arange(4 * cfg.lmax + 8) * 2 * np.pi / (4 * cfg.lmax + 8)
        z, p = np.broadcast_arrays(z[:, None], phi)
        sin = np.sqrt(1 - z * z)
        dirs = np.stack((sin * np.cos(p), sin * np.sin(p), z), axis=-1).reshape(-1, 3)
        w = np.repeat(wz * 2 * np.pi / len(phi), len(phi))
        y = harmonics(dirs, cfg.lmax)
        dip = np.einsum("ijd,td->ijt", ion.dipole, dirs)
        quad = (
            3 * np.einsum("ijab,ta,tb->ijt", ion.second_moment, dirs, dirs)
            - np.trace(ion.second_moment, axis1=2, axis2=3)[:, :, None]
        ) / 2
        self.moments = [
            np.einsum("ta,tb,ijt,t->iajb", y, y, m, w, optimize=True).reshape(
                self.n, self.n
            )
            for m in (dip, quad)
        ]
        bp = np.linspace(
            0, cfg.radius, max(2, int(np.ceil(cfg.radius / cfg.inner_step)) + 1)
        )
        knots = np.r_[[0.0] * 5, bp, [cfg.radius] * 5]
        eye = np.eye(len(knots) - 6)
        tail = BSpline(knots, eye[:, -3:], 5)
        jets = np.array([tail(cfg.radius, nu=i) for i in range(3)])
        self.trace = BSpline(knots, tail.c @ np.linalg.inv(jets), 5)
        self.radial = [BSpline(knots, eye[:, order + 1 : -3], 5) for order in self.ell]

    def geometry(self, x: np.ndarray, weight: np.ndarray) -> ChannelRows:
        """Construct antisymmetric channels by summing electron-removal cofactors.

        Returns:
            Weighted angular-ionic factors and their ionic Laplacians.
        """
        rel = x - self.ion.origin
        r = np.linalg.norm(rel, axis=-1)
        ang = (
            harmonics(rel / r[:, :, None], self.cfg.lmax)
            * (np.exp(weight)[:, None] / r)[:, :, None]
        )
        core, lap = self.ion.cofactors(x)
        shape = (len(x), x.shape[1], self.n)
        return ChannelRows(
            r,
            (core[:, :, :, None] * ang[:, :, None, :]).reshape(shape),
            (lap[:, :, :, None] * ang[:, :, None, :]).reshape(shape),
        )

    def inner(
        self, rows: ChannelRows, potential: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply the physical many-body Hamiltonian to all inner radial functions.

        Returns:
            Trial values and Hamiltonian images, with endpoint traces last.
        """
        r = rows.r
        values, actions, traces, trace_actions = [], [], [], []
        for idx, radial in enumerate(self.radial):
            u = np.concatenate((radial(r), self.trace(r)), axis=-1)
            dd = np.concatenate((radial(r, nu=2), self.trace(r, nu=2)), axis=-1)
            core = rows.value[:, :, idx, None]
            y = (core * u).sum(1)
            k = potential[:, None] * y - 0.5 * (
                rows.lap[:, :, idx, None] * u
                + core
                * (dd - self.ell[idx] * (self.ell[idx] + 1) * u / r[:, :, None] ** 2)
            ).sum(1)
            values.append(y[:, :-3])
            actions.append(k[:, :-3])
            traces.append(y[:, -3:])
            trace_actions.append(k[:, -3:])
        return np.column_stack(values + traces), np.column_stack(
            actions + trace_actions
        )

    def propagate(self, energy: complex) -> CubicSpline:
        """Propagate independent boundary amplitudes at complex energy.

        Returns:
            A spline mapping boundary amplitudes to radial channel solutions.
        """
        h = self.cfg.outer_step
        decay = np.sqrt(2 * (energy - self.thresholds)).imag.min()
        steps = int(np.ceil(max(32.0, 18 / decay) / h))
        r = self.cfg.radius + h * np.arange(steps + 1)
        identity = np.eye(self.n)
        edge = np.broadcast_to(identity, (len(r), self.n, self.n)).astype(complex)
        diag = np.arange(self.n)
        scale = h * h / 6
        edge[:, diag, diag] -= scale * (
            self.thresholds
            - energy
            - self.ion.molecule.charge / r[:, None]
            + self.ell * (self.ell + 1) / (2 * r[:, None] ** 2)
        )
        for power, m in enumerate(self.moments, 2):
            edge -= scale * m / r[:, None, None] ** power
        # Eliminate the next radial block using u[i+1] = T[i+1] u[i].
        # The far wall starts with T[-1] = 0. Only channel-sized systems
        # are factorized, including when open channels need a long radial box.
        radial = np.empty_like(edge)
        radial[-1] = 0
        for i in range(steps - 1, 0, -1):
            pivot = 12 * identity - 10 * edge[i] - edge[i + 1] @ radial[i + 1]
            radial[i] = np.linalg.solve(pivot, edge[i - 1])
        del edge
        radial[0] = identity
        for i in range(1, steps):
            radial[i] = radial[i] @ radial[i - 1]
        return CubicSpline(r, radial, extrapolate=False)

    def exterior(
        self,
        rows: ChannelRows,
        potential: np.ndarray,
        outer: CubicSpline,
        amplitudes: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the matched exterior response and its physical action.

        Returns:
            Response values and Hamiltonian images for each supplied amplitude.
        """
        spline = (
            outer
            if amplitudes is None
            else CubicSpline.construct_fast(
                outer.c @ amplitudes, outer.x, extrapolate=False
            )
        )
        walkers, electrons = np.where((rows.r >= outer.x[0]) & (rows.r <= outer.x[-1]))
        shape = (len(rows.r), self.n if amplitudes is None else amplitudes.shape[1])
        y = np.zeros(shape, complex)
        lap = np.zeros(shape, complex)
        # Keep intermediates bounded for multi-channel fits.
        for start in range(0, len(walkers), 256):
            i, j = walkers[start : start + 256], electrons[start : start + 256]
            radius = rows.r[i, j]
            core = rows.value[i, j]
            u = spline(radius)
            dd = (
                spline(radius, 2)
                - (self.ell * (self.ell + 1) / radius[:, None] ** 2)[:, :, None] * u
            )
            # Extend by zero with two continuous derivatives across the far wall.
            width = 0.1 * (outer.x[-1] - outer.x[0])
            tail = radius > outer.x[-1] - width
            if np.any(tail):
                t = ((outer.x[-1] - radius[tail]) / width)[:, None, None]
                window = t**3 * (10 + t * (-15 + 6 * t))
                slope = -30 * t**2 * (1 - t) ** 2 / width
                curvature = 60 * t * (1 - t) * (1 - 2 * t) / width**2
                dd[tail] = (
                    dd[tail] * window
                    + 2 * slope * spline(radius[tail], 1)
                    + curvature * u[tail]
                )
                u[tail] *= window
            np.add.at(y, i, np.einsum("bc,bck->bk", core, u))
            np.add.at(
                lap,
                i,
                np.einsum("bc,bck->bk", core, dd)
                + np.einsum("bc,bck->bk", rows.lap[i, j], u),
            )
        return y, potential[:, None] * y - 0.5 * lap
