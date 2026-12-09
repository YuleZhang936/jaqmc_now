# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fit shared inner functions with exact linear constraints on the outer traces."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.interpolate import CubicSpline

from jaqmc_contrib_lit.channels import ChannelRows, Channels
from jaqmc_contrib_lit.quadrature import configurations, coulomb


@dataclass
class Pool:
    """Thin QR of the inner fields and uncompressed exterior validation rows."""

    inner: np.ndarray
    geometry: ChannelRows
    potential: np.ndarray
    sources: np.ndarray
    ground_ess: float
    digest: str


def make_pool(
    ch: Channels,
    energy: float,
    axis: tuple[int, ...],
    power: int,
    seed: int,
    diffuse: float,
    batch: int,
    fields: Callable,
    ground: Callable,
) -> Pool:
    """Evaluate the ground and all shared functions once on a Sobol scramble.

    Returns:
        The shared inner QR and exterior fields for one independent scramble.

    Raises:
        ValueError: The sample contains no interior configurations.
        FloatingPointError: An exterior ground amplitude is nonfinite.
    """
    mol = ch.ion.molecule
    x, w = configurations(
        mol.atom_coords(), mol.atom_charges(), mol.nelectron + 1, power, seed, diffuse
    )
    r = np.linalg.norm(x - ch.ion.origin, axis=-1)
    inside = (r < ch.cfg.radius).all(1)
    v = coulomb(x, mol.atom_coords(), mol.atom_charges()) - energy
    dip = (x - ch.ion.origin).sum(1)[:, axis]
    ground_weight = np.empty(len(x))
    factor = None
    pending = []
    pending_size = 0
    interior = np.flatnonzero(inside)
    for start in range(0, len(interior), batch):
        ix = interior[start : start + batch]
        # Equal batch shapes share the same compiled Cartesian Laplacian.
        padded = np.pad(ix, (0, batch - len(ix)), mode="edge")
        g, net, lap = (np.asarray(t)[: len(ix)] for t in fields(x[padded], w[padded]))
        ground_weight[ix] = g**2
        net = net.reshape(len(ix), -1)
        lap = lap.reshape(net.shape)
        y, k = ch.inner(ch.geometry(x[ix], w[ix]), v[ix])
        y = np.column_stack((net, y))
        k = np.column_stack((v[ix, None] * net - 0.5 * lap, k))
        rows = np.column_stack((k, y, g[:, None] * dip[ix], g))
        pending.append(rows)
        pending_size += len(ix)
        if pending_size >= max(1024, 2 * rows.shape[1]) or start + batch >= len(
            interior
        ):
            stacked = np.vstack(pending if factor is None else [factor, *pending])
            factor = linalg.qr(stacked, mode="r", check_finite=True)[0][
                : stacked.shape[1]
            ]
            pending = []
            pending_size = 0
    if factor is None:
        raise ValueError("No interior configurations; increase quadrature size")
    exterior = np.flatnonzero(~inside)
    values, laps, source = [], [], []
    for start in range(0, len(exterior), batch):
        ix = exterior[start : start + batch]
        geo = ch.geometry(x[ix], w[ix])
        values.append(geo.value)
        laps.append(geo.lap)
        padded = np.pad(ix, (0, batch - len(ix)), mode="edge")
        g = np.asarray(ground(x[padded], w[padded]))[: len(ix)]
        if not np.isfinite(g).all():
            j = ix[np.flatnonzero(~np.isfinite(g))[0]]
            raise FloatingPointError(
                f"Nonfinite exterior NQS amplitude at {x[j]}, log weight {w[j]}"
            )
        ground_weight[ix] = g**2
        source.append(np.column_stack((g[:, None] * dip[ix], g)))
    shape = (0, x.shape[1], ch.n)
    geo = ChannelRows(
        r[exterior],
        np.concatenate(values) if values else np.empty(shape),
        np.concatenate(laps) if laps else np.empty(shape),
    )
    return Pool(
        factor,
        geo,
        v[exterior],
        np.vstack(source) if source else np.empty((0, len(axis) + 1)),
        float(ground_weight.sum() ** 2 / (ground_weight @ ground_weight)),
        hashlib.sha256(x.tobytes()).hexdigest(),
    )


def fit(
    pool: Pool,
    ch: Channels,
    outer: CubicSpline,
    z: complex,
    center: np.ndarray,
    rcond: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit all driven axes. Value, slope and curvature share one boundary amplitude.

    Returns:
        Full interior coefficients and outgoing boundary amplitudes for each axis.

    Raises:
        ValueError: The training system has fewer equations than coefficients.
    """
    na = len(center)
    k, y = np.hsplit(pool.inner[:, : -na - 1], 2)
    s = pool.inner[:, -na - 1 : -1] - pool.inner[:, [-1]] * center
    a = k - z * y
    n = ch.n
    trace = np.stack([outer(ch.cfg.radius, nu=i) for i in range(3)], axis=1).reshape(
        3 * n, n
    )
    reduced = np.column_stack((a[:, : -3 * n], a[:, -3 * n :] @ trace))
    ext, h_ext = ch.exterior(pool.geometry, pool.potential, outer, None)
    drive = pool.sources[:, :-1] - pool.sources[:, [-1]] * center
    if len(ext):
        exterior = np.column_stack((h_ext - z * ext, drive))
        extra = linalg.qr(exterior, mode="r")[0][: n + na]
        reduced = np.vstack(
            (reduced, np.pad(extra[:, :n], ((0, 0), (reduced.shape[1] - n, 0))))
        )
        s = np.vstack((s, extra[:, n:]))
    if reduced.shape[0] < reduced.shape[1]:
        raise ValueError(
            "Underdetermined inner fit; increase train_power or decrease basis size"
        )
    norms = np.linalg.norm(reduced, axis=0)
    safe = np.where(norms > 0, norms, 1.0)
    c = (
        linalg.lstsq(reduced / safe, s, cond=rcond, lapack_driver="gelsd")[0]
        / safe[:, None]
    )
    return np.vstack((c[:-n], trace @ c[-n:])), c[-n:]


def statistics(
    pool: Pool,
    ch: Channels,
    outer: CubicSpline,
    z: complex,
    center: np.ndarray,
    coeff: np.ndarray,
    boundary: np.ndarray,
) -> np.ndarray:
    """Integrate full-space residuals and stationary spectral estimates.

    Returns:
        Sums for ground and source norms, defect, LIT and exterior diagnostics.

    Raises:
        FloatingPointError: The response, action or source has a nonfinite value.
    """
    na = len(center)
    k, y = np.hsplit(pool.inner[:, : -na - 1], 2)
    psi = y @ coeff
    act = k @ coeff - z * psi
    exterior, exterior_h = ch.exterior(pool.geometry, pool.potential, outer, boundary)
    exterior_act = exterior_h - z * exterior
    sources = np.vstack((pool.inner[:, -na - 1 :], pool.sources))
    g = sources[:, [-1]]
    s = sources[:, :-1] - g * center
    psi = np.vstack((psi, exterior))
    act = np.vstack((act, exterior_act))
    for label, field in (("response", psi), ("action", act), ("source", s)):
        if not np.isfinite(field).all():
            i = int(np.where(~np.isfinite(field))[0][0])
            raise FloatingPointError(
                f"Nonfinite {label} at row {i}; inner rows {len(y)}, frequency {z}"
            )
    r2 = abs(act - s) ** 2
    return np.array(
        [
            np.broadcast_to((g * g).sum(), (na,)),
            (s * s).sum(0),
            r2.sum(0),
            (2 * s * psi - psi * act).imag.sum(0) / z.imag,
            (abs(psi) ** 2).sum(0),
            r2[len(y) :].sum(0),
            (s[len(y) :] ** 2).sum(0),
        ]
    )


def source_center(pool: Pool, ch: Channels) -> np.ndarray:
    """Use inversion symmetry when present; otherwise center with training data.

    Returns:
        Centered-coordinate dipole means for the requested axes.
    """
    mol = ch.ion.molecule
    atoms = mol.atom_coords() - ch.ion.origin
    charges = mol.atom_charges()
    centrosymmetric = all(
        np.any((charges == q) & (np.linalg.norm(atoms + pos, axis=1) < 1e-10))
        for q, pos in zip(charges, atoms, strict=True)
    )
    na = pool.sources.shape[1] - 1
    if centrosymmetric:
        return np.zeros(na)
    fields = np.vstack((pool.inner[:, -na - 1 :], pool.sources))
    g = fields[:, -1]
    return g @ fields[:, :-1] / (g @ g)
