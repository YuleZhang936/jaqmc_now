# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frozen-space least-squares controls for the frequency Galerkin experiment."""

from pathlib import Path

import numpy as np
from scipy import linalg
from upath import UPath

from jaqmc_contrib_lit.frequency import projected_space
from jaqmc_contrib_lit.frequency_run import field_moments
from jaqmc_contrib_lit.workflow import _write_archive


def fixed_pole_fit(
    v: np.ndarray,
    w: np.ndarray,
    z: np.ndarray,
    weights: np.ndarray,
    poles: np.ndarray,
    gamma: np.ndarray,
    output: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Refit real residues at fixed poles using all training nodes simultaneously.

    Whiten the real-frequency feature span and the spatial action before solving
    the real least-squares problem. Retain the previous residues in frequency
    directions below numerical resolution.

    Returns:
        Coefficients on the output grid and resolved real frequency rank.
    """
    ns = gamma.shape[-1]
    source = v[:, :ns]
    identity = np.eye(v.shape[1], ns)

    def features(nodes: np.ndarray) -> np.ndarray:
        return poles / (nodes[:, None] * (poles - nodes[:, None]))

    def initial(nodes: np.ndarray, f: np.ndarray) -> np.ndarray:
        return np.einsum("qk,jka->qja", f, gamma) - identity / nodes[:, None, None]

    raw = features(z)
    root = np.sqrt(weights)
    weighted = root[:, None] * raw
    _, s, vh = linalg.svd(
        np.vstack((weighted.real, weighted.imag)), full_matrices=False
    )
    keep = s > s[0] * 1e-11
    if not keep.any():
        return initial(output, features(output)), 0
    transform = vh[keep].T / s[keep]
    f = weighted @ transform
    pivot = z.real.mean()
    delta = z - pivot
    w0 = w - pivot * v
    _, sw, vw = linalg.svd(np.vstack((w0, np.max(abs(delta)) * v)), full_matrices=False)
    keep_w = sw > sw[0] * max(v.shape) * np.finfo(float).eps
    spatial = vw[keep_w].T / sw[keep_w]
    a, b = w0 @ spatial, v @ spatial
    h = f * delta[:, None]
    cross = np.kron((f.conj().T @ h).real, a.T @ b)
    gram = (
        np.kron((f.conj().T @ f).real, a.T @ a)
        + np.kron((h.conj().T @ h).real, b.T @ b)
        - cross
        - cross.T
    )
    c0 = initial(z, raw)
    residual = (source - (w @ c0 - z[:, None, None] * (v @ c0))) * root[:, None, None]
    rhs = (
        np.einsum("qk,rm,qra->kma", f.conj(), a, residual, optimize=True)
        - np.einsum("qk,rm,qra->kma", h.conj(), b, residual, optimize=True)
    ).real
    rhs_matrix = rhs.reshape(-1, ns)
    try:
        solution = linalg.solve(gram, rhs_matrix, assume_a="pos")
    except linalg.LinAlgError:
        # Degenerate action directions leave the least-squares minimizer nonunique.
        solution = linalg.lstsq(gram, rhs_matrix, lapack_driver="gelsd")[0]
    solution = solution.reshape(rhs.shape)
    out = features(output)
    correction = np.einsum(
        "qk,kma,jm->qja", out @ transform, solution, spatial, optimize=True
    )
    return initial(output, out) + correction, int(keep.sum())


def minimum_residual(
    v: np.ndarray, w: np.ndarray, z: np.ndarray, ns: int
) -> np.ndarray:
    """Return unrestricted complex coefficients for each sampled strong residual."""
    return np.stack(
        [linalg.lstsq(w - zz * v, v[:, :ns], lapack_driver="gelsd")[0] for zz in z]
    )


def compare(directory: Path) -> None:
    """Fit each replicate and evaluate all four methods on shared blind groups."""
    with np.load(directory / "fields.npz") as raw:
        data = dict(raw)
    z, train, weights = data["z"], data["train_z"], data["weight"]
    ns, n = len(data["axes"]), data["gamma"].shape[0]
    # Train and output grids need not share nodes for arbitrary response bands.
    nodes = np.r_[train, z]
    p, gamma = data["poles"], data["gamma"]
    radial = p / (nodes[:, None] * (p - nodes[:, None]))
    initial = (
        np.einsum("qk,jka->qja", radial, gamma) - np.eye(n, ns) / nodes[:, None, None]
    )
    shape = data["fit"].shape[:2]
    head = (*shape, len(data["blind"]))
    norm = np.empty((*head, 4, len(z), ns))
    rho2 = np.empty_like(norm)
    widths = np.full((*head, n), np.nan)
    energy = np.full((*shape, n), np.nan)
    dipoles = np.full((*shape, n, ns), np.nan)
    losses = np.empty((*shape, 4, ns))
    feature_rank = np.empty(shape, int)
    overlap_condition = np.empty(shape)
    for i, j in np.ndindex(shape):
        w, v = np.hsplit(data["fit"][i, j], 2)
        g2 = data["fit_g2"][i, j]
        model = projected_space(
            v, w, np.array([np.sqrt(g2)]), ns, float(data["rank_tolerance"])
        )
        count = len(model.energy)
        energy[i, j, :count] = model.energy
        dipoles[i, j, :count] = model.dipoles
        sing = linalg.svdvals(v / np.linalg.norm(v, axis=0))
        overlap_condition[i, j] = (sing[0] / sing[-1]) ** 2
        fit, feature_rank[i, j] = fixed_pole_fit(v, w, train, weights, p, gamma, nodes)
        free = minimum_residual(v, w, nodes, ns)
        projected = model.vectors @ model.amplitudes(nodes)
        for m, c in enumerate((initial, fit, free, projected)):
            _, cost, _ = field_moments(v, w, g2, c[: len(train)], train)
            losses[i, j, m] = weights @ cost
            for k, (r, bg) in enumerate(
                zip(data["blind"], data["blind_g2"], strict=True)
            ):
                bw, bv = np.hsplit(r, 2)
                norm[i, j, k, m], rho2[i, j, k, m], _ = field_moments(
                    bv, bw, bg, c[len(train) :], z
                )
                if m == 3:
                    u = bv @ model.vectors
                    widths[i, j, k, :count] = np.linalg.norm(
                        bw @ model.vectors - u * model.energy, axis=0
                    ) / np.linalg.norm(u, axis=0)
    _write_archive(
        UPath(directory / "comparison.npz"),
        dict(
            methods=["trained", "refit_residues", "minimum_residual", "galerkin"],
            z=z,
            fit_sizes=data["fit_sizes"],
            axes=data["axes"],
            seed=data["seed"],
            step=data["step"],
            fit_loss=losses,
            norm=norm,
            rho_squared=rho2,
            energies=energy,
            dipoles=dipoles,
            energy_width=widths,
            feature_rank=feature_rank,
            overlap_condition=overlap_condition,
            blind_source_mass=np.stack(
                [
                    (np.hsplit(r, 2)[1][:, :ns] ** 2).sum(0) / d
                    for r, d in zip(data["blind"], data["blind_g2"], strict=True)
                ]
            ),
        ),
    )
