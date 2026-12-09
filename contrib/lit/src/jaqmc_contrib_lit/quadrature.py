# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Randomized integration over all electron coordinates, including the exterior."""

import numpy as np
from scipy.special import gammaincinv, logsumexp
from scipy.stats import qmc


def configurations(
    nuclei: np.ndarray,
    charges: np.ndarray,
    electrons: int,
    power: int,
    seed: int,
    diffuse: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a normalized mixture and return positions and minus half log density.

    Returns:
        Cartesian configurations and minus one half the log proposal density.
    """
    u = qmc.Sobol(7 + 6 * electrons, scramble=True, seed=seed).random_base2(power)
    rng = u[:, 2:-5].reshape(-1, electrons, 6)
    active = (u[:, 0] * electrons).astype(int)
    core = np.geomspace(0.48 / charges.max(), max(0.8, 3 / charges.max()), 4)
    wide = np.geomspace(core[0], max(core[-1], diffuse), 12)
    weights = charges / charges.sum()
    centers = nuclei[
        np.searchsorted(weights.cumsum(), rng[:, :, 0]).clip(max=len(nuclei) - 1)
    ]
    scales = core[(rng[:, :, 1] * len(core)).astype(int)]
    scales[np.arange(len(u)), active] = wide[(u[:, 1] * len(wide)).astype(int)]
    cusp = 0.5 / max(charges)
    r = np.where(
        rng[:, :, 5] < 0.2,
        -cusp * np.log1p(-rng[:, :, 2]),
        scales * gammaincinv(3, rng[:, :, 2]),
    )
    cos = 2 * rng[:, :, 3] - 1
    sin = np.sqrt(1 - cos**2)
    az = 2 * np.pi * rng[:, :, 4]
    x = centers + r[:, :, None] * np.stack(
        (sin * np.cos(az), sin * np.sin(az), cos), -1
    )
    pair = u[:, -5:]
    ix = np.flatnonzero(pair[:, 0] < 0.2)
    pair_id = (pair[ix, 1] * (electrons * (electrons - 1))).astype(int)
    parent, child = np.divmod(pair_id, electrons - 1)
    child += child >= parent
    length = 1 / charges.max()
    separation = -length * np.log1p(-pair[ix, 2])
    c = 2 * pair[ix, 3] - 1
    s = np.sqrt(1 - c * c)
    az = 2 * np.pi * pair[ix, 4]
    x[ix, child] = x[ix, parent] + separation[:, None] * np.column_stack(
        (s * np.cos(az), s * np.sin(az), c)
    )
    dist = np.linalg.norm(x[:, :, None] - nuclei, axis=-1)

    def density(lengths: np.ndarray) -> np.ndarray:
        bulk = logsumexp(
            -dist[..., None] / lengths - np.log(8 * np.pi * lengths**3 * len(lengths)),
            axis=-1,
        )
        local = -dist / cusp - np.log(4 * np.pi * cusp * dist**2)
        return logsumexp(
            np.logaddexp(np.log(0.8) + bulk, np.log(0.2) + local) + np.log(weights),
            axis=-1,
        )

    compact = density(core)
    ratio = density(wide) - compact
    log_density = compact.sum(1) + logsumexp(ratio, axis=1) - np.log(electrons)
    pair_terms = []
    for child_index in range(electrons):
        rest = np.arange(electrons) != child_index
        # Marginalize the replaced coordinate over every choice of diffuse electron.
        marginal = (
            compact[:, rest].sum(1)
            + np.logaddexp(0, logsumexp(ratio[:, rest], axis=1))
            - np.log(electrons)
        )
        distances = np.linalg.norm(x[:, rest] - x[:, [child_index]], axis=-1)
        kernel = -distances / length - np.log(4 * np.pi * length * distances**2)
        pair_terms.append(marginal + logsumexp(kernel, axis=1))
    log_pair = logsumexp(np.stack(pair_terms), axis=0) - np.log(
        electrons * (electrons - 1)
    )
    log_density = np.logaddexp(np.log(0.8) + log_density, np.log(0.2) + log_pair)
    return x, -0.5 * log_density


def coulomb(x: np.ndarray, nuclei: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """Full electron-electron, electron-nuclear and nuclear repulsion.

    Returns:
        The Coulomb potential for each configuration in Hartree.
    """
    i, j = np.tril_indices(x.shape[1], -1)
    a, b = np.tril_indices(len(nuclei), -1)
    return (
        (1 / np.linalg.norm(x[:, i] - x[:, j], axis=-1)).sum(1)
        - (charges / np.linalg.norm(x[:, :, None] - nuclei, axis=-1)).sum((1, 2))
        + (
            charges[a] * charges[b] / np.linalg.norm(nuclei[a] - nuclei[b], axis=-1)
        ).sum()
    )
