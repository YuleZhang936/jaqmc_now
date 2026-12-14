# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Contact sampling and explicitly correlated products for an open neural ion."""

from collections.abc import Callable
from itertools import combinations_with_replacement

import jax
import numpy as np
from scipy.special import gammaincinv, logsumexp
from scipy.stats import qmc

from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import environments


def sample_ion(
    net: CoulombHamiltonian,
    rng: np.random.Generator,
    count: int,
    *,
    diffuse: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a diffuse majority electron, a compact core and contact neighborhoods.

    One quarter of the draws relocate a random electron about a random
    nucleus or another electron. The returned log density marginalizes
    the unpaired electron, the centers and all relocation choices.
    Each core electron independently draws from the valence distribution
    with probability ``diffuse`` to cover simultaneous long excursions.

    Returns:
        Positions and log probability per configuration in Cartesian measure.

    Raises:
        ValueError: Missing core, invalid sample count or invalid mixture.
    """
    up, down = net.spins
    if up != down + 1 or down < 1 or count < 1:
        raise ValueError("Expected a nonempty paired core and a positive count")
    if not 0 <= diffuse < 1:
        raise ValueError("Expected a core mixture in [0, 1)")
    atoms = np.asarray(net.atoms)
    charges = np.asarray(net.charges, dtype=float)
    n = net.ne
    draws = qmc.Sobol(
        4 * n + 6, scramble=True, seed=int(rng.integers(2**32))
    ).random_base2((count - 1).bit_length())[:count]
    eps = np.finfo(float).eps
    u = np.clip(draws, eps, 1 - eps)
    major = (up * u[:, 0]).astype(int)
    indices = np.arange(count)
    choices, radial, polar, azimuth = np.split(u[:, 1 : 1 + 4 * n], 4, axis=1)
    prob = charges**2 / (charges**2).sum()
    centers = np.searchsorted(prob.cumsum()[:-1], (choices - diffuse) / (1 - diffuse))
    rate = 2 * charges[centers]
    if diffuse:
        broad = choices < diffuse
        centers[broad] = (len(atoms) * choices[broad] / diffuse).astype(int)
        rate[broad] = 1.5
    centers[indices, major] = (len(atoms) * choices[indices, major]).astype(int)
    rate[indices, major] = 1.5
    radius = gammaincinv(3, radial) / rate
    extra = u[:, -5:]
    idx = np.flatnonzero(extra[:, 0] < 0.25)
    slot = 4 * n * extra[idx, 0]
    moved = slot.astype(int)
    anchor = (extra[idx, 1] * (n - 1)).astype(int)
    anchor += anchor >= moved
    site = (extra[idx, 1] * len(atoms)).astype(int)
    polar[idx, moved], azimuth[idx, moved] = extra[idx, 3], extra[idx, 4]
    r = -np.log1p(-extra[idx, 2]) / 8
    cos = 2 * polar - 1
    sin = np.sqrt(1 - cos**2)
    phi = 2 * np.pi * azimuth
    direction = np.stack((sin * np.cos(phi), sin * np.sin(phi), cos), axis=2)
    x = atoms[centers] + radius[:, :, None] * direction
    origin = np.where((slot - moved < 0.5)[:, None], atoms[site], x[idx, anchor])
    x[idx, moved] = origin + r[:, None] * direction[idx, moved]
    return x, ion_log_density(net, x, diffuse=diffuse)


def ion_log_density(
    net: CoulombHamiltonian, x: np.ndarray, *, diffuse: float = 0.0
) -> np.ndarray:
    """Return the full spatial log density used by :func:`sample_ion`."""
    atoms = np.asarray(net.atoms)
    charges = np.asarray(net.charges, dtype=float)
    n = net.ne
    up = net.spins[0]
    d = np.linalg.norm(x[:, :, None] - atoms, axis=3)
    rate = 2 * charges
    prob = charges**2 / (charges**2).sum()
    core = logsumexp(np.log(prob * rate**3 / (8 * np.pi)) - d * rate, axis=2)
    valence = logsumexp(-1.5 * d, axis=2) + np.log(1.5**3 / (8 * np.pi * len(atoms)))
    if diffuse:
        core = np.logaddexp(core + np.log1p(-diffuse), valence + np.log(diffuse))
    # For each possible valence assignment integrate away the moved
    # coordinate. Its normalized one-body factor integrates to one.
    fields = np.where(np.eye(up, n, dtype=bool), valence[:, None], core[:, None])
    total = fields.sum(2)
    ordinary = logsumexp(total, axis=1) - np.log(up)
    partial = logsumexp(total[:, :, None] - fields, axis=1) - np.log(up)
    pair = np.linalg.norm(x[:, :, None] - x[:, None], axis=3)
    pair[:, np.arange(n), np.arange(n)] = np.inf

    def kernel(distance: np.ndarray) -> np.ndarray:
        return np.log(8 / (4 * np.pi)) - 8 * distance - 2 * np.log(distance)

    around_atom = logsumexp(kernel(d), axis=2) - np.log(len(atoms))
    around_electron = logsumexp(kernel(pair), axis=2) - np.log(n - 1)
    moved = logsumexp(partial + np.logaddexp(around_atom, around_electron), axis=1)
    return np.logaddexp(ordinary + np.log(0.75), moved - np.log(8 * n))


def product_layer(
    net: CoulombHamiltonian, degree: int
) -> tuple[Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]], np.ndarray]:
    """Expand the signed ion in products of bounded nuclear and pair distances.

    The first three roles are the unpaired electron, the remaining
    majority electrons and the minority electrons. The two core sectors
    share a center. Each nucleus hosts both extended and compact
    unpaired envelopes. Integer log-feature weights implement the
    products with the same action evaluator as the neural ion.

    Returns:
        Spatial features and column weights for the signed exponential layer.

    Raises:
        ValueError: Invalid degree or spin populations.
    """
    if degree < 1:
        raise ValueError("Expected positive product degree")
    env = environments(net, products=True)
    q = np.asarray(net.charges, dtype=float)
    m = len(q)
    n = 3 * m
    core_sites = np.flatnonzero(q == q.max())
    centers = []
    for core in core_sites:
        which = np.r_[np.arange(m), m + core, 2 * m + core, n : n + 3]
        for degree_here, decay in ((degree, 1.0), (degree - 1, q.max())):
            if degree_here < degree and decay == 1:
                continue
            powers = np.asarray(
                [
                    np.bincount(indices, minlength=len(which))
                    for j in range(degree_here + 1)
                    for indices in combinations_with_replacement(range(len(which)), j)
                ]
            )
            for site in range(m):
                w = np.zeros((2 * n + 3, len(powers)))
                w[site] = -decay
                w[[m + core, 2 * m + core]] = -0.92 * q[core]
                w[n + which] = powers.T
                centers.append(w)

    return env, np.column_stack(centers)
