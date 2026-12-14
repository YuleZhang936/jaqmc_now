# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Signed exponential units on ordered pairs and their spectator environments."""

from collections.abc import Callable
from itertools import combinations_with_replacement

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import qmc

from jaqmc_contrib_lit.network import CoulombHamiltonian


def initialize(charges: np.ndarray, seed: int, width: int) -> np.ndarray:
    """Return quasi-random hidden weights with decaying radial envelopes.

    Each active electron can be diffuse. The remaining two spin sectors
    have shorter envelopes. Nuclear decay rates are split over centers,
    with an extra bounded feature per electron sector and nucleus.

    Raises:
        ValueError: Invalid charges or layer size.
    """
    if width < 1 or charges.ndim != 1 or not (charges > 0).all() or not charges.size:
        raise ValueError("Expected nuclei with positive charges and a positive width")
    m = len(charges)
    seq = qmc.Sobol(4 + 8 * m + 6, scramble=True, seed=seed).random_base2(
        (width - 1).bit_length()
    )[:width]
    rates = seq[:, :4]
    scale = np.array([0.22, 0.55, 0.78 * charges.max(), 0.78 * charges.max()])
    maximum = np.array([0.95, 1.7, 1.12 * charges.max(), 1.12 * charges.max()])
    decay = scale * (maximum / scale) ** rates
    splits = seq[:, 4 : 4 + 4 * m].reshape(width, 4, m) ** 3 * charges**2
    shares = splits / splits.sum(2, keepdims=True)
    # Spectators occupy the compact core. Favor the largest charge
    # more strongly for these sectors without excluding other centers.
    core = shares[:, 2:] ** 3 * charges**4
    shares[:, 2:] = core / core.sum(2, keepdims=True)
    direct = -decay[:, :, None] * shares
    radial = 1.5 * (seq[:, 4 + 4 * m : 4 + 8 * m] - 0.5)
    corr = 0.5 * (seq[:, -6:] - 0.5)
    return np.column_stack((direct.reshape(width, -1), radial, corr)).T


def environments(
    net: CoulombHamiltonian,
    axis: int,
    *,
    tangent: bool = True,
    learn_slopes: bool = False,
    products: bool = False,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    r"""Return log factors, features and signed prefactors for ordered removals.

    The two active electrons have opposite spin. Each assignment is paired
    with its spin reversal. Spectator sums are invariant under permutations
    within either spin. A bordered pairing determinant supplies the remaining
    antisymmetry. Its negative is one for a single spectator pair.
    When enabled, tangent columns differentiate the hidden unit weights
    and the coefficients of the bounded distance terms in the envelope.
    With ``learn_slopes`` these distance terms also enter the exponential,
    allowing each unit to adjust its contact derivatives during training.
    Product units use the logarithms of the positive bounded distance
    sums and keep the same common Coulomb factor.

    Raises:
        ValueError: Unsupported spin population or dipole component.
    """
    n, down = net.spins
    if n != down or n < 2 or axis not in range(3):
        raise ValueError("Expected a closed shell of at least four electrons")
    if products and (tangent or learn_slopes):
        raise ValueError("Product inputs require the plain signed prefactor")
    i, j = np.indices((n, n)).reshape(2, -1)
    groups = np.repeat(np.arange(2), n * n)
    left = np.tile(i, 2) + groups * n
    right = np.tile(j, 2) + (1 - groups) * n
    sign = jnp.asarray(np.tile((-1) ** (i + j), 2))
    indices = np.arange(n)
    same = np.stack([indices[indices != k % n] + (k // n) * n for k in left])
    opposite = np.stack([indices[indices != k % n] + (k // n) * n for k in right])
    roles = jnp.asarray(np.column_stack((left, right, same, opposite)))
    atoms, charges = net.atoms, net.charges
    center = jnp.average(atoms, axis=0, weights=charges)
    atom = len(atoms) == 1
    # Active-active, four active-spectator combinations and cross-spin core.
    first, second = np.triu_indices(2 * n, k=1)
    end = n + 1
    pairs = (first, second)
    sector = np.array([0, 1] + [2] * (n - 1) + [3] * (n - 1))
    sectors = sector[first] * 4 + sector[second]
    bins = jnp.asarray(sectors[:, None] == np.array([1, 2, 3, 6, 7, 11]))
    spins = np.array([0, 1] + [0] * (n - 1) + [1] * (n - 1))
    slope = jnp.asarray(np.where(spins[first] == spins[second], 0.25, 0.5))
    mapping = jnp.asarray(sector[:, None] == np.arange(4))

    def features(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        r = jnp.linalg.norm(x[:, None] - atoms, axis=2)
        t = r / (1 + r)
        radial = jnp.concatenate((r - t, t * t), axis=1)
        compact = mapping.T @ radial[roles]
        a, b = jnp.split(compact, 2, axis=2)
        y = x[roles]
        distance = jnp.linalg.norm(y[:, pairs[0]] - y[:, pairs[1]], axis=2)
        p = distance / (1 + distance)
        h = jnp.column_stack(
            (a.reshape(len(left), -1), b.reshape(len(left), -1), (p * p) @ bins)
        )
        log = p @ slope - (charges * t).sum()
        if atom:
            log += 0.5 * (t[left] @ charges)
        z = y[:, 0, axis] - center[axis]
        angle = z[:, None] if atom else jnp.stack((z, jnp.ones_like(z)), axis=1)
        prefactor = sign[:, None] * angle
        if n > 2:
            sep = jnp.linalg.norm(y[:, 2:end, None] - y[:, None, end:], axis=-1)
            block = jnp.pad(jnp.exp(-sep), ((0, 0), (1, 0), (1, 0)), constant_values=1)
            prefactor = prefactor * (-jnp.linalg.det(block.at[:, 0, 0].set(0)))[:, None]
        if products:
            inputs = jnp.column_stack(
                ((mapping.T @ t[roles]).reshape(len(left), -1), p @ bins)
            )
            return (
                log,
                jnp.column_stack((a.reshape(len(left), -1), jnp.log(inputs))),
                prefactor,
            )
        if tangent or learn_slopes:
            # Include the slopes of the bounded distances so that a
            # correction can repair a contact error of the parent state.
            slopes = jnp.column_stack(
                ((mapping.T @ t[roles]).reshape(len(left), -1), p @ bins)
            )
            inputs = jnp.column_stack((h, slopes))
            if learn_slopes:
                h = inputs
            if tangent:
                layer = jnp.column_stack((jnp.ones(len(left)), inputs))
                prefactor = (prefactor[:, None, :] * layer[:, :, None]).reshape(
                    len(left), -1
                )
        return log, h, prefactor

    return features


def product_weights(charges: np.ndarray, degree: int) -> np.ndarray:
    """Return signed layer weights for compact and diffuse correlation products.

    The two active sectors include distances to every nucleus. Each
    highest-charge site hosts a paired core. All six inter-sector pair
    distances enter the products. A shorter expansion assigns the core
    radial scale to the second active electron as well.

    Raises:
        ValueError: Nonpositive degree or invalid nuclear charges.
    """
    if degree < 1 or charges.ndim != 1 or not charges.size or not (charges > 0).all():
        raise ValueError("Expected a positive degree and positive nuclear charges")
    m = len(charges)
    blocks = []
    for site in np.flatnonzero(charges == charges.max()):
        centers = np.eye(m)[site]
        core = 0.92 * charges.max() * centers
        valence = charges / charges.sum()
        cols = np.r_[0 : 2 * m, 2 * m + site, 3 * m + site, 4 * m : 4 * m + 6]
        for order, inner in ((degree, 1.1 * valence), (degree - 2, core)):
            if order < 0:
                continue
            powers = np.array(
                [
                    np.bincount(index, minlength=len(cols))
                    for k in range(order + 1)
                    for index in combinations_with_replacement(range(len(cols)), k)
                ]
            )
            block = np.zeros((8 * m + 6, len(powers)))
            block[: 4 * m] = -np.concatenate((0.55 * valence, inner, core, core))[
                :, None
            ]
            block[4 * m + cols] = powers.T
            blocks.append(block)
    return np.column_stack(blocks)


def action(
    net: CoulombHamiltonian,
    features: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    x: jax.Array,
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return all values and shifted actions by differentiating the inputs once.

    The derivative axes of the affine log factor share a single matrix
    multiplication with the value. Twice differentiating the exponential
    contributes the squared log gradient. The prefactor contributes both
    its kinetic term and the mixed derivative.
    """
    jet = spatial_inputs(features, x)
    return apply_units(jet, net.potential(x), weights)


def spatial_inputs(
    features: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
    x: jax.Array,
) -> jax.Array:
    """Return log, input and prefactor values, kinetic terms and gradients."""
    eye = jnp.eye(x.size, dtype=x.dtype).reshape(x.size, *x.shape)

    def inputs(y: jax.Array) -> jax.Array:
        log, h, prefactor = features(y)
        return jnp.column_stack((log, h, prefactor))

    def derivatives(d: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.jvp(lambda y: jax.jvp(inputs, (y,), (d,))[1], (x,), (d,))

    value = inputs(x)
    g, second = jax.vmap(derivatives)(eye)
    return jnp.concatenate(
        (value[None], -0.5 * second.sum(0, keepdims=True), g), axis=0
    )


def apply_units(
    jet: jax.Array, potential: jax.Array, weights: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return exponential units and Hamiltonian images from cached inputs."""
    h = jet[:, :, 1 : len(weights) + 1] @ weights + jet[:, :, :1]
    a = jet[:, :, len(weights) + 1 :]
    exp = jnp.exp(h[0])
    kinetic = potential + h[1] - 0.5 * (h[2:] ** 2).sum(0)
    u = a[0].T @ exp
    w = (
        a[0].T @ (exp * kinetic)
        + a[1].T @ exp
        - jnp.einsum("dpi,dpk->ik", a[2:], exp * h[2:])
    )
    return u.ravel(), w.ravel()
