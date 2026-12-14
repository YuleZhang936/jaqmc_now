# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Signed exponential units with one unpaired electron in the residual ion."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize
from scipy.stats import qmc

from jaqmc_contrib_lit.exchange import action, apply_units, spatial_inputs
from jaqmc_contrib_lit.ionic import removal_order
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.radial_channels import removal_potential


def initialize(charges: np.ndarray, seed: int, width: int) -> np.ndarray:
    """Return decaying weights for one diffuse electron and a paired core.

    Raises:
        ValueError: Invalid width or charges.
    """
    if width < 1 or charges.ndim != 1 or not charges.size or not (charges > 0).all():
        raise ValueError("Expected a positive width and positive nuclear charges")
    m = len(charges)
    u = qmc.Sobol(6 + 6 * m, scramble=True, seed=seed).random_base2(
        (width - 1).bit_length()
    )[:width]
    scale = np.array([0.33, 0.70 * charges.max(), 0.70 * charges.max()])
    rate = scale * np.array([5.0, 1.7, 1.7]) ** u[:, :3]
    shares = u[:, 3 : 3 + 3 * m].reshape(width, 3, m) ** 4 * charges**2
    shares[:, 1:] = shares[:, 1:] ** 2 * charges**2
    decay = -rate[:, :, None] * (shares / shares.sum(2, keepdims=True))
    return np.column_stack(
        (
            decay.reshape(width, -1),
            1.5 * (u[:, 3 + 3 * m : -3] - 0.5),
            0.6 * (u[:, -3:] - 0.5),
        )
    ).T


def environments(
    net: CoulombHamiltonian,
    *,
    products: bool = False,
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Return common Coulomb factors, radial inputs and signed tangent factors.

    Product units instead use raw decay coordinates, log bounded
    distances and the same spectator determinant without tangent factors.

    Raises:
        ValueError: Expected one unpaired majority electron and a nonempty core.
    """
    up, down = net.spins
    if down < 1 or up != down + 1:
        raise ValueError("Expected a paired core and one unpaired majority electron")
    index = np.arange(net.ne)
    rows = jnp.asarray([np.r_[i, index[index != i]] for i in range(up)])
    sign = jnp.asarray((-1) ** index[:up])
    role = np.array([0] + [1] * down + [2] * down)
    sectors = jnp.asarray(role[:, None] == np.arange(3))
    a, b = np.triu_indices(net.ne, 1)
    bins = jnp.asarray((3 * role[a] + role[b])[:, None] == np.array([1, 2, 5]))
    cusp = jnp.asarray(np.where((a < up) == (b < up), 0.25, 0.5))

    def features(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        r = jnp.linalg.norm(x[:, None] - net.atoms, axis=-1)
        t = r / (1 + r)
        y = x[rows]
        d = jnp.linalg.norm(y[:, a] - y[:, b], axis=-1)
        p = d / (1 + d)
        log = p @ cusp - (t * net.charges).sum()
        direct, radial, slope = jnp.split(
            sectors.T @ jnp.column_stack((r - t, t**2, t))[rows], 3, axis=2
        )
        h = jnp.column_stack(
            (direct.reshape(up, -1), radial.reshape(up, -1), (p * p) @ bins)
        )
        layer = jnp.column_stack((jnp.ones(up), h, slope.reshape(up, -1), p @ bins))
        prefactor = sign
        if down > 1:
            distance = jnp.linalg.norm(y[:, 1:up, None] - y[:, None, up:], axis=-1)
            block = jnp.pad(
                jnp.exp(-distance), ((0, 0), (1, 0), (1, 0)), constant_values=1
            )
            prefactor = prefactor * (-jnp.linalg.det(block.at[:, 0, 0].set(0)))
        if products:
            radius = (sectors.T @ r[rows]).reshape(up, -1)
            compact = (sectors.T @ (r / (1 + 0.7 * r))[rows]).reshape(up, -1)
            pair = (d / (1 + 0.7 * d)) @ bins
            inputs = jnp.column_stack((radius, jnp.log(compact), jnp.log(pair)))
            return jnp.zeros_like(log), inputs, prefactor[:, None]
        return log, h, prefactor[:, None] * layer

    return features


def train(
    net: CoulombHamiltonian,
    weights: np.ndarray,
    x: np.ndarray,
    measure: np.ndarray,
    reference: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit hidden weights by variable projection in the shifted action norm.

    The signed layer matches the reference overlap on the fitting draws.
    The inner linear solve is differentiated along with the exponential units.
    The nonlinear fit uses pure units. The final readout may include tangents.

    Returns:
        Optimized exponential weights and the sequence of objective evaluations.
    """
    env = environments(net)

    def raw(r: jax.Array) -> tuple[jax.Array, jax.Array]:
        def features(y: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            log, h, factor = env(y)
            return log, h, factor[:, :1]

        return spatial_inputs(features, r), net.potential(r)

    jets, potential = jax.jit(jax.vmap(raw))(jnp.asarray(x))
    scale = jnp.asarray(measure) / len(x) ** 0.5
    target = scale * jnp.asarray(reference)
    target = target / jnp.linalg.norm(target)

    def objective(param: jax.Array) -> jax.Array:
        v, w = jax.vmap(apply_units, in_axes=(0, 0, None))(jets, potential, param)
        v *= scale[:, None]
        w *= scale[:, None]
        g = w.T @ w
        reg = 1e-8 * jnp.diag(g) + 1e-12 * (v * v).sum(0)
        # The single linear constraint fixes the signed amplitude.
        b = v.T @ target
        c = jnp.linalg.solve(g + jnp.diag(reg), b)
        return -jnp.log(c @ b)

    gradients = jax.jit(jax.value_and_grad(objective))
    history = []

    def evaluated(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = gradients(jnp.asarray(flat.reshape(weights.shape)))
        history.append(float(value))
        return history[-1], np.asarray(grad).ravel()

    m = 3 * len(net.atoms)
    lo = np.full_like(weights, -3.0)
    hi = np.full_like(weights, 3.0)
    lo[:m] = -1.8 * float(net.charges.max())
    hi[:m] = 0.4 * weights[:m]
    result = optimize.minimize(
        evaluated,
        weights.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=optimize.Bounds(lo.ravel(), hi.ravel()),
        options={"maxiter": steps, "maxcor": 15},
    )
    return result.x.reshape(weights.shape), np.array(history)


def embed(
    ion: CoulombHamiltonian, weights: jax.Array, coeff: jax.Array, zero: float
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Return signed ionic terms and neutral actions for every removed electron.

    The readout here contains only the exponential layer. Existing terms from
    the previous neural ion can be included by linearity after evaluation.

    Raises:
        ValueError: The signed readout has incompatible dimensions.
    """
    features = environments(ion)
    if coeff.shape != (weights.shape[1] * (weights.shape[0] + 3 * len(ion.atoms) + 4),):
        raise ValueError("Expected one coefficient per signed ionic tangent")
    rows, sign = removal_order(ion.spins[0])

    def readout(y: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, w = action(ion, features, y, weights)
        return v @ coeff, w @ coeff

    def apply(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        rest = x[rows]
        u, h = jax.vmap(readout)(rest)
        delta = removal_potential(ion, x, rest, zero)
        return sign * u, sign * (h + delta * u)

    return apply
