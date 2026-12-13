# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Real-space neural dipole packets with a variational linear readout."""

import logging
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaqmc_contrib_lit.config import NESConfig, PacketConfig
from jaqmc_contrib_lit.contact import displacement
from jaqmc_contrib_lit.perimetric import pair_rates

logger = logging.getLogger(__name__)


class PacketNetwork:
    """A shared sine layer with positive trainable electron decay rates."""

    def __init__(
        self,
        atoms: jax.Array,
        charges: jax.Array,
        spins: tuple[int, int],
        width: int,
        seed: int,
        *,
        environment: bool = False,
        cusp: bool = False,
        contact_radius: float = 0.0,
        perimetric: bool = False,
    ) -> None:
        self.atoms = atoms
        self.charges = charges
        self.cusp = cusp
        self.contact_radius = contact_radius
        self.weights = charges / charges.sum()
        self.center = self.weights @ atoms
        self.scale = self.weights @ charges
        self.paired = min(spins) > 0
        if self.paired:
            i, j = np.indices(spins).reshape(2, -1)
            self.i = jnp.asarray(np.r_[i, j + spins[0]])
            self.j = jnp.asarray(np.r_[j + spins[0], i])
        else:
            self.i = self.j = jnp.arange(sum(spins))

        self.perimetric = perimetric
        if perimetric and not self.paired:
            raise ValueError("Perimetric coordinates require an active pair")
        if perimetric:
            self.scale = self.scale / 2
        rng = np.random.default_rng(seed)
        p = np.zeros((width, 8))
        p[:, 0] = rng.uniform(-np.pi, np.pi, width)
        p[:, 1:4] = rng.normal(size=(width, 3))
        p[:, 4:6] = rng.uniform(-0.7, 0.5, size=(width, 2))
        p[:, 1:4] *= rng.uniform(0.05, 0.55, size=(width, 1))
        if len(atoms) > 1:
            p[:, 6:] = rng.normal(scale=0.45, size=(width, 2))
        # Seed a diffuse channel with a compact spectator. All weights
        # including phase, pair coupling and log decay can subsequently move.
        start = 2 * width // 3
        p[start:, 4] = rng.uniform(-4.0, -0.25, width - start)
        p[start:, 5] = 0
        p[start:, 1] = rng.uniform(0, 1, width - start)
        p[start:, 2:4] = 0
        self.environment = environment and len(atoms) > 1
        if self.environment:
            # Two signed distances, one pair covariance, two vector weights.
            extra = rng.normal(size=(width, 5)) * np.array([1.5, 1.5, 0.35, 1.0, 1.0])
            p = np.column_stack((p, extra))
        if perimetric:
            p[:, :4] = [np.pi / 2, 0.0, 0.0, 0.0]
            rates = np.log(pair_rates(width, seed, scalar=False))
            p[:, 4:6] = rates[:, :2]
            p = np.column_stack((p, rates[:, 2]))
            even = p[:start].copy()
            even[:, [4, 5, -1]] = np.log(pair_rates(start, seed, scalar=True))
        else:
            even = p[:start]
        self.even = jnp.asarray(even)
        self.odd = jnp.asarray(p)

    def nuclear_features(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the nuclear distances and any fixed short-range log factors."""
        distance = jnp.linalg.norm(x[:, None] - self.atoms, axis=2)
        log_cusp = jnp.zeros(len(x))
        if self.cusp:
            # The trainable layer sees only distances with zero radial slope
            # at contact. The fixed short-range factor carries the full slope.
            short = distance / (1 + self.charges * distance)
            log_cusp = -(short @ self.charges)
            distance = distance - short
        return distance, log_cusp

    def evaluate(
        self,
        x: jax.Array,
        minors: jax.Array,
        axes: jax.Array | None = None,
        *,
        params: jax.Array | None = None,
    ) -> jax.Array:
        """Return the scalar or vector readout features for one configuration."""
        p = self.even if axes is None else self.odd
        if params is not None:
            p = params
        distance, log_cusp = self.nuclear_features(x)
        mean = distance @ self.weights
        radius = self.scale * mean[:, None]
        outer = radius[self.i]
        phase = p[:, 0] + outer * p[:, 1]
        decay = outer * jnp.exp(p[:, 4])
        decay -= log_cusp[self.i, None]
        if self.paired:
            inner = radius[self.j]
            pair = jnp.linalg.norm(x[self.i] - x[self.j], axis=1)
            if self.contact_radius:
                pair += displacement(pair, self.contact_radius)
                decay -= log_cusp[self.j, None]
            elif self.cusp:
                short_pair = pair / (1 + pair)
                pair = pair - short_pair
                decay -= log_cusp[self.j, None] + 0.5 * short_pair[:, None]
            pair *= self.scale
            phase += inner * p[:, 2] + pair[:, None] * p[:, 3]
            decay += inner * jnp.exp(p[:, 5])
            if self.perimetric:
                # Subtract the shared part of the two radii before applying
                # the independent third rate. The three lengths form a triangle.
                shared = 0.5 * (outer + inner - pair[:, None])
                decay += shared * (
                    jnp.exp(p[:, -1]) - jnp.exp(p[:, 4]) - jnp.exp(p[:, 5])
                )
            minors = jnp.concatenate((minors, minors), axis=0)
        if len(self.atoms) > 1:
            spread = ((distance - mean[:, None]) ** 2 @ self.weights)[:, None]
            phase += spread[self.i] * p[:, 6] + spread[self.j] * p[:, 7]
        if self.environment:
            delta = distance - mean[:, None]
            polar = delta.mean(1, keepdims=True)
            covariance = (delta[self.i] * delta[self.j]) @ self.weights
            phase += polar[self.i] * p[:, 8] + polar[self.j] * p[:, 9]
            phase += covariance[:, None] * p[:, 10]
        features = jnp.sin(phase) * jnp.exp(-decay) * minors.reshape(len(minors), -1)
        if axes is None:
            return features.sum(0)
        vector = (x - self.center)[self.i][:, axes].T @ features
        if self.environment:
            moment = ((distance - mean[:, None]) * self.weights) @ (
                self.atoms - self.center
            )
            polar_axis = (self.atoms.mean(0) - self.center)[axes]
            vector += (moment[self.i][:, axes].T @ features) * p[:, 11]
            vector += polar_axis[:, None] * features.sum(0) * p[:, 12]
        return vector.ravel()


def packet_objective(
    values: jax.Array,
    action: jax.Array,
    source: jax.Array,
    shifts: jax.Array,
    eta: float,
    ridge: float,
    *,
    ratio: bool = False,
) -> jax.Array:
    """Optimize the correction vector or both complementary functionals.

    Inputs include quadrature weights to the power one half. The action is
    measured before projection, preserving the full out-of-space defect.

    Returns:
        Negative mean log normalized lower estimate, or the mean log ratio
        of upper to lower estimates with the same diagonal regularizer.
    """
    # Center before contraction to resolve narrow peaks in double precision.
    center = shifts.mean()
    w = action - center * values
    s = values.T @ values
    h = values.T @ w
    k = w.T @ w
    b = values.T @ source
    norm = (source**2).sum(0)
    dual = w.T @ source

    def at(delta: jax.Array) -> jax.Array:
        q = k - delta * (h + h.T) + (delta**2 + eta**2) * s
        q += ridge * jnp.diag(jnp.maximum(jnp.diag(q), 1e-30))
        rhs = jnp.column_stack((b, dual - delta * b)) if ratio else b
        coeff = jax.lax.stop_gradient(jnp.linalg.solve(q, rhs))
        # The envelope theorem applies to both independent extrema.
        optimum = ((2 * rhs - q @ coeff) * coeff).sum(0)
        if ratio:
            lower, reduction = jnp.split(optimum, 2)
            return eta**2 * lower / (norm - reduction)
        return optimum / norm

    return -jnp.log(jax.vmap(at)(shifts - center)).mean()


def optimize_packets(
    initial: jax.Array,
    loss: Callable,
    positions: jax.Array | tuple,
    opt: NESConfig | PacketConfig,
) -> tuple[jax.Array, np.ndarray]:
    """Optimize the hidden features at fixed pilot points.

    Returns:
        Updated weights and loss at the initial and each updated parameter set.

    Raises:
        FloatingPointError: The pilot objective is nonfinite.
    """
    optimizer = optax.adam(
        optax.cosine_decay_schedule(opt.packet_rate, opt.packet_steps, alpha=0.05)
    )
    state = optimizer.init(initial)

    @jax.jit
    def update(
        params: jax.Array, state: optax.OptState, positions: jax.Array | tuple
    ) -> tuple:
        value, grad = jax.value_and_grad(loss)(params, positions)
        updates, state = optimizer.update(grad, state)
        return optax.apply_updates(params, updates), state, value

    params = initial
    history = []
    for step in range(opt.packet_steps):
        params, state, value = update(params, state, positions)
        history.append(value)
        if step == 0 or (step + 1) % 50 == 0:
            logger.info("Neural packet update %d, loss %.8g", step + 1, value)
    history.append(jax.jit(loss)(params, positions))
    if not np.all(np.isfinite(np.asarray(history))):
        raise FloatingPointError("Unresolved neural packet objective")
    return params, np.asarray(history)
