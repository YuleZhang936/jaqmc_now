# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Real-space neural dipole packets with a variational linear readout."""

import jax
import jax.numpy as jnp
import numpy as np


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
    ) -> None:
        self.atoms = atoms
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
        self.even = jnp.asarray(p[:start])
        self.odd = jnp.asarray(p)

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
        distance = jnp.linalg.norm(x[:, None] - self.atoms, axis=2)
        mean = distance @ self.weights
        radius = self.scale * mean[:, None]
        outer = radius[self.i]
        phase = p[:, 0] + outer * p[:, 1]
        decay = outer * jnp.exp(p[:, 4])
        if self.paired:
            inner = radius[self.j]
            pair = self.scale * jnp.linalg.norm(x[self.i] - x[self.j], axis=1)
            phase += inner * p[:, 2] + pair[:, None] * p[:, 3]
            decay += inner * jnp.exp(p[:, 5])
            minors = jnp.tile(minors, 2)
        if len(self.atoms) > 1:
            spread = ((distance - mean[:, None]) ** 2 @ self.weights)[:, None]
            phase += spread[self.i] * p[:, 6] + spread[self.j] * p[:, 7]
        if self.environment:
            delta = distance - mean[:, None]
            polar = delta.mean(1, keepdims=True)
            covariance = (delta[self.i] * delta[self.j]) @ self.weights
            phase += polar[self.i] * p[:, 8] + polar[self.j] * p[:, 9]
            phase += covariance[:, None] * p[:, 10]
        features = jnp.sin(phase) * jnp.exp(-decay) * minors[:, None]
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
) -> jax.Array:
    """Minimize minus the mean log of the optimized dipole functional.

    Inputs include quadrature weights to the power one half. The action is
    measured before projection, preserving the full out-of-space defect.

    Returns:
        Negative mean log variational LIT relative to the source norm.
    """
    # Center before contraction to resolve narrow peaks in double precision.
    center = shifts.mean()
    w = action - center * values
    s = values.T @ values
    h = values.T @ w
    k = w.T @ w
    b = values.T @ source
    norm = (source**2).sum(0)

    def at(delta: jax.Array) -> jax.Array:
        q = k - delta * (h + h.T) + (delta**2 + eta**2) * s
        q += ridge * jnp.diag(jnp.maximum(jnp.diag(q), 1e-30))
        coeff = jax.lax.stop_gradient(jnp.linalg.solve(q, b))
        # Envelope theorem avoids differentiating the optimal linear readout.
        return ((2 * b - q @ coeff) * coeff).sum(0) / norm

    return -jnp.log(jax.vmap(at)(shifts - center)).mean()
