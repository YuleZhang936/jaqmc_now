# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Trainable electron-wise corrections to signed response modes."""

import jax
import jax.numpy as jnp
import numpy as np


def environments(
    x: jax.Array, atoms: jax.Array, charges: jax.Array, up: int
) -> jax.Array:
    """Return local Cartesian and radial inputs with analytic coordinate derivatives.

    The last two axes contain the value, negative half Laplacian and
    Cartesian gradients, then the feature index. Sum neighbors separately
    for each spin. Cartesian inputs permit corrections to symmetry breaking
    already present in a frozen neural field.

    Raises:
        ValueError: Invalid spin count or coordinate array.
    """
    n = len(x)
    if not 0 < up < n or x.shape != (n, 3):
        raise ValueError("Expected three coordinates and two populated spin blocks")
    idx = jnp.arange(n)
    spin = (idx >= up).astype(x.dtype)

    def values(y: jax.Array) -> jax.Array:
        rates = 2.0 ** jnp.arange(-3, 3, dtype=x.dtype)
        q = y[:, None, :] - atoms
        r = jnp.linalg.norm(q, axis=-1)
        atomic = jnp.exp(-(r * charges)[..., None] * rates)
        # The added unit vector on the diagonal avoids differentiating a norm at zero.
        diag = jnp.eye(n, dtype=x.dtype)
        pair = y[:, None, :] - y[None, :, :] + diag[..., None]
        dist = jnp.linalg.norm(pair, axis=-1)
        corr = (1 - diag[..., None]) * jnp.exp(-2 * dist[..., None] * rates)
        groups = [
            atomic.reshape(n, -1),
            (q / (1 + r[..., None])).reshape(n, -1),
            spin[:, None],
        ]
        radial = atomic[:, :, 1::2].reshape(n, -1)
        for sector in (1 - spin, spin):
            messages = corr * sector[None, :, None]
            groups.extend(
                (
                    messages.sum(1),
                    jnp.einsum("ijk,jl->ikl", messages[:, :, ::2], radial).reshape(
                        n, -1
                    ),
                )
            )
        return jnp.concatenate(groups, axis=1)

    value = values(x)
    eye = jnp.eye(x.size, dtype=x.dtype).reshape(-1, n, 3)

    def step(i: int, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        def first(y: jax.Array) -> jax.Array:
            return jax.jvp(values, (y,), (eye[i],))[1]

        g, second = jax.jvp(first, (x,), (eye[i],))
        return state[0] - 0.5 * second, state[1].at[:, i].set(g)

    kinetic, gradient = jax.lax.fori_loop(
        0,
        x.size,
        step,
        (jnp.zeros_like(value), jnp.zeros((n, x.size, value.shape[-1]), dtype=x.dtype)),
    )
    return jnp.concatenate((value[:, None], kinetic[:, None], gradient), axis=1)


type Parameters = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]


def initialize(seed: int, inputs: int, modes: int, width: int) -> Parameters:
    """Return a random two-layer network with zero initial correction."""
    rng = np.random.default_rng(seed)
    return (
        jnp.asarray(rng.normal(size=(inputs, width)) * 2 / np.sqrt(inputs)),
        jnp.asarray(rng.uniform(-np.pi, np.pi, width)),
        jnp.asarray(rng.normal(size=(2 * width, width)) / np.sqrt(width)),
        jnp.asarray(rng.uniform(-np.pi, np.pi, width)),
        jnp.zeros((width, (modes + 1) * modes)),
    )


def hidden_layer(params: Parameters, features: jax.Array) -> jax.Array:
    """Return pooled hidden values, kinetic terms and gradients of the network."""
    w, b, u, c, _ = params

    def activate(a: jax.Array, bias: jax.Array) -> jax.Array:
        angle = a[:, :, 0] + bias
        value = jnp.sin(angle)
        slope = jnp.cos(angle)
        gradient = a[:, :, 2:]
        kinetic = slope * a[:, :, 1] + 0.5 * value * jnp.sum(gradient**2, axis=2)
        return jnp.concatenate(
            (value[:, :, None], kinetic[:, :, None], slope[:, :, None] * gradient),
            axis=2,
        )

    first = activate(features @ w, b)
    local, pooled = jnp.split(u, 2, axis=0)
    second = activate(first @ local + first.mean(1, keepdims=True) @ pooled, c)
    return second.mean(1)


def products(
    layer: jax.Array, values: jax.Array, actions: jax.Array, gradients: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return products of each signed field with every hidden unit and their actions."""
    v = values[:, :, None] * layer[:, None, 0]
    h = actions[:, :, None] * layer[:, None, 0] + values[:, :, None] * layer[:, None, 1]
    return v, h - jnp.einsum("bdi,bdj->bij", gradients, layer[:, 2:])


def corrections(
    params: Parameters,
    features: jax.Array,
    values: jax.Array,
    actions: jax.Array,
    gradients: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Multiply neural correlations by a neutral and the previous signed modes.

    Args:
        params: Input weights and phase, mixing weights and phase and readout.
        features: Batched electron environments including derivatives.
        values: Neutral and mode values, with optional common quadrature factor.
        actions: Shifted Hamiltonian actions with the same weighting.
        gradients: Coordinate gradients before weighting, scaled by that factor.

    Returns:
        Corrections and their complete Hamiltonian actions. The action
        includes the cross gradient and stays finite at a node.
    """
    layer = hidden_layer(params, features)
    readout = params[-1]
    fields = (layer @ readout).reshape(
        len(values), features.shape[2], values.shape[1], -1
    ) * 0.01
    delta = jnp.einsum("bi,bij->bj", values, fields[:, 0])
    direct = jnp.einsum("bi,bij->bj", actions, fields[:, 0]) + jnp.einsum(
        "bi,bij->bj", values, fields[:, 1]
    )
    return delta, direct - jnp.einsum("bdi,bdij->bj", gradients, fields[:, 2:])
