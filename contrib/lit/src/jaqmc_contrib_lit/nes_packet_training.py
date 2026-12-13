# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Optimize a shared real-space response across multiple frequency shifts."""

import logging

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jaqmc_contrib_lit.nes_packets import PacketNetwork, packet_objective
from jaqmc_contrib_lit.nes_sampling import NESFields, atomic_sobol, molecular_sobol
from jaqmc_contrib_lit.sampling import batched

logger = logging.getLogger(__name__)


def train_packets(
    fields: NESFields,
    z: np.ndarray,
    rng: np.random.Generator,
    batch_size: int,
) -> dict:
    """Train only the dipole features, keeping the ground and NES states frozen.

    Returns:
        Initial parameters, training history and shifts. The packet layer
        stores the final weights.

    Raises:
        ValueError: The model has no packet network.
        FloatingPointError: The pilot readout is numerically unresolved.
    """
    net = fields.net
    opt = net.opt
    packet = net.radial
    if not isinstance(packet, PacketNetwork):
        raise ValueError("A neural packet network is required")
    shifts = np.linspace(z[0].real, z[-1].real, opt.packet_shifts)
    initial = packet.odd
    result = dict(packet_initial=np.asarray(initial), packet_omega=shifts)
    if opt.packet_steps == 0:
        return result
    sample = molecular_sobol if opt.integration == "molecular_sobol" else atomic_sobol
    x, logq = sample(net, rng, opt.pilot_samples)
    weight = jnp.asarray(np.exp(-logq[:, None] / 2) / np.sqrt(len(x)))
    ns = len(fields.axes)

    def fixed(y: jax.Array) -> tuple[jax.Array, jax.Array]:
        return net.action(fields.pilot_values, y)

    v, h = batched(jax.jit(jax.vmap(fixed)), x, batch_size)
    scale = weight / jnp.linalg.norm(weight[:, 0] * v[:, 0])
    fixed_v = v[:, 1:] * scale
    fixed_w = h[:, 1:] * scale - fields.root.energy * fixed_v

    def loss(params: jax.Array, positions: jax.Array) -> jax.Array:
        def values(y: jax.Array) -> jax.Array:
            return packet.evaluate(
                y, net.spectator_minors(fields.p, y), fields.axes, params=params
            )

        extra, action = jax.lax.map(
            lambda y: net.action(values, y), positions, batch_size=batch_size
        )
        return packet_objective(
            jnp.column_stack((fixed_v, extra * scale)),
            jnp.column_stack((fixed_w, (action - fields.root.energy * extra) * scale)),
            fixed_v[:, :ns],
            jnp.asarray(shifts),
            float(z[0].imag),
            opt.rank_tolerance,
        )

    optimizer = optax.adam(
        optax.cosine_decay_schedule(opt.packet_rate, opt.packet_steps, alpha=0.05)
    )
    state = optimizer.init(initial)

    @jax.jit
    def update(params: jax.Array, state: optax.OptState, positions: jax.Array) -> tuple:
        value, grad = jax.value_and_grad(loss)(params, positions)
        updates, state = optimizer.update(grad, state)
        return optax.apply_updates(params, updates), state, value

    params = initial
    history = []
    positions = jnp.asarray(x)
    for step in range(opt.packet_steps):
        params, state, value = update(params, state, positions)
        history.append(value)
        if step == 0 or (step + 1) % 50 == 0:
            logger.info("Neural packet update %d, loss %.8g", step + 1, value)
    history.append(jax.jit(loss)(params, positions))
    if not np.all(np.isfinite(np.asarray(history))):
        raise FloatingPointError("Unresolved neural packet objective")
    packet.odd = params
    result.update(packet_loss=np.asarray(history))
    return result
