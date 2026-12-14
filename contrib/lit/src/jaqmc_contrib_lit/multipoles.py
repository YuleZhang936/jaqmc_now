# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Additional partial waves coupled to a signed neural ion."""

import jax
import jax.numpy as jnp


def coupled_waves(
    relative: jax.Array,
    spectator: jax.Array,
    axis: int,
    momenta: jax.Array,
    radius: float,
    *,
    molecular: bool,
) -> jax.Array:
    """Contract outgoing waves with ground and dipole variations of the ion.

    The signed amplitude for removal i includes the permutation sign.
    All spectator moments exclude i. The compact channels contract a
    spectator vector with the scalar and traceless quadratic harmonics
    of the outgoing coordinate, retaining an overall dipole. For an
    axial molecule, add long-range d and f waves of the unmodified ion.

    Returns:
        One signed field per channel and radial momentum, flattened with
        the radial index varying fastest.
    """
    r = relative
    r2 = (r * r).sum(1)
    d = jnp.sqrt(1 + r2)
    z = r[:, axis]

    def radial(k: jax.Array, cutoff: float) -> jax.Array:
        window = jnp.maximum(0, 1 - (d / cutoff) ** 8) ** 3
        return (spectator * window / d)[:, None] * jnp.sin(d[:, None] * k)

    fields: list[jax.Array] = []
    if molecular:
        waves = radial(momenta, radius)
        fields.extend(
            (
                ((3 * z**2 - r2) / d**2) @ waves,
                (z * (5 * z**2 - 3 * r2) / d**3) @ waves,
            )
        )
    # The spectator distortion is local, unlike the asymptotic ground channel.
    local = radial(jnp.arange(1, 25) * jnp.pi / 40, 40.0)
    weights = jnp.exp(-d[:, None] * jnp.array([0.0, 0.25, 0.5, 1.0, 2.0]))
    moments = weights[:, :, None] * r[:, None, :]
    # Prefix/suffix sums avoid subtracting a far electron from the total.
    zero = jnp.zeros_like(moments[:1])
    before = jnp.concatenate((zero, jnp.cumsum(moments[:-1], axis=0)))
    after = jnp.concatenate((jnp.cumsum(moments[:0:-1], axis=0)[::-1], zero))
    dipole = before + after
    component = dipole[:, :, axis]
    projection = (dipole * r[:, None, :]).sum(-1)
    tensor = (3 * z[:, None] * projection - r2[:, None] * component) / d[:, None] ** 2
    fields.extend(((component.T @ local).ravel(), (tensor.T @ local).ravel()))
    return jnp.concatenate(fields)
