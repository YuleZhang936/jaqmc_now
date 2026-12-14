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
        fields.append(axial_waves(r, spectator, axis, momenta, radius, 3))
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


def axial_waves(
    relative: jax.Array,
    spectator: jax.Array,
    axis: int,
    momenta: jax.Array,
    radius: float,
    maximum: int,
) -> jax.Array:
    """Return softened solid zonal harmonics of degrees 2 through maximum.

    The leading factor of two preserves the normalization of the original
    d and f channels. The recurrence avoids angular division at the origin.

    Raises:
        ValueError: No harmonics were requested.
    """
    if maximum < 2:
        raise ValueError("Expected a highest angular momentum of at least two")
    r2 = (relative * relative).sum(1)
    d = jnp.sqrt(1 + r2)
    window = jnp.maximum(0, 1 - (d / radius) ** 8) ** 3
    waves = (spectator * window / d)[:, None] * jnp.sin(d[:, None] * momenta)
    z = relative[:, axis] / d
    ratio = r2 / d**2
    previous, current = jnp.ones_like(z), z
    fields = []
    for degree in range(2, maximum + 1):
        previous, current = (
            current,
            ((2 * degree - 1) * z * current - (degree - 1) * ratio * previous) / degree,
        )
        fields.append((2 * current) @ waves)
    return jnp.concatenate(fields)


def pair_waves(
    relative: jax.Array, active: jax.Array, core: jax.Array, axis: int
) -> jax.Array:
    """Couple a compact p wave and a radial s or d wave to a neural dication.

    Each signed core amplitude omits one opposite-spin pair. Both assignments
    of that pair enter with equal sign. Two radial correlation factors supply
    smooth and contact-sensitive responses at each momentum.

    Returns:
        Scalar and traceless tensor contractions, each flattened in the
        order correlation, decay, radial momentum.
    """
    i, j = active.T
    a = relative[jnp.concatenate((i, j))]
    b = relative[jnp.concatenate((j, i))]
    r = jnp.linalg.norm(a, axis=1)
    s2 = (b * b).sum(1)
    d = jnp.sqrt(1 + s2)
    separation = jnp.linalg.norm(a - b, axis=1)
    k = jnp.arange(1, 25) * jnp.pi / 48
    window = jnp.maximum(0, 1 - (d / 48) ** 8) ** 3
    radial = (jnp.tile(core, 2) * window / d)[:, None] * jnp.sin(d[:, None] * k)
    compact = jnp.exp(-r[:, None] * 2.0 ** jnp.arange(-3, 2))
    corr = jnp.stack((jnp.ones_like(r), jnp.exp(-separation / 2)), axis=1)
    weights = (corr[:, :, None] * compact[:, None, :]).reshape(len(a), -1)
    scalar = a[:, axis]
    tensor = (3 * b[:, axis] * (a * b).sum(1) - s2 * scalar) / d**2
    return jnp.concatenate(
        [
            ((weights * factor[:, None]).T @ radial).ravel()
            for factor in (scalar, tensor)
        ]
    )
