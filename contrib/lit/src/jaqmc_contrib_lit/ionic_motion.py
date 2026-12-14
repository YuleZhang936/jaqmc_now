# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Vector-valued ionic factors for two active electrons and exterior shells."""

import jax
import jax.numpy as jnp


def core_vectors(active: jax.Array, core: jax.Array) -> jax.Array:
    """Return vector features for each active electron and its remaining core.

    Coordinates are relative to a common molecular center. The core rows
    are grouped by spin, with the active electron's spin block first.
    Symmetric sums within each block preserve the sign of the neural minor.

    Returns:
        Cartesian factors with shape (partitions, 3, 105). The first five
        are compact p orbitals. Two more blocks correlate the active vector
        and the core vectors with the active-to-core distances.

    Raises:
        ValueError: The core cannot be split into two equally sized spin blocks.
    """
    if not core.shape[1] or core.shape[1] % 2:
        raise ValueError("Expected a closed-shell core")
    radius = jnp.linalg.norm(active, axis=1)
    p = jnp.exp(-radius[:, None] * 2.0 ** jnp.arange(-3, 2))
    distance = jnp.linalg.norm(active[:, None] - core, axis=-1)
    corr = jnp.exp(-distance[..., None] * 2.0 ** jnp.arange(-1, 4))
    corr = corr.reshape(len(active), 2, -1, 5)
    blocks = core.reshape(len(active), 2, -1, 3)
    induced = jnp.einsum("psjd,psjk->pdsk", blocks, corr)
    axial = active[:, :, None, None] * corr.sum(2)[:, None]
    factors = jnp.concatenate(
        (
            active[..., None],
            axial.reshape(len(active), 3, -1),
            induced.reshape(len(active), 3, -1),
        ),
        axis=2,
    )
    return (factors[..., None] * p[:, None, None, :]).reshape(len(active), 3, -1)


def correlated_pair(
    relative: jax.Array,
    active: jax.Array,
    rows: jax.Array,
    signed_core: jax.Array,
    coefficients: jax.Array,
    axis: int,
) -> jax.Array:
    """Contract scalar and tensor pair channels with fitted ionic readouts.

    Each row of active contains one up and one down electron. The remaining
    core rows are up followed by down. The two assignments see the same
    signed core but swap the order of same- and opposite-spin correlations.

    Returns:
        Flattened fields ordered by readout, angular contraction, pair
        correlation and radial mode.
    """
    i, j = active.T
    a = relative[jnp.concatenate((i, j))]
    b = relative[jnp.concatenate((j, i))]
    other = jnp.concatenate((rows, jnp.roll(rows, rows.shape[1] // 2, axis=1)))
    vectors = core_vectors(a, relative[other]) @ coefficients
    s2 = (b * b).sum(1)
    d = jnp.sqrt(1 + s2)
    scalar = vectors[:, axis]
    dot = (b[..., None] * vectors).sum(1)
    tensor = (3 * b[:, axis, None] * dot - s2[:, None] * scalar) / d[:, None] ** 2
    separation = jnp.linalg.norm(a - b, axis=1)
    corr = jnp.stack((jnp.ones_like(d), jnp.exp(-separation / 2)), axis=1)
    k = jnp.arange(1, 25) * jnp.pi / 48
    window = jnp.maximum(0, 1 - (d / 48) ** 8) ** 3
    radial = (jnp.tile(signed_core, 2) * window / d)[:, None] * jnp.sin(d[:, None] * k)
    return jnp.einsum(
        "ipj,ic,ik->pjck", jnp.stack((scalar, tensor), axis=2), corr, radial
    ).ravel()


def exterior_waves(
    relative: jax.Array,
    spectator: jax.Array,
    axis: int,
    momenta: jax.Array,
    radius: float,
    maximum: int,
) -> jax.Array:
    """Extend each open angular channel with two overlapping radial shells.

    A single p channel corresponds to maximum one. Higher values represent
    all axial channels from s through the specified degree. Each shell has
    the original radial width, spacing and maximum momentum. Cubic windows
    set the value and first two derivatives to zero at both endpoints.

    Returns:
        A pair of flattened blocks ordered by angular degree then momentum.

    Raises:
        ValueError: No dipole channel or a nonpositive radius.
    """
    if maximum < 1 or radius <= 0:
        raise ValueError("Expected a dipole channel and positive radius")
    r2 = (relative * relative).sum(1)
    d = jnp.sqrt(1 + r2)
    z = relative[:, axis] / d
    harmonics = [jnp.ones_like(z), z]
    for degree in range(2, maximum + 1):
        harmonics.append(
            (
                (2 * degree - 1) * z * harmonics[-1]
                - (degree - 1) * (r2 / d**2) * harmonics[-2]
            )
            / degree
        )
    angular = jnp.stack(harmonics[1:] if maximum == 1 else harmonics)
    u = d[None, :] - radius * jnp.array([[0.5], [1.0]])
    window = jnp.maximum(0, 1 - (2 * u / radius - 1) ** 8) ** 3
    waves = (spectator * window / d)[..., None] * jnp.sin(u[..., None] * momenta)
    return (angular @ waves).reshape(2, -1)
