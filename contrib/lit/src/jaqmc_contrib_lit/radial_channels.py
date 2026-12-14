# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Factor the full Hamiltonian on a spectator ion and one outgoing electron."""

from collections.abc import Callable

import jax
import jax.numpy as jnp

from jaqmc_contrib_lit.network import CoulombHamiltonian


def removal_potential(
    ion: CoulombHamiltonian, x: jax.Array, rest: jax.Array, zero: float
) -> jax.Array:
    """Return potential and energy shift differences for every removed electron."""
    return (
        ion.shift
        - zero
        - (ion.charges / jnp.linalg.norm(x[:, None] - ion.atoms, axis=-1)).sum(1)
        + (1 / jnp.linalg.norm(x[:, None] - rest, axis=-1)).sum(1)
    )


def spectator_action(
    ion: CoulombHamiltonian,
    readout: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    rows: jax.Array,
    signs: jax.Array,
    zero: float,
) -> tuple[jax.Array, jax.Array]:
    """Return signed ionic values and neutral actions excluding active kinetic energy.

    The spectator order and signs for removal of each electron come from
    ``IonicChannels``. Each readout can depend on all spectator coordinates.
    The difference of the two potentials is evaluated directly to retain
    precision at large separations.
    """
    rest = x[rows]
    value, action = jax.vmap(lambda y: ion.action(readout, y))(rest)
    potential = removal_potential(ion, x, rest, zero)
    return value * signs[:, None], (action + potential[:, None] * value) * signs[
        :, None
    ]


def channel_waves(
    relative: jax.Array,
    values: jax.Array,
    actions: jax.Array,
    momenta: jax.Array,
    *,
    gate: float,
    cutoff: float,
    maximum: int,
    scalars: int,
) -> tuple[jax.Array, jax.Array]:
    r"""Sum the removal terms with smooth radial waves and solid harmonics.

    Args:
        relative: One centered three-vector per electron.
        values: Signed scalar columns followed by Cartesian triples of vector
            columns. Each row omits its own electron from the spectator.
        actions: Matching values of ``spectator_action``'s second output.
        momenta: Radial sine momenta.
        gate: Inner damping length. Zero disables inner damping.
        cutoff: Outer radius in the softened coordinate.
        maximum: Highest scalar angular degree. One selects just the p wave,
            higher values retain every degree from zero.
        scalars: Number of leading scalar columns.

    Returns:
        Values and full actions shaped (angular channels, momenta). Scalar
        columns carry axial harmonics with a factor of two from degree two.
        Each vector generates a scalar and a traceless tensor contraction.
        A solid harmonic :math:`H_l` times a radial function of
        :math:`d=\sqrt{1+r^2}` has Laplacian
        :math:`H_l[(1-d^{-2})f''+((2l+2)/d+d^{-3})f']`.
        The two factors in a removal term have disjoint coordinates.

    Raises:
        ValueError: Inconsistent scalar and vector shapes or invalid window.
    """
    if (
        maximum < 1
        or gate < 0
        or cutoff <= gate
        or values.shape != actions.shape
        or values.shape[0] != len(relative)
        or not 0 <= scalars <= values.shape[1]
        or (values.shape[1] - scalars) % 3
        or values.shape[1] == 0
    ):
        raise ValueError(
            "Expected scalar columns, vector triples and a valid radial window"
        )
    r2 = (relative**2).sum(1)
    d = jnp.sqrt(1 + r2)
    z = relative[:, 2] / d
    ratio = r2 / d**2
    harmonics = [jnp.ones_like(z), z]
    for j in range(2, maximum + 1):
        harmonics.append(
            ((2 * j - 1) * z * harmonics[-1] - (j - 1) * ratio * harmonics[-2]) / j
        )
    degrees = [1] if maximum == 1 else list(range(maximum + 1))
    axial = jnp.stack([(2 if j > 1 else 1) * harmonics[j] for j in degrees])
    vectors = (values.shape[1] - scalars) // 3
    degree = jnp.asarray(degrees * scalars + [0, 2] * vectors)[:, None]

    def contract(a: jax.Array) -> jax.Array:
        pieces = []
        if scalars:
            pieces.append((a[:, :scalars].T[:, None] * axial).reshape(-1, len(d)))
        if vectors:
            p = a[:, scalars:].reshape(len(d), vectors, 3)
            component = p[:, :, 2].T
            dot = (p * relative[:, None, :]).sum(2).T / d
            tensor = 3 * z * dot - ratio * component
            pieces.append(jnp.stack((component, tensor), axis=1).reshape(-1, len(d)))
        return jnp.vstack(pieces)

    def radial(y: jax.Array) -> jax.Array:
        window = jnp.maximum(0, 1 - (y / cutoff) ** 8) ** 3
        if gate:
            window *= -jnp.expm1(-((y / gate) ** 4))
        return (window / y)[:, None] * jnp.sin(y[:, None] * momenta)

    def first(y: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.jvp(radial, (y,), (jnp.ones_like(y),))

    (u, du), (_, ddu) = jax.jvp(first, (d,), (jnp.ones_like(d),))
    # Keep H_l / d^l bounded and differentiate u / d^l analytically.
    a = contract(values)
    b = contract(actions)
    decay = degree / d
    drift = (2 * degree + 2) / d + d**-3
    lap = (
        (a * ratio) @ ddu
        + (a * (drift - 2 * ratio * decay)) @ du
        + (a * decay * (ratio * (degree + 1) / d - drift)) @ u
    )
    return a @ u, b @ u - 0.5 * lap
