# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Variational ionic readouts in a subspace of neutral response modes."""

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.pair_packets import PairFields


def radial_readout(x: jax.Array, atoms: jax.Array, charges: jax.Array) -> jax.Array:
    """Return permutation-invariant short-range ionic features."""
    rates = 2.0 ** jnp.arange(-2, 4)
    r = jnp.linalg.norm(x[:, None] - atoms, axis=-1) * charges
    i, j = np.tril_indices(len(x), -1)
    t = jnp.linalg.norm(x[i] - x[j], axis=-1)
    nuclear = jnp.exp(-r[..., None] * rates).sum(0).ravel()
    pair = jnp.exp(-t[:, None] * rates * 2).sum(0)
    return jnp.concatenate((nuclear, pair))


def coupling_readout(
    active: jax.Array, core: jax.Array, atoms: jax.Array, charges: jax.Array
) -> jax.Array:
    """Return active and spectator correlations at each nucleus."""
    rates = 2.0 ** jnp.arange(-2, 4)
    r = jnp.linalg.norm(active[:, None] - atoms, axis=-1) * charges
    s = jnp.linalg.norm(core[:, None] - atoms, axis=-1) * charges
    d = jnp.linalg.norm(active[:, None] - core, axis=-1)
    nuclear = jnp.exp(-r[..., None] * rates).sum(0).ravel()
    pair = jnp.exp(-d[..., None] * rates * 2).sum((0, 1))
    # Exclude one-distance terms already present in the two radial readouts.
    triples = np.array(
        [
            (a, b, c)
            for a in (0, 0.25, 1.0)
            for b in (0, 0.25, 1.0)
            for c in (0, 0.5, 2.0, 8.0)
            if (a > 0) + (b > 0) + (c > 0) >= 2
        ]
    )
    u, v, w = jnp.asarray(triples.T)
    exponent = (
        r[:, None, :, None] * u + s[None, :, :, None] * v + d[:, :, None, None] * w
    )
    joint = jnp.exp(-exponent).sum((0, 1)).ravel()
    return jnp.concatenate((nuclear, pair, joint))


class RelaxedFields:
    """Vary both ionic determinant sums and short-range factors of fitted modes."""

    def __init__(
        self,
        pair: PairFields,
        ion: IonicChannels,
        vectors: np.ndarray,
        *,
        coupling: bool = False,
    ) -> None:
        if ion.ion is None or ion.parent is not pair.net or pair.cutoff or ion.cutoff:
            raise ValueError(
                "Relaxation requires two unmodified FermiNet ions of one parent"
            )
        self.coupling = coupling
        self.pair = pair
        self.ion = ion
        self.cation = ion.ion
        self.core = pair.spectator
        self.net = pair.net
        self.axes = pair.axes
        self.modes = jnp.asarray(vectors)
        self.split = 1 + len(self.axes) * (1 + self.net.opt.packet_width)
        if vectors.ndim != 2 or len(vectors) != self.split - 1 + len(self.axes) * (
            ion.count * (1 + int(ion.heterogeneous)) + self.net.opt.local_width
        ):
            raise ValueError("Mode coefficients must match the parent response")
        self.batch = jax.jit(jax.vmap(lambda x: self.net.action(self.values, x)))

    def active_factors(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return one active amplitude per partition and reference mode."""
        pair, ion = self.pair, self.ion

        def two(y: jax.Array) -> jax.Array:
            return pair.features(x, pair.condition(x, y), self.net.params)

        def one(y: jax.Array) -> jax.Array:
            return ion.contract(x, self.axes, y)

        # Each map is linear in the ion. Contract the active features
        # before expanding in the individual determinants.
        va = self.modes[len(self.axes) : self.split - 1]
        vb = self.modes[self.split - 1 :]
        fa = jax.vmap(two)(jnp.eye(len(pair.rows))) @ va
        fb = jax.vmap(one)(jnp.eye(len(ion.rows))) @ vb
        return fa, fb

    def values(self, x: jax.Array) -> jax.Array:
        """Return the parent basis and mode-specific variations of each ion."""
        pair, ion = self.pair, self.ion
        a = jax.vmap(self.core.determinants)(x[pair.rows]) * pair.signs[:, None]
        b = jax.vmap(self.cation.determinants)(x[ion.rows]) * ion.signs[:, None]
        av, bv = a.sum(1), b.sum(1)

        base = jnp.concatenate(
            (
                pair.source(x),
                pair.features(x, pair.condition(x, av), self.net.params),
                ion.contract(x, self.axes, bv),
            )
        )
        fa, fb = self.active_factors(x)
        features = jax.vmap(
            lambda y: radial_readout(y, self.net.atoms, self.net.charges)
        )
        da = fa.T @ a
        db = fb.T @ b
        ra = (fa * av[:, None]).T @ features(x[pair.rows])
        rb = (fb * bv[:, None]).T @ features(x[ion.rows])
        blocks = [base, da.ravel(), db.ravel(), ra.ravel(), rb.ravel()]
        if self.coupling:
            cross = jax.vmap(
                lambda u, v: coupling_readout(u, v, self.net.atoms, self.net.charges)
            )
            ca = (fa * av[:, None]).T @ cross(x[pair.active], x[pair.rows])
            cb = (fb * bv[:, None]).T @ cross(x[:, None], x[ion.rows])
            blocks.extend((ca.ravel(), cb.ravel()))
        return jnp.concatenate(blocks)
