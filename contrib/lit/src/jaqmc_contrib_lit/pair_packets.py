# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""An active pair coupled to a neural wavefunction of the residual dication."""

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc_contrib_lit.fermi_packets import FermiPacketFields, FermiPackets
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.sampling import batched


class PairFields(FermiPacketFields):
    """Antisymmetrize a neural pair against a correlated (N-2)-electron state."""

    def __init__(
        self,
        net: FermiPackets,
        center: np.ndarray,
        axes: tuple[int, ...],
        spectator: Ground,
    ) -> None:
        super().__init__(net, center, axes)
        up, down = net.spins
        if up != down or up < 2:
            raise ValueError(
                "A dication requires a closed shell with at least four electrons"
            )
        if (
            spectator.system.electron_spins != (up - 1, down - 1)
            or not np.array_equal(spectator.data.charges, net.charges)
            or not np.allclose(spectator.data.atoms, net.atoms, rtol=0, atol=1e-10)
        ):
            raise ValueError(
                "Dication must match the parent and remove one electron per spin"
            )
        self.spectator = spectator
        n = np.arange(up + down)
        self.rows = jnp.asarray(
            [n[(n != i) & (n != j + up)] for i in range(up) for j in range(down)]
        )
        self.signs = jnp.asarray((-1) ** np.indices((up, down)).sum(0).ravel())
        if not net.radial.paired:
            raise ValueError("A dication requires a paired coordinate layer")
        self.pair = net.radial

    def minors(self, x: jax.Array) -> jax.Array:
        """Return signed amplitudes in the same pair order as the coordinate layer."""
        return self.signs * jax.vmap(self.spectator.amplitude)(x[self.rows])

    def source(self, x: jax.Array) -> jax.Array:
        """Return the centered source with the neutral amplitude."""
        g = self.net.ground.amplitude(x)
        return jnp.concatenate((g[None], (self.center - x.sum(0))[self.axes] * g))

    def values(self, x: jax.Array) -> jax.Array:
        f = self.pair.evaluate(x, self.minors(x), self.axes, params=self.net.params)
        return jnp.concatenate((self.source(x), f))

    def product_fields(
        self, params: jax.Array, sample: tuple
    ) -> tuple[jax.Array, jax.Array]:
        """Return pair fields using disjoint active and spectator coordinates."""
        x, v, w = sample

        def values(y: jax.Array) -> jax.Array:
            return self.pair.evaluate(y, v, self.axes, params=params)

        f = values(x)

        def second(d: jax.Array) -> jax.Array:
            return jax.jvp(lambda y: jax.jvp(values, (y,), (d,))[1], (x,), (d,))[1]

        lap = jax.vmap(second)(jnp.eye(x.size).reshape(x.size, *x.shape)).sum(0)
        return f, self.pair.evaluate(x, w, self.axes, params=params) - lap / 2

    def pilot(
        self, x: np.ndarray, logq: np.ndarray, batch_size: int
    ) -> tuple[jax.Array, jax.Array, tuple]:
        """Return source and spectator fields, including the full potential."""

        def fixed(y: jax.Array) -> tuple:
            return self.net.action(
                lambda r: jnp.concatenate((self.source(r), self.minors(r))), y
            )

        v, w = batched(jax.jit(jax.vmap(fixed)), x, batch_size)
        weight = np.exp(-0.5 * logq)
        weight /= np.linalg.norm(v[:, 0] * weight)
        v *= weight[:, None]
        w *= weight[:, None]
        ns = len(self.axes) + 1
        source = jnp.asarray(v[:, 1:ns])
        action = jnp.asarray(w[:, 1:ns])

        return source, action, tuple(map(jnp.asarray, (x, v[:, ns:], w[:, ns:])))
