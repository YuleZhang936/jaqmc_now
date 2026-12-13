# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""An active pair coupled to a neural wavefunction of the residual dication."""

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc_contrib_lit.contact import displacement, spectator_values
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
        self.cutoff = net.opt.contact_radius

        self.active = jnp.asarray([(i, j + up) for i in range(up) for j in range(down)])
        self.rates = (
            jnp.asarray([1.0, 2.0, 4.0]) if net.opt.condition_pair else jnp.empty(0)
        )
        if self.rates.size:
            net.params = jnp.pad(net.params, ((0, 0), (0, len(self.rates))))

    def minors(self, x: jax.Array) -> jax.Array:
        """Return signed ion amplitudes and optional active-electron correlations."""
        core = self.signs * spectator_values(
            self.spectator, x, self.rows, self.net.spins[0], self.cutoff
        )
        return self.condition(x, core)

    def condition(self, x: jax.Array, core: jax.Array) -> jax.Array:
        """Return conditional amplitudes for a supplied signed ionic readout."""
        if not self.rates.size:
            return core
        d = jnp.linalg.norm(x[self.active][:, :, None] - x[self.rows][:, None], axis=-1)
        if self.cutoff:
            d += displacement(d, self.cutoff)
        log_j = -0.5 * jnp.exp(-d[..., None] * self.rates).sum((1, 2)) / self.rates
        return jnp.column_stack((core, core[:, None] * jnp.expm1(log_j))).ravel()

    def features(self, x: jax.Array, minors: jax.Array, params: jax.Array) -> jax.Array:
        """Return the contracted pair channels for each polarization."""
        if self.rates.size:
            params, mix = jnp.split(params, [self.pair.odd.shape[1]], axis=1)
            channels = minors.reshape(len(self.rows), -1)
            minors = channels[:, :1] + channels[:, 1:] @ mix.T
        return self.pair.evaluate(x, minors, self.axes, params=params)

    def source(self, x: jax.Array) -> jax.Array:
        """Return the centered source with the neutral amplitude."""
        g = self.net.ground.amplitude(x)
        return jnp.concatenate((g[None], (self.center - x.sum(0))[self.axes] * g))

    def values(self, x: jax.Array) -> jax.Array:
        f = self.features(x, self.minors(x), self.net.params)
        return jnp.concatenate((self.source(x), f))

    def product_fields(
        self, params: jax.Array, sample: tuple
    ) -> tuple[jax.Array, jax.Array]:
        """Return pair actions including the gradient of the conditioned ion."""
        x, v, w, *jac = sample

        def values(y: jax.Array) -> jax.Array:
            # Only the first derivative of the ion enters the cross term.
            # Its Laplacian and the full potential are already present in w.
            g = v + jnp.einsum("pij,ij->p", jac[0], y - x) if jac else v
            return self.features(y, g, params)

        f = values(x)

        def second(d: jax.Array) -> jax.Array:
            return jax.jvp(lambda y: jax.jvp(values, (y,), (d,))[1], (x,), (d,))[1]

        lap = jax.vmap(second)(jnp.eye(x.size).reshape(x.size, *x.shape)).sum(0)
        return f, self.features(x, w, params) - lap / 2

    def pilot(
        self, x: np.ndarray, logq: np.ndarray, batch_size: int
    ) -> tuple[jax.Array, jax.Array, tuple]:
        """Return source and spectator fields, including the full potential."""

        def fixed(y: jax.Array) -> tuple:
            v, w = self.net.action(
                lambda r: jnp.concatenate((self.source(r), self.minors(r))), y
            )

            if self.rates.size or self.cutoff:
                return v, w, jax.jacfwd(self.minors)(y)
            return v, w

        v, w, *jac = batched(jax.jit(jax.vmap(fixed)), x, batch_size)
        weight = np.exp(-0.5 * logq)
        weight /= np.linalg.norm(v[:, 0] * weight)
        v *= weight[:, None]
        w *= weight[:, None]
        ns = len(self.axes) + 1
        source = jnp.asarray(v[:, 1:ns])
        action = jnp.asarray(w[:, 1:ns])

        if jac:
            jac[0] *= weight[:, None, None, None]
        return source, action, tuple(map(jnp.asarray, (x, v[:, ns:], w[:, ns:], *jac)))
