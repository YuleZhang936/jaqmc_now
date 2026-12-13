# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""All-electron, trainable diffuse row replacements in a molecular FermiNet."""

from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc_contrib_lit.config import PacketConfig, ResponseConfig
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.nes_packets import (
    PacketNetwork,
    optimize_packets,
    packet_objective,
)
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import MolecularHamiltonian, determinant
from jaqmc_contrib_lit.sampling import batched


def _orbitals(
    model: FermiNetWavefunction, x: jax.Array, atoms: jax.Array
) -> tuple[jax.Array, jax.Array]:
    f = model.feature_layer(x, atoms)
    h, _ = model.backbone_layer(f["ae_features"], f["ee_features"])
    raw = model.orbital_layer(h)
    return raw * model.envelope_layer(f["ae_vec"], f["r_ae"]), raw


class FermiPackets(MolecularHamiltonian):
    """Spin-equivariant electron channels from a trained all-electron ground."""

    def __init__(self, ground: Ground, opt: PacketConfig, seed: int) -> None:
        super().__init__(ground)
        self.opt = opt
        self.radial = PacketNetwork(
            self.atoms,
            self.charges,
            self.spins if opt.pair_checkpoint else (1, 0),
            opt.packet_width,
            seed,
            environment=opt.environment,
            cusp=opt.cusp,
            perimetric=opt.perimetric,
            contact_radius=opt.contact_radius,
        )
        if opt.pair_checkpoint:
            # Valence decay is set by the screened charge. Start at unit
            # inverse length and optimize both exponents with the network.
            self.radial.scale = jnp.asarray(1.0)
            self.params = self.radial.odd
            return
        # Each response unit selects a linear combination of all determinants.
        mix = np.zeros((opt.packet_width, 1 + ground.model.ndets))
        split = len(self.radial.even)
        mix[:split, 0] = 1
        mix[split:, 1:] = 1
        self.params = jnp.column_stack((self.radial.odd, mix))

    def channels(self, x: jax.Array) -> jax.Array:
        """Return the ground and per-determinant amplitudes for each active row."""
        native, bare = cast(
            tuple[jax.Array, jax.Array],
            self.ground.model.apply(
                self.ground.params, x, self.atoms, method=_orbitals
            ),
        )
        g = determinant(native).sum()
        # Multilinearity is valid even on a node or underflowed orbital.

        def replace(i: jax.Array) -> jax.Array:
            return determinant(native.at[:, i].set(bare[:, i]))

        return jnp.column_stack(
            (jnp.full(self.ne, g), jax.vmap(replace)(jnp.arange(self.ne)))
        )

    def channel_fields(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return the frozen channels, shifted actions and active-row gradients."""
        v, w = self.action(self.channels, x)
        jac = jax.jacfwd(self.channels)(x)
        i = jnp.arange(self.ne)
        return v, w, jac[i, :, i, :]

    def dipole_center(
        self, opt: ResponseConfig, rng: np.random.Generator
    ) -> np.ndarray:
        """Return the total electronic position on an independent ground sample."""
        x, logq = molecular_sobol(
            self, rng, opt.fit_samples, paired=self.opt.pair_sampling
        )
        (amp,) = batched(jax.jit(jax.vmap(self.ground.amplitude)), x, opt.batch_size)
        mass = (amp * np.exp(-logq / 2)) ** 2
        return np.average(x.sum(1), axis=0, weights=mass)


class FermiPacketFields:
    """Learn one shared coordinate-dependent FermiNet readout across all shifts."""

    def __init__(
        self, net: FermiPackets, center: np.ndarray, axes: tuple[int, ...]
    ) -> None:
        self.net = net
        self.center = jnp.asarray(center)
        self.axes = jnp.asarray(axes)
        self.fields_batch = jax.jit(jax.vmap(self.fields))

    def radial(self, p: jax.Array, r: jax.Array) -> jax.Array:
        packet = self.net.radial
        return packet.evaluate(r[None], jnp.ones(1), self.axes, params=p).reshape(
            len(self.axes), -1
        )

    def values(self, x: jax.Array) -> jax.Array:
        p, mix = jnp.split(self.net.params, [self.net.radial.odd.shape[1]], axis=1)
        channels = self.net.channels(x)
        g = channels[0, 0]
        source = (self.center - x.sum(0))[self.axes] * g
        f = jax.vmap(self.radial, (None, 0))(p, x)
        extra = (f * (channels @ mix.T)[:, None, :]).sum(0)
        return jnp.concatenate((g[None], source, extra.ravel()))

    def fields(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        v, w = self.net.action(self.values, x)
        return v, w, self.net.spin_squared(self.values, x, v)

    def product_fields(
        self, params: jax.Array, sample: tuple
    ) -> tuple[jax.Array, jax.Array]:
        """Return response and action using the full kinetic product rule."""
        x, v, w, grad = sample
        p, mix = jnp.split(params, [self.net.radial.odd.shape[1]], axis=1)

        def one(r: jax.Array) -> tuple:
            def radial(y: jax.Array) -> jax.Array:
                return self.radial(p, y)

            def directional(d: jax.Array) -> tuple:
                def first(y: jax.Array) -> jax.Array:
                    return jax.jvp(radial, (y,), (d,))[1]

                return jax.jvp(first, (r,), (d,))

            df, second = jax.vmap(directional)(jnp.eye(3))
            return radial(r), df, second.sum(0)

        f, df, lap = jax.vmap(one)(x)
        gv = (v @ mix.T)[:, None, :]
        gw = (w @ mix.T)[:, None, :]
        cross = jnp.einsum("ijak,icj,kc->ak", df, grad, mix)
        extra = (gv * f).sum(0)
        action = (gw * f - 0.5 * gv * lap).sum(0) - cross
        return extra.ravel(), action.ravel()

    def pilot(
        self, x: np.ndarray, logq: np.ndarray, batch_size: int
    ) -> tuple[jax.Array, jax.Array, tuple]:
        """Return the source fields and the cached parts of the product rule."""
        v, w, grad = batched(jax.jit(jax.vmap(self.net.channel_fields)), x, batch_size)
        weight = np.exp(-0.5 * logq)
        weight /= np.linalg.norm(v[:, 0, 0] * weight)
        v *= weight[:, None, None]
        w *= weight[:, None, None]
        grad *= weight[:, None, None, None]
        dip = (np.asarray(self.center) - x.sum(1))[:, self.axes]
        source = jnp.asarray(v[:, 0, :1] * dip)
        action = jnp.asarray(w[:, 0, :1] * dip + grad[:, :, 0].sum(1)[:, self.axes])

        return source, action, tuple(map(jnp.asarray, (x, v, w, grad)))

    def train(self, z: np.ndarray, rng: np.random.Generator, batch_size: int) -> dict:
        """Return the response training record using cached channel derivatives."""
        opt = self.net.opt
        shifts = np.linspace(z[0].real, z[-1].real, opt.packet_shifts)
        result = dict(packet_initial=np.asarray(self.net.params), packet_omega=shifts)
        if not opt.packet_steps:
            return result
        x, logq = molecular_sobol(
            self.net, rng, opt.pilot_samples, paired=opt.pair_sampling
        )
        source, action, samples = self.pilot(x, logq, batch_size)

        def loss(p: jax.Array, samples: tuple) -> jax.Array:
            extra, h = jax.lax.map(
                lambda data: self.product_fields(p, data),
                samples,
                batch_size=batch_size,
            )
            return packet_objective(
                jnp.column_stack((source, extra)),
                jnp.column_stack((action, h)),
                source,
                jnp.asarray(shifts),
                float(z[0].imag),
                opt.rank_tolerance,
                ratio=opt.objective == "ratio",
            )

        self.net.params, history = optimize_packets(self.net.params, loss, samples, opt)
        result["packet_loss"] = history
        return result
