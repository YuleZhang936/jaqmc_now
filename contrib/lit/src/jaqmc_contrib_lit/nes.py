# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared two-stream NES amplitudes and their frozen orbital derivatives."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.wavefunction.input.atomic import MoleculeFeatures
from jaqmc_contrib_lit.config import NESConfig
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.nes_radial import RadialComplement, last_row_cofactors
from jaqmc_contrib_lit.network import CoulombHamiltonian, determinant


class NESNetwork(CoulombHamiltonian):
    """A shared trunk and independent spin-block orbitals for each state."""

    def __init__(self, opt: NESConfig, *, seed: int = 0) -> None:
        atoms = opt.system.atoms
        spins = opt.system.electron_spins
        if (
            min(spins) < 0
            or sum(spins) < 1
            or any(a.pp or a.charge != a.atomic_number for a in atoms)
        ):
            raise ValueError("NES requires physical all-electron molecular charges")
        super().__init__(
            spins,
            jnp.array([a.coords for a in atoms], dtype=float),
            jnp.array([a.charge for a in atoms], dtype=float),
        )
        self.opt = opt
        self.center = jnp.average(self.atoms, axis=0, weights=self.charges)
        self.radial: RadialComplement | PacketNetwork | None = (
            RadialComplement(self.atoms, self.charges, self.spins, opt.radial_order)
            if opt.radial_order
            else None
        )
        if opt.packet_width:
            self.radial = PacketNetwork(
                self.atoms, self.charges, spins, opt.packet_width, seed
            )
        self.features = MoleculeFeatures()
        self.channels = [slice(0, spins[0]), slice(spins[0], self.ne)]
        self.channels = [s for s in self.channels if s.stop > s.start]
        self.spin_target = abs(spins[0] - spins[1]) / 2

    def initialize(self, rng: np.random.Generator) -> dict:
        opt = self.opt

        def linear(n: int, m: int) -> tuple[jax.Array, jax.Array]:
            return jnp.asarray(rng.normal(size=(n, m)) / np.sqrt(n)), jnp.zeros(m)

        single, pair = [], []
        one, two = 4 * len(self.atoms), 4
        for layer in range(opt.layers):
            single.append(linear(one + len(self.channels) * (one + two), opt.width))
            if layer + 1 < opt.layers:
                pair.append(linear(two, opt.pair_width))
            one, two = opt.width, opt.pair_width
        shape = (opt.states, opt.determinants, self.ne)
        return dict(
            single=tuple(single),
            pair=tuple(pair),
            weight=jnp.asarray(rng.normal(size=(*shape, one + 1)) / np.sqrt(one + 1)),
            pi=jnp.ones((*shape, len(self.atoms))),
            log_decay=jnp.zeros((*shape, len(self.atoms))),
        )

    def orbital_factors(
        self, p: dict, x: jax.Array
    ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """Return shared features with bias and each spin's row-specific envelopes."""
        features = self.features(x, self.atoms)
        h, pair = features["ae_features"], features["ee_features"]
        off_diagonal = 1 - jnp.eye(self.ne)[:, :, None]

        def layer(inp: jax.Array, prev: jax.Array, weights: tuple) -> jax.Array:
            kernel, bias = weights
            out = jnp.tanh(inp @ kernel + bias)
            return out + prev if out.shape == prev.shape else out

        for i, weights in enumerate(p["single"]):
            mean = [jnp.broadcast_to(h[s].mean(0), h.shape) for s in self.channels]
            neighbors = [pair[:, s].mean(1) for s in self.channels]
            h = layer(jnp.concatenate([h, *mean, *neighbors], axis=1), h, weights)
            if i < len(p["pair"]):
                pair = layer(pair, pair, p["pair"][i]) * off_diagonal
        h = jnp.column_stack((h, jnp.ones(self.ne)))
        return h, self.envelopes(p, features["r_ae"])

    def envelopes(
        self, p: dict, radius: jax.Array, scale: float | jax.Array = 1.0
    ) -> tuple[jax.Array, ...]:
        """Return spin-block envelopes with a common decay multiplier."""
        envelopes = []
        for s in self.channels:
            radial = radius[s]
            decay = scale * jnp.exp(p["log_decay"][:, :, s])
            env = (
                p["pi"][:, :, s, None, :] * jnp.exp(-decay[..., None, :] * radial)
            ).sum(-1)
            envelopes.append(env)
        return tuple(envelopes)

    def orbital_blocks(
        self, weight: jax.Array, h: jax.Array, envelopes: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, ...]:
        return tuple(
            env * (weight[:, :, s] @ h[s].T)
            for s, env in zip(self.channels, envelopes, strict=True)
        )

    def orbitals(self, p: dict, x: jax.Array) -> tuple[jax.Array, ...]:
        """Return blocks with axes state, determinant, orbital, electron."""
        return self.orbital_blocks(p["weight"], *self.orbital_factors(p, x))

    def states(self, p: dict, x: jax.Array) -> jax.Array:
        return self.combine(self.orbitals(p, x))

    def combine(self, blocks: tuple[jax.Array, ...]) -> jax.Array:
        terms = jnp.ones((self.opt.states, self.opt.determinants))
        for block in blocks:
            terms = terms * determinant(block)
        return terms.sum(1)

    def second_indices(self) -> np.ndarray:
        """Return indices (state, determinant, row i, row j, feature mu, feature nu)."""
        width = self.opt.width + 1
        i, j = np.triu_indices(self.ne, 1)
        a, k, pair, mu, nu = np.indices(
            (self.opt.states, self.opt.determinants, len(i), width, width),
            dtype=np.int32,
        ).reshape(5, -1)
        return np.column_stack((a, k, i[pair], j[pair], mu, nu)).astype(np.int32)

    def double_replacements(
        self,
        weight: jax.Array,
        h: jax.Array,
        envelopes: tuple[jax.Array, ...],
        indices: jax.Array,
    ) -> jax.Array:
        """Return mixed amplitude derivatives from two distinct row replacements."""
        a, k, i, j, mu, nu = indices.T
        if self.spins == (1, 1):
            # Gather entries of the two-electron outer product before multiplying.
            up, down = envelopes
            return (up[a, k, 0, 0] * h[0, mu]) * (down[a, k, 0, 0] * h[1, nu])
        terms = jnp.ones(len(indices))
        for s, env in zip(self.channels, envelopes, strict=True):
            rows = jnp.arange(s.start, s.stop)
            block = (weight[:, :, s] @ h[s].T)[a, k]
            for row, feature in ((i, mu), (j, nu)):
                block = jnp.where(
                    (rows == row[:, None])[:, :, None],
                    h[s].T[feature, None, :],
                    block,
                )
            terms *= determinant(block * env[a, k])
        return terms

    def amplitudes(
        self, p: dict, x: jax.Array, second: jax.Array | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """Return raw states, all single replacements and requested double replacements.

        Each weight belongs to exactly one state. Differentiating the sum
        produces its state-specific derivative even when a determinant vanishes.
        """
        h, envelopes = self.orbital_factors(p, x)

        def summed(weight: jax.Array) -> tuple[jax.Array, jax.Array]:
            psi = self.combine(self.orbital_blocks(weight, h, envelopes))
            return psi.sum(), psi

        derivative, psi = jax.grad(summed, has_aux=True)(p["weight"])
        first = derivative.ravel()
        if second is None:
            return psi, first
        extra = self.double_replacements(p["weight"], h, envelopes, second)
        return psi, jnp.concatenate((first, extra))

    def spectator_minors(self, p: dict, x: jax.Array) -> jax.Array:
        """Return signed cofactors for the active spin blocks of the NES reference."""
        if max(self.spins) == 1:
            return jnp.ones(1, dtype=x.dtype)
        blocks = self.orbitals(p, x)
        if len(blocks) == 1:
            return last_row_cofactors(blocks[0][0, 0])
        up, down = blocks
        return jnp.outer(
            last_row_cofactors(up[0, 0]), last_row_cofactors(down[0, 0])
        ).ravel()

    def stretched_states(self, p: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return frozen states and sums of single diffuse column replacements."""
        h, envelopes = self.orbital_factors(p, x)
        blocks = self.orbital_blocks(p["weight"], h, envelopes)
        radius = jnp.linalg.norm(x[:, None] - self.atoms, axis=-1)

        def replace(scale: jax.Array) -> jax.Array:
            diffuse = self.orbital_blocks(
                p["weight"], h, self.envelopes(p, radius, scale)
            )
            # Multilinearity replaces one column at a time. No determinant inverse.
            return jax.jvp(self.combine, (blocks,), (diffuse,))[1]

        states = self.combine(blocks)
        extra = jax.vmap(replace)(jnp.asarray(self.opt.envelope_scales))
        return states, jnp.concatenate((states, extra.ravel()))

    def frozen_amplitudes(
        self,
        p: dict,
        x: jax.Array,
        second: jax.Array | None = None,
        *,
        derivatives: bool = True,
        stretch: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        """Return ground-sector states and response-sector columns.

        The pilot uses the original states in the response sector in place
        of derivatives. Training always uses the unprojected ensemble.
        """

        def evaluate(y: jax.Array) -> tuple[jax.Array, jax.Array]:
            if stretch:
                return self.stretched_states(p, y)
            if derivatives:
                return self.amplitudes(p, y, second)
            states = self.states(p, y)
            return states, states

        if self.opt.projection == "none":
            return evaluate(x)
        # In the (up, down) coordinate representation the singlet spatial
        # amplitude is symmetric under exchange of the two electron positions.
        pair = jnp.stack((x, x[::-1]))
        odd = self.opt.projection == "singlet_odd"
        if odd:
            pair = jnp.concatenate((pair, 2 * self.center - pair))
        psi, columns = jax.vmap(evaluate)(pair)
        ground = (psi[0] + psi[1]) / 2
        response = (columns[0] + columns[1]) / 2
        if odd:
            ground = (ground + (psi[2] + psi[3]) / 2) / 2
            response = (response - (columns[2] + columns[3]) / 2) / 2
        return ground, response

    def spin_squared(
        self, fun: Callable[[jax.Array], jax.Array], x: jax.Array, value: jax.Array
    ) -> jax.Array:
        result = (self.spin_target**2 + self.ne / 2) * value
        for i in range(self.spins[0]):
            for j in range(self.spins[0], self.ne):
                result = result - fun(x.at[i].set(x[j]).at[j].set(x[i]))
        return result

    def training_fields(self, p: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        def states(y: jax.Array) -> jax.Array:
            return self.states(p, y)

        psi, hpsi = self.action(states, x)
        if self.opt.spin_penalty:
            hpsi += self.opt.spin_penalty * self.spin_squared(states, x, psi)
        return psi, hpsi


def nes_energy(f: jax.Array, g: jax.Array) -> jax.Array:
    """Return the determinant-ensemble local energy for each joint walker."""
    return jnp.trace(jnp.linalg.solve(f, g), axis1=-2, axis2=-1)


def nes_score(f: jax.Array, local_energy: jax.Array) -> jax.Array:
    """Return the energy covariance gradient for the joint amplitude matrices."""
    centered = local_energy - local_energy.mean()
    inverse_t = jnp.linalg.solve(f.mT, jnp.broadcast_to(jnp.eye(f.shape[-1]), f.shape))
    return (2 / (len(f) - 1)) * centered[:, None, None] * inverse_t
