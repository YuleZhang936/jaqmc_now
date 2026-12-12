# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared two-stream NES amplitudes and their frozen orbital derivatives."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.wavefunction.input.atomic import MoleculeFeatures
from jaqmc_contrib_lit.config import NESConfig
from jaqmc_contrib_lit.network import CoulombHamiltonian, determinant


class NESNetwork(CoulombHamiltonian):
    """A shared trunk and independent spin-block orbitals for each state."""

    def __init__(self, opt: NESConfig) -> None:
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

    def orbitals(self, p: dict, x: jax.Array) -> tuple[jax.Array, ...]:
        """Return blocks with axes state, determinant, orbital, electron."""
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
        blocks = []
        for s in self.channels:
            radial = features["r_ae"][s]
            decay = jnp.exp(p["log_decay"][:, :, s])
            env = (
                p["pi"][:, :, s, None, :] * jnp.exp(-decay[..., None, :] * radial)
            ).sum(-1)
            blocks.append(env * (p["weight"][:, :, s] @ h[s].T))
        return tuple(blocks)

    def states(self, p: dict, x: jax.Array) -> jax.Array:
        terms = jnp.ones((self.opt.states, self.opt.determinants))
        for block in self.orbitals(p, x):
            terms = terms * determinant(block)
        return terms.sum(1)

    def amplitudes(self, p: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return raw states and all row replacements, including the bias.

        Each weight belongs to exactly one state. Differentiating the sum
        produces its state-specific derivative even when a determinant vanishes.
        """

        def summed(weight: jax.Array) -> tuple[jax.Array, jax.Array]:
            psi = self.states({**p, "weight": weight}, x)
            return psi.sum(), psi

        derivative, psi = jax.grad(summed, has_aux=True)(p["weight"])
        return psi, derivative.ravel()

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
