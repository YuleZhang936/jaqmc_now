# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""One scalar variational state and its dipole sources in real space."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc_contrib_lit.config import PacketConfig, ResponseConfig
from jaqmc_contrib_lit.fermi_packets import FermiPacketFields
from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.nes_projection import action_ordered_projection, nes_projection
from jaqmc_contrib_lit.nes_radial import last_row_cofactors
from jaqmc_contrib_lit.nes_sampling import molecular_sobol, weighted_fields
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.sampling import batched


@dataclass
class ScalarRoot:
    energy: float
    coefficients: np.ndarray
    center: np.ndarray


class PacketHamiltonian(CoulombHamiltonian):
    """Antisymmetrize an active neural pair against occupied spectator orbitals."""

    def __init__(self, opt: PacketConfig, seed: int) -> None:
        system = opt.system
        spins = system.electron_spins
        if (
            min(spins) < 0
            or sum(spins) < 1
            or system.pp
            or any(a.pp or a.charge != a.atomic_number for a in system.atoms)
        ):
            raise ValueError("Neural packets require an all-electron molecule")
        super().__init__(
            spins,
            jnp.array([a.coords for a in system.atoms], dtype=float),
            jnp.array([a.charge for a in system.atoms], dtype=float),
        )
        self.opt = opt
        self.radial = PacketNetwork(
            self.atoms,
            self.charges,
            spins,
            opt.packet_width,
            seed,
            environment=opt.environment,
            cusp=opt.cusp,
            perimetric=opt.perimetric,
        )
        self.core = jnp.empty((0, 0))

    def orbitals(self, x: jax.Array) -> jax.Array:
        """Return nucleus-centered Slater s and p channels for spectator rows."""
        shells = max(self.spins) - 1
        delta = x[:, None] - self.atoms
        radius = jnp.linalg.norm(delta, axis=-1)
        decay = self.charges[:, None] / jnp.arange(1, shells + 1)
        radial = jnp.exp(-radius[..., None] * decay)
        angular = jnp.concatenate((jnp.ones_like(radius[..., None]), delta), axis=2)
        return (radial[..., None] * angular[:, :, None]).reshape(len(x), -1)

    def fit_core(self, rng: np.random.Generator, opt: ResponseConfig) -> None:
        """Freeze the lowest one-electron orbitals shared by both spin blocks.

        Raises:
            ValueError: Too few independent orbitals for the spectator electrons.
        """
        count = max(self.spins) - 1
        if count == 0:
            return
        one = CoulombHamiltonian((1, 0), self.atoms, self.charges)
        x, logq = molecular_sobol(one, rng, opt.fit_samples)

        def fields(y: jax.Array) -> tuple[jax.Array, jax.Array]:
            return one.action(lambda r: self.orbitals(r)[0], y)

        v, h = batched(jax.jit(jax.vmap(fields)), x, opt.batch_size)
        weights = np.exp(-0.5 * logq[:, None]) / np.sqrt(len(x))
        v *= weights
        h *= weights
        model = nes_projection(v.T @ v, v.T @ h, 1, self.opt.rank_tolerance)
        if len(model.energy) < count:
            raise ValueError("Unresolved spectator orbitals")
        self.core = jnp.asarray(model.vectors[:, :count])

    def minors(self, x: jax.Array) -> jax.Array:
        """Return signed spectator minors for each choice of active electrons."""
        if max(self.spins) == 1:
            return jnp.ones(1, dtype=x.dtype)
        rows = (self.orbitals(x) @ self.core).T
        up, down = self.spins
        result = jnp.ones(1, dtype=x.dtype)
        for n, start in ((up, 0), (down, up)):
            if n > 1:
                block = jnp.vstack((rows[: n - 1, start : start + n], jnp.ones(n)))
                result = jnp.outer(result, last_row_cofactors(block)).ravel()
        return result

    def scalar(self, x: jax.Array) -> jax.Array:
        return self.radial.evaluate(x, self.minors(x))

    def fit_ground(self, rng: np.random.Generator, opt: ResponseConfig) -> ScalarRoot:
        """Fit the ground readout on a dedicated scramble and center the dipole.

        Returns:
            Lowest action-ordered Ritz state and its total electronic position.
        """
        self.fit_core(rng, opt)
        x, logq = molecular_sobol(
            self, rng, opt.fit_samples, paired=self.opt.pair_sampling
        )

        def fields(y: jax.Array) -> tuple[jax.Array, jax.Array]:
            return self.action(self.scalar, y)

        v, h = batched(jax.jit(jax.vmap(fields)), x, opt.batch_size)
        weights = np.exp(-0.5 * logq[:, None]) / np.sqrt(len(x))
        v *= weights
        h *= weights
        action = v.T @ h
        model = nes_projection(v.T @ v, action, 1, self.opt.rank_tolerance)
        defect = h - model.energy[0] * v
        root = action_ordered_projection(model, action, defect.T @ defect)
        coeff = root.vectors[:, 0]
        mass = (v @ coeff) ** 2
        center = mass @ x.sum(1) / mass.sum()
        # Enforce the exact center for inversion-symmetric scalar networks.
        if max(self.spins) == 1:
            positions = np.asarray(self.atoms - self.radial.center)
            charges = np.asarray(self.charges)
            distance = np.linalg.norm(positions[:, None] + positions, axis=-1)
            if np.all(((charges[:, None] == charges) & (distance < 1e-12)).any(1)):
                center = self.ne * np.asarray(self.radial.center)
        return ScalarRoot(root.energy[0], coeff, center)


class PacketFields:
    """The scalar state, its centered sources and the shared response layer."""

    def __init__(
        self, net: PacketHamiltonian, root: ScalarRoot, axes: tuple[int, ...]
    ) -> None:
        self.net = net
        self.root = root
        self.axes = jnp.asarray(axes)
        self.fields_batch = jax.jit(jax.vmap(self.fields))

    def packet_minors(self, x: jax.Array) -> jax.Array:
        return self.net.minors(x)

    def pilot_values(self, x: jax.Array) -> jax.Array:
        ground = self.net.scalar(x) @ self.root.coefficients
        source = (self.root.center - x.sum(0))[self.axes] * ground
        return jnp.concatenate((ground[None], source))

    def values(self, x: jax.Array) -> jax.Array:
        response = self.net.radial.evaluate(x, self.net.minors(x), self.axes)
        return jnp.concatenate((self.pilot_values(x), response))

    def fields(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        v, h = self.net.action(self.values, x)
        spin = self.net.spin_squared(self.values, x, v)
        return v, h - self.root.energy * v, spin


@dataclass
class PacketPool:
    """One fresh scrambled quadrature per coefficient fit or validation group."""

    fields: PacketFields | FermiPacketFields
    opt: ResponseConfig
    rng: np.random.Generator
    ion: IonicChannels | None = None

    def __post_init__(self) -> None:
        self.batch = self.fields.fields_batch
        if self.ion is None:
            return
        ion = self.ion
        fields = self.fields
        net = fields.net
        shift = fields.root.energy if isinstance(fields, PacketFields) else 0.0

        def values(x: jax.Array) -> jax.Array:
            return jnp.concatenate((fields.values(x), ion.evaluate(x, fields.axes)))

        def combined(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            v, w = net.action(values, x)
            return v, w - shift * v, net.spin_squared(values, x, v)

        self.batch = jax.jit(jax.vmap(combined))

    def draw(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        branches = self.ion.branches if self.ion else 8
        x, logq = molecular_sobol(
            self.fields.net,
            self.rng,
            count,
            branches=branches,
            paired=self.fields.net.opt.pair_sampling,
        )
        return weighted_fields(self.batch, x, logq, self.opt.batch_size)
