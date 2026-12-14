# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Antisymmetrized long-range dipole motion coupled to a residual ion."""

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc_contrib_lit.config import GroundStateConfig, PacketConfig, ResponseConfig
from jaqmc_contrib_lit.contact import displacement, spectator_values
from jaqmc_contrib_lit.ground import Ground, load_ground
from jaqmc_contrib_lit.nes_packets import PacketNetwork
from jaqmc_contrib_lit.nes_projection import action_ordered_projection, nes_projection
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.sampling import batched


def removal_order(pairs: int) -> tuple[jax.Array, jax.Array]:
    """Return spectator indices with the majority spin first and exchange signs."""
    a, b = np.arange(pairs), np.arange(pairs, 2 * pairs)
    rows = jnp.asarray(
        [np.r_[b, a[a != i]] for i in a] + [np.r_[a, b[b != i]] for i in b]
    )
    return rows, jnp.asarray(np.tile((-1) ** a, 2))


class IonicChannels:
    """One outgoing electron and a common ion in a closed-shell parent."""

    def __init__(self, parent: CoulombHamiltonian, opt: PacketConfig) -> None:
        up, down = parent.spins
        if up != down and parent.ne != 1:
            raise ValueError("Ion channels require one electron or a closed shell")
        self.count = opt.ion_modes
        self.cutoff = opt.contact_radius
        self.width = opt.ion_width
        self.conditioned = opt.condition_ion
        self.polarized = opt.polarize_ion
        if (self.conditioned or self.polarized) and (parent.ne < 2 or not self.width):
            raise ValueError("A conditioned ion needs a spectator and local features")
        self.center = jnp.average(parent.atoms, weights=parent.charges, axis=0)
        self.polar = parent.atoms.mean(0) - self.center
        self.heterogeneous = bool(jnp.linalg.norm(self.polar) > 1e-10)
        self.ion: Ground | None = None
        self.parent = parent
        self.energy = 0.0
        self.k = jnp.empty(0)
        self.coeff = jnp.empty(0)
        self.branches = 8
        self.compact: PacketNetwork | None = None
        if parent.ne > 2:
            if not opt.ion_checkpoint:
                raise ValueError("Provide lit.packet.ion_checkpoint for the cation")
            ion = load_ground(GroundStateConfig(checkpoint_path=opt.ion_checkpoint))
            if (
                ion.system.electron_spins != (up, down - 1)
                or not np.array_equal(ion.data.charges, parent.charges)
                or not np.allclose(ion.data.atoms, parent.atoms, rtol=0, atol=1e-10)
            ):
                raise ValueError(
                    "Cation must match the parent geometry and remove one down electron"
                )
            self.ion = ion
            self.energy = ion.energy
        elif opt.ion_checkpoint:
            raise ValueError("The zero- or one-electron ion needs no checkpoint")
        if parent.ne > 1:
            self.rows, self.signs = removal_order(up)

    def fit(
        self,
        opt: ResponseConfig,
        rng: np.random.Generator,
        seed: int,
        ground_energy: float,
        z: np.ndarray,
    ) -> dict:
        """Return the ion state and the radial grid used for all response shifts."""
        parent = self.parent
        if self.width:
            self.compact = PacketNetwork(
                parent.atoms,
                parent.charges,
                (1, 0),
                self.width,
                seed,
                environment=True,
            )
            self.compact.scale = jnp.asarray(1.0)
        if parent.ne == 1:
            i, j = np.tril_indices(len(parent.atoms), -1)
            self.energy = float(
                (
                    parent.charges[i]
                    * parent.charges[j]
                    / jnp.linalg.norm(parent.atoms[i] - parent.atoms[j], axis=1)
                ).sum()
            )
        elif parent.ne == 2:
            one = CoulombHamiltonian((1, 0), parent.atoms, parent.charges)
            self.scalar = PacketNetwork(
                one.atoms, one.charges, one.spins, 192, seed, environment=True
            )
            x, logq = molecular_sobol(one, rng, opt.fit_samples)

            def fields(y: jax.Array) -> tuple[jax.Array, jax.Array]:
                return one.action(lambda r: self.scalar.evaluate(r, jnp.ones(1)), y)

            v, w = batched(jax.jit(jax.vmap(fields)), x, opt.batch_size)
            weight = np.exp(-logq[:, None] / 2) / np.sqrt(len(x))
            v *= weight
            w *= weight
            action = v.T @ w
            model = nes_projection(v.T @ v, action, 1, 1e-11)
            defect = w - model.energy[0] * v
            model = action_ordered_projection(model, action, defect.T @ defect)
            self.coeff = jnp.asarray(model.vectors[:, 0])
            self.energy = model.energy[0]

        # Include the free momenta across the band plus a buffer for compact motion.
        threshold = self.energy - ground_energy
        kmax = np.sqrt(2 * max(0.0, z[-1].real - threshold)) + 0.1
        self.radius = np.pi * self.count / kmax
        self.k = jnp.arange(1, self.count + 1) * kmax / self.count
        self.branches = max(
            8, int(np.ceil(np.log2(self.radius * float(parent.charges.max()))))
        )
        return dict(
            ion_energy=self.energy,
            ion_threshold=threshold,
            ion_radius=self.radius,
            ion_coefficients=np.asarray(self.coeff),
            ion_momenta=np.asarray(self.k),
            ion_branches=self.branches,
            ion_features=np.asarray(self.compact.odd) if self.compact else np.empty(0),
        )

    def spectators(self, x: jax.Array) -> jax.Array:
        """Return the cation amplitude for each removal with the exchange sign."""
        if self.parent.ne == 1:
            return jnp.ones(1)
        if self.ion is not None:
            return self.signs * spectator_values(
                self.ion, x, self.rows, self.parent.spins[0], self.cutoff
            )
        return self.signs * jax.vmap(
            lambda y: self.scalar.evaluate(y, jnp.ones(1)) @ self.coeff
        )(x[self.rows])

    def evaluate(self, x: jax.Array, axes: jax.Array) -> jax.Array:
        """Return smooth compact radial waves in the open dipole channels."""
        return self.contract(x, axes, self.spectators(x))

    def contract(
        self, x: jax.Array, axes: jax.Array, spectator: jax.Array
    ) -> jax.Array:
        """Return ionic channels for a supplied signed cation readout."""
        r = x - self.center
        d = jnp.sqrt(1 + (r * r).sum(1))
        window = jnp.maximum(0, 1 - (d / self.radius) ** 8) ** 3
        envelope = spectator * window / d
        f = envelope[:, None] * jnp.sin(d[:, None] * self.k)
        p = (r[:, axes] / d[:, None]).T @ f
        columns = [p.ravel()]
        if self.heterogeneous:
            s = self.polar[axes, None] * f.sum(0)
            columns.append(s.ravel())
        if self.compact is not None:
            compact = self.compact
            local = jax.vmap(lambda y: compact.evaluate(y[None], jnp.ones(1), axes))(x)
            columns.append(spectator @ local)
            if self.polarized:
                field = r / d[:, None] ** 3
                alignment = (field * r[self.rows].sum(axis=1)).sum(axis=-1)
                columns.append((spectator * alignment) @ local)
            if self.conditioned:
                d = jnp.linalg.norm(x[:, None] - x[self.rows], axis=-1)
                if self.cutoff:
                    d += displacement(d, self.cutoff)
                correction = jnp.expm1(-0.5 * jnp.exp(-d).sum(axis=1))
                columns.append((spectator * correction) @ local)
        return jnp.concatenate(columns)
