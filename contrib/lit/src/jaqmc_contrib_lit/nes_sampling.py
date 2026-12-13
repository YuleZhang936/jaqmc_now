# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent, single-configuration inference for frozen NES ensembles."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg
from scipy.special import gammaincinv
from scipy.stats import qmc

from jaqmc_contrib_lit.config import ResponseConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_projection import nes_projection
from jaqmc_contrib_lit.nes_training import initial_positions
from jaqmc_contrib_lit.sampling import (
    Chains,
    Density,
    Guide,
    batched,
    metropolis_kernel,
)


@dataclass
class GroundRoot:
    energy: float
    coefficients: np.ndarray
    center: np.ndarray
    energies: np.ndarray
    spins: np.ndarray
    condition: float
    radial_coefficients: np.ndarray | None = None
    initial_energy: float | None = None


def atomic_sobol(
    net: NESNetwork, rng: np.random.Generator, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate two-electron atoms with a scrambled core and diffuse mixture.

    Returns:
        Electron positions and the log of the full exchange-symmetric density.
    """
    seed = int(rng.integers(2**32))
    u = qmc.Sobol(7, scramble=True, seed=seed).random_base2((count - 1).bit_length())
    u = u[:count]
    # A normalized spatial exponential has a Gamma(3) radial distribution.
    branches = 8 if net.radial else 4
    rates = 2 * float(net.charges[0]) / 2.0 ** np.arange(branches)
    branch = (2 * branches * u[:, 0]).astype(int)
    decay = np.column_stack((np.full(count, rates[0]), rates[branch % branches]))
    radius = gammaincinv(3, np.maximum(u[:, 1:3], np.finfo(float).eps)) / decay
    radius[branch >= branches] = radius[branch >= branches, ::-1]
    cosine = 2 * u[:, 3:5] - 1
    phi = 2 * np.pi * u[:, 5:]
    sine = np.sqrt(1 - cosine**2)
    unit = np.stack((sine * np.cos(phi), sine * np.sin(phi), cosine), axis=-1)
    x = radius[:, :, None] * unit + np.asarray(net.atoms[0])
    density = rates**3 * np.exp(-radius[:, :, None] * rates) / (8 * np.pi)
    core = density[:, :, 0]
    diffuse = density.mean(axis=2)
    logq = np.log((core[:, 0] * diffuse[:, 1] + core[:, 1] * diffuse[:, 0]) / 2)
    return x, logq


def _ground_eigensystem(
    s: np.ndarray, h: np.ndarray, projection: str
) -> tuple[np.ndarray, np.ndarray, float]:
    if projection == "none":
        condition = np.linalg.cond(s)
        if condition * np.finfo(float).eps >= 1:
            raise ValueError("Unresolved raw NES overlap")
        energies, u = linalg.eigh((h + h.T) / 2, s)
    else:
        # Projection can annihilate a whole state or make two states identical.
        values, vectors = linalg.eigh(s)
        keep = values > np.finfo(float).eps * len(s) * values[-1]
        if not keep.any():
            raise ValueError("Empty projected NES ground space")
        condition = values[-1] / values[keep][0]
        basis = vectors[:, keep] / np.sqrt(values[keep])
        reduced = basis.T @ h @ basis
        energies, rotation = linalg.eigh((reduced + reduced.T) / 2)
        u = basis @ rotation
    return energies, u, condition


def infer_ground(
    net: NESNetwork,
    p: dict,
    opt: ResponseConfig,
    guide: Guide,
    rng: np.random.Generator,
) -> GroundRoot:
    """Infer the lowest physical root of the target spin in the ground sector.

    Returns:
        Physical ground coefficients, dipole center and root diagnostics.

    Raises:
        ValueError: The state overlap or target spin sector is unresolved.
    """

    def target(
        params: dict, center: jax.Array, norms: jax.Array, x: jax.Array
    ) -> tuple:
        states = jax.vmap(net.states, (None, 0))(params, x)
        return jnp.log((states**2).sum(1)), guide._logpdf(
            x, jnp, jax.scipy.special.logsumexp
        )

    def fields(x: jax.Array) -> tuple:
        def psi(r: jax.Array) -> jax.Array:
            even = net.frozen_amplitudes(p, r, derivatives=False)[0]
            if net.radial:
                return jnp.concatenate((even, net.radial.ground(r - net.atoms[0])))
            return even

        v, w = net.action(psi, x)
        return v, w, net.spin_squared(psi, x, v)

    if net.opt.integration == "atomic_sobol":
        x, logq = atomic_sobol(net, rng, opt.fit_samples)
    else:
        chains = Chains(guide, rng, opt.chains)
        chains.x = initial_positions(net, rng, opt.chains)
        x, logq = chains.draw(
            Density(np.zeros(3), np.ones(net.opt.states)),
            guide,
            p,
            metropolis_kernel(target),
            opt.fit_samples,
            opt,
        )
    scale = np.exp(-logq[:, None] / 2) / np.sqrt(len(x))
    v, w, spin = (
        col * scale for col in batched(jax.jit(jax.vmap(fields)), x, opt.batch_size)
    )
    overlap, action = v.T @ v, v.T @ w
    n = net.opt.states
    s, h = overlap[:n, :n], action[:n, :n]
    energies, u, condition = _ground_eigensystem(s, h, net.opt.projection)
    spins = (u * ((v[:, :n].T @ spin[:, :n]) @ u)).sum(0)
    target_spin = net.spin_target * (net.spin_target + 1)
    roots = np.flatnonzero(abs(spins - target_spin) < net.spin_target + 1)
    if not roots.size:
        raise ValueError("No NES root resolved in the target spin sector")
    i = roots[0]
    g2 = (v[:, :n] @ u[:, i]) ** 2
    center = g2 @ x.sum(1) / g2.sum()
    if net.opt.projection == "singlet_odd":
        # A sampled center would inject a spurious even component in the source.
        center = net.ne * np.asarray(net.atoms[0])
    root = GroundRoot(energies[i], u[:, i], center, energies, spins, condition)
    if net.radial:
        # Only the selected NES ground mixes with the even tail correction.
        transform = linalg.block_diag(
            root.coefficients[:, None], np.eye(len(net.radial.even))
        )
        refined = nes_projection(
            transform.T @ overlap @ transform,
            transform.T @ action @ transform,
            1,
            net.opt.rank_tolerance,
        )
        root.initial_energy = root.energy
        root.energy = refined.energy[0]
        root.radial_coefficients = refined.vectors[:, 0]
    return root


class NESFields:
    """The frozen ground, centered sources and selected orbital derivatives."""

    def __init__(
        self,
        net: NESNetwork,
        p: dict,
        root: GroundRoot,
        axes: tuple[int, ...],
        second: np.ndarray | None = None,
    ) -> None:
        self.net = net
        self.p = p
        self.root = root
        self.axes = jnp.asarray(axes)
        self.second = None if second is None else jnp.asarray(second)
        self.values_batch = jax.jit(jax.vmap(self.values))
        self.fields_batch = jax.jit(jax.vmap(self.fields))

    def values(self, x: jax.Array) -> jax.Array:
        if self.net.radial:
            psi, states = self.net.frozen_amplitudes(self.p, x, derivatives=False)
            extra = self.net.radial.response(x - self.net.atoms[0], self.axes)
            return self.with_sources(psi, x, jnp.concatenate((states, extra)))
        psi, columns = self.net.frozen_amplitudes(self.p, x, self.second)
        return self.with_sources(psi, x, columns)

    def pilot_values(self, x: jax.Array) -> jax.Array:
        """Return the ground, sources and original states for the pilot density."""
        psi, states = self.net.frozen_amplitudes(self.p, x, derivatives=False)
        return self.with_sources(psi, x, states)

    def with_sources(
        self, psi: jax.Array, x: jax.Array, columns: jax.Array
    ) -> jax.Array:
        g = psi @ self.root.coefficients
        if self.net.radial:
            coeff = self.root.radial_coefficients
            if coeff is None:
                raise ValueError("Missing radial ground correction")
            g = coeff[0] * g + self.net.radial.ground(x - self.net.atoms[0]) @ coeff[1:]
        source = (self.root.center - x.sum(0))[self.axes] * g
        return jnp.concatenate((g[None], source, columns))

    def fields(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # Differentiate the whole product, including the approximate-ground defect.
        v, hv = self.net.action(self.values, x)
        spin = self.net.spin_squared(self.values, x, v)
        return v, hv - self.root.energy * v, spin


class NESPool:
    """One fixed mixture shared by independent integration and validation draws."""

    def __init__(
        self,
        fields: NESFields,
        opt: ResponseConfig,
        guide: Guide,
        rng: np.random.Generator,
        *,
        pilot: bool = False,
    ) -> None:
        self.fields = fields
        self.opt = opt
        self.guide = guide
        self.rng = rng
        self.density: Density | None = None
        if fields.net.opt.integration == "atomic_sobol":
            return
        x = guide.sample(rng, opt.presamples)
        values = (
            jax.jit(jax.vmap(fields.pilot_values)) if pilot else fields.values_batch
        )
        (raw,) = batched(values, x, opt.batch_size)
        raw *= np.exp(-guide.logpdf(x)[:, None] / 2)
        norms = np.einsum("ij,ij->j", raw, raw) / len(x)
        if not np.isfinite(norms).all() or np.any(norms[: 1 + len(fields.axes)] <= 0):
            raise ValueError("Unresolved NES ground or dipole norm")
        if pilot:
            ns = len(fields.axes)
            norms[1 : ns + 1] *= ns
            norms[ns + 1 :] *= fields.net.opt.states
        else:
            norms[1:] *= np.count_nonzero(norms[1:])
        self.density = Density(fields.root.center, np.where(norms > 0, norms, np.inf))
        tail = fields.net.opt.tail_weight

        def target(
            params: dict, center: jax.Array, scales: jax.Array, x: jax.Array
        ) -> tuple:
            v = values(x)
            logq = jnp.log((v**2 / scales).sum(1))
            logg = guide._logpdf(x, jnp, jax.scipy.special.logsumexp)
            if tail:
                logq = jnp.logaddexp(logq, np.log(tail) + logg)
            return logq, logg

        self.kernels = metropolis_kernel(target)

    def positions(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Return fresh configurations and their actual unnormalized log density."""
        opt = self.opt
        if self.density is None:
            return atomic_sobol(self.fields.net, self.rng, count)
        chains = Chains(
            self.guide, np.random.default_rng(self.rng.integers(2**63)), opt.chains
        )
        chains.x = initial_positions(self.fields.net, chains.rng, opt.chains)
        return chains.draw(self.density, self.guide, {}, self.kernels, count, opt)

    def draw(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x, logq = self.positions(count)
        v, w, spin = batched(self.fields.fields_batch, x, self.opt.batch_size)
        weight = np.exp(-logq / 2)
        den = linalg.norm(v[:, 0] * weight)
        if not np.isfinite(den) or den <= 0:
            raise FloatingPointError("Unresolved frozen ground normalization")
        for a in (v, w, spin):
            a[:] *= (weight / den)[:, None]
        return v, w, spin, x
