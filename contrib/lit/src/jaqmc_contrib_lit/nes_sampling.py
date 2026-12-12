# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent, single-configuration inference for frozen NES ensembles."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.config import ResponseConfig
from jaqmc_contrib_lit.nes import NESNetwork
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


def infer_ground(
    net: NESNetwork,
    p: dict,
    opt: ResponseConfig,
    guide: Guide,
    rng: np.random.Generator,
) -> GroundRoot:
    """Infer the lowest physical root of the target spin from the raw state mixture.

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
            return net.states(p, r)

        v, w = net.action(psi, x)
        return v, w, net.spin_squared(psi, x, v)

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
    s, h = v.T @ v, v.T @ w
    condition = np.linalg.cond(s)
    if condition * np.finfo(float).eps >= 1:
        raise ValueError("Unresolved raw NES overlap")
    energies, u = linalg.eigh((h + h.T) / 2, s)
    spins = (u * ((v.T @ spin) @ u)).sum(0)
    target_spin = net.spin_target * (net.spin_target + 1)
    roots = np.flatnonzero(abs(spins - target_spin) < net.spin_target + 1)
    if not roots.size:
        raise ValueError("No NES root resolved in the target spin sector")
    i = roots[0]
    g2 = (v @ u[:, i]) ** 2
    center = g2 @ x.sum(1) / g2.sum()
    return GroundRoot(energies[i], u[:, i], center, energies, spins, condition)


class NESFields:
    """The frozen ground, centered sources and all orbital derivative columns."""

    def __init__(
        self, net: NESNetwork, p: dict, root: GroundRoot, axes: tuple[int, ...]
    ) -> None:
        self.net = net
        self.p = p
        self.root = root
        self.axes = jnp.asarray(axes)
        self.values_batch = jax.jit(jax.vmap(self.values))
        self.fields_batch = jax.jit(jax.vmap(self.fields))

    def values(self, x: jax.Array) -> jax.Array:
        psi, columns = self.net.amplitudes(self.p, x)
        g = psi @ self.root.coefficients
        source = (self.root.center - x.sum(0))[self.axes] * g
        return jnp.concatenate((g[None], source, columns))

    def fields(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        # Differentiate the whole product, including the approximate-ground defect.
        v, hv = self.net.action(self.values, x)
        spin = self.net.spin_squared(self.values, x, v)
        return v, hv - self.root.energy * v, spin


class NESPool:
    """One fixed mixture shared by independent integration and validation chains."""

    def __init__(
        self,
        fields: NESFields,
        opt: ResponseConfig,
        guide: Guide,
        rng: np.random.Generator,
    ) -> None:
        self.fields = fields
        self.opt = opt
        self.guide = guide
        self.rng = rng
        x = guide.sample(rng, opt.presamples)
        (raw,) = batched(fields.values_batch, x, opt.batch_size)
        norms = ((raw * np.exp(-guide.logpdf(x)[:, None] / 2)) ** 2).mean(0)
        if not np.isfinite(norms).all() or np.any(norms[: 1 + len(fields.axes)] <= 0):
            raise ValueError("Unresolved NES ground or dipole norm")
        norms[1:] *= np.count_nonzero(norms[1:])
        self.density = Density(fields.root.center, np.where(norms > 0, norms, np.inf))
        tail = fields.net.opt.tail_weight

        def target(
            params: dict, center: jax.Array, scales: jax.Array, x: jax.Array
        ) -> tuple:
            v = fields.values_batch(x)
            logq = jnp.log((v**2 / scales).sum(1))
            logg = guide._logpdf(x, jnp, jax.scipy.special.logsumexp)
            if tail:
                logq = jnp.logaddexp(logq, np.log(tail) + logg)
            return logq, logg

        self.kernels = metropolis_kernel(target)

    def draw(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        opt = self.opt
        chains = Chains(
            self.guide, np.random.default_rng(self.rng.integers(2**63)), opt.chains
        )
        chains.x = initial_positions(self.fields.net, chains.rng, opt.chains)
        x, logq = chains.draw(self.density, self.guide, {}, self.kernels, count, opt)
        v, w, spin = batched(self.fields.fields_batch, x, opt.batch_size)
        weight = np.exp(-logq / 2)
        den = linalg.norm(v[:, 0] * weight)
        if not np.isfinite(den) or den <= 0:
            raise FloatingPointError("Unresolved frozen ground normalization")
        for a in (v, w, spin):
            a[:] *= (weight / den)[:, None]
        return v, w, spin, x
