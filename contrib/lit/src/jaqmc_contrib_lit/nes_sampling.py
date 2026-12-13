# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent, single-configuration inference for frozen NES ensembles."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg
from scipy.special import gammaincinv, logsumexp
from scipy.stats import qmc

from jaqmc_contrib_lit.config import ResponseConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_projection import action_ordered_projection, nes_projection
from jaqmc_contrib_lit.nes_training import initial_positions
from jaqmc_contrib_lit.network import CoulombHamiltonian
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


def _draw_contacts(x: np.ndarray, atoms: np.ndarray, extra: np.ndarray) -> None:
    """Redraw one uniformly chosen electron near a nucleus or another electron."""
    n = x.shape[1]
    idx = np.flatnonzero(extra[:, 0] < 0.25)
    role = extra[idx, 0] * 4 * n
    j = role.astype(int)
    nucleus = role - j < 0.5
    other = (extra[idx, 1] * (n - 1)).astype(int)
    other += other >= j
    centers = atoms[(extra[idx, 1] * len(atoms)).astype(int)]
    origin = np.where(nucleus[:, None], centers, x[idx, other])
    r = -np.log1p(-np.maximum(extra[idx, 2], np.finfo(float).eps)) / 8
    cos = 2 * extra[idx, 3] - 1
    sin = np.sqrt(1 - cos**2)
    phi = 2 * np.pi * extra[idx, 4]
    unit = np.stack((sin * np.cos(phi), sin * np.sin(phi), cos), axis=-1)
    x[idx, j] = origin + r[:, None] * unit


def _paired_log_density(
    core: np.ndarray, val: np.ndarray, tail: np.ndarray
) -> np.ndarray:
    """Return the spin-marginalized pair density in log space."""
    up = core.shape[1] // 2
    broad = logsumexp((tail - core).reshape(-1, 2, up), axis=-1)
    compact = logsumexp((val - core).reshape(-1, 2, up), axis=-1)
    return core.sum(1) + logsumexp(broad + compact[:, ::-1], axis=1) - np.log(2 * up**2)


def _contact_log_density(
    x: np.ndarray,
    distances: np.ndarray,
    core: np.ndarray,
    val: np.ndarray,
    tail: np.ndarray,
) -> np.ndarray:
    """Return the full log proposal after mixing in short-range draws."""
    n = x.shape[1]
    base = _paired_log_density(core, val, tail)

    def kernel(r: np.ndarray) -> np.ndarray:
        return np.log(8 / (4 * np.pi)) - 8 * r - 2 * np.log(r)

    pairs = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
    pairs[:, np.arange(n), np.arange(n)] = np.inf
    nuclei = logsumexp(kernel(distances), axis=-1) - np.log(distances.shape[-1])
    electrons = logsumexp(kernel(pairs), axis=-1) - np.log(n - 1)
    partial = []
    for j in range(n):
        # Integrating out row j replaces each normalized one-body density
        # by one before the sum over the two valence assignments.
        mask = np.arange(n) == j
        partial.append(
            _paired_log_density(*(np.where(mask, 0.0, q) for q in (core, val, tail)))
        )
    contact = logsumexp(
        np.stack(partial, axis=1) + np.logaddexp(nuclei, electrons), axis=1
    )
    return np.logaddexp(base + np.log(0.75), contact - np.log(8 * n))


def molecular_sobol(
    net: CoulombHamiltonian,
    rng: np.random.Generator,
    count: int,
    *,
    branches: int = 8,
    paired: bool = False,
    contacts: bool = False,
    spectator_mix: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one diffuse electron and compact electrons around random nuclei.

    Returns:
        Positions and the log density marginalized over all nuclei, radial
        rates and assignments of the diffuse electron. Paired sampling also
        marginalizes an opposite-spin valence partner. With contacts, one
        quarter of draws redraw one electron with an exponential radius about
        a nucleus or another electron. With paired sampling each spectator
        independently follows the broader valence density with probability
        ``spectator_mix``. Each draw uses the full mixture.

    Raises:
        ValueError: Invalid mixture or incompatible closed-shell options.
    """
    n = net.ne
    up, down = net.spins
    if contacts and not paired:
        raise ValueError("Contact sampling requires paired sampling")
    if not 0 <= spectator_mix < 1 or (spectator_mix and not paired):
        raise ValueError("Expected a paired spectator mixture in [0, 1)")
    if paired and (up != down or up == 0):
        raise ValueError("Pair sampling requires a nonempty closed shell")
    seed = int(rng.integers(2**32))
    u = qmc.Sobol(4 * n + 1 + 5 * int(contacts), scramble=True, seed=seed).random_base2(
        (count - 1).bit_length()
    )[:count]
    atoms = np.asarray(net.atoms)
    extra = u[:, 1 + 4 * n :]
    u = u[:, : 1 + 4 * n]
    centers = (len(atoms) * u[:, 1 + 3 * n :]).astype(int)
    charges = np.asarray(net.charges, dtype=np.float64)
    rates = 2 * charges[:, None] / 2.0 ** np.arange(branches)
    # The branch index samples all role assignments and radial scales.
    branch = (branches * n * (up if paired else 1) * u[:, 0]).astype(int)
    diffuse = (branch // branches) % n
    rows = np.arange(count)
    if paired:
        core_weights = charges**2 / (charges**2).sum()
        choices = u[:, 1 + 3 * n :]
        # Reuse the center uniform to select the mixture component and
        # map its conditional interval back to a fresh uniform variate.
        soft = choices < spectator_mix
        scale = (choices - spectator_mix) / (1 - spectator_mix)
        core_centers = np.searchsorted(core_weights.cumsum()[:-1], scale)
        if spectator_mix:
            core_centers[soft] = (choices[soft] * len(atoms) / spectator_mix).astype(
                int
            )
        partner = (1 - diffuse // up) * up + branch // (n * branches)
        core_centers[rows, partner] = (choices[rows, partner] * len(atoms)).astype(int)
        core_centers[rows, diffuse] = centers[rows, diffuse]
        centers = core_centers
        decay = rates[centers, 0]
        decay[soft] = 1.5
        decay[rows, partner] = 1.5
        decay[rows, diffuse] = 2.0 / 2.0 ** (branch % branches)
    else:
        decay = rates[centers, 0]
        decay[rows, diffuse] /= 2.0 ** (branch % branches)
    radius = gammaincinv(3, np.maximum(u[:, 1 : n + 1], np.finfo(float).eps)) / decay
    cosine = 2 * u[:, n + 1 : 2 * n + 1] - 1
    phi = 2 * np.pi * u[:, 2 * n + 1 : 3 * n + 1]
    sine = np.sqrt(1 - cosine**2)
    unit = np.stack((sine * np.cos(phi), sine * np.sin(phi), cosine), axis=-1)
    x = radius[:, :, None] * unit + atoms[centers]
    if contacts:
        _draw_contacts(x, atoms, extra)
    # Marginalize in blocks to bound memory on long quadrature runs.
    logq = np.empty(count)
    for start in range(0, count, 8192):
        sl = slice(start, start + 8192)
        d = np.linalg.norm(x[sl, :, None] - atoms, axis=-1)
        if paired:
            core_rate = 2 * charges
            core = logsumexp(
                np.log(core_weights * core_rate**3 / (8 * np.pi)) - d * core_rate,
                axis=-1,
            )
            val = logsumexp(-1.5 * d, axis=-1) + np.log(
                1.5**3 / (8 * np.pi * len(atoms))
            )
            if spectator_mix:
                core = np.logaddexp(
                    core + np.log1p(-spectator_mix), val + np.log(spectator_mix)
                )
            tail_rate = 2.0 / 2.0 ** np.arange(branches)
            tail = logsumexp(
                3 * np.log(tail_rate) - d[..., None] * tail_rate, axis=(-2, -1)
            ) - np.log(8 * np.pi * len(atoms) * branches)
            logq[sl] = (
                _contact_log_density(x[sl], d, core, val, tail)
                if contacts
                else _paired_log_density(core, val, tail)
            )
            continue
        logp = 3 * np.log(rates) - d[..., None] * rates - np.log(8 * np.pi)
        core = logsumexp(logp[..., 0], axis=-1) - np.log(len(atoms))
        tail = logsumexp(logp, axis=(-2, -1)) - np.log(rates.size)
        logq[sl] = core.sum(1) + logsumexp(tail - core, axis=1) - np.log(n)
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
                return jnp.concatenate(
                    (even, net.radial.evaluate(r, net.spectator_minors(p, r)))
                )
            return even

        v, w = net.action(psi, x)
        return v, w, net.spin_squared(psi, x, v)

    if net.opt.integration != "mcmc":
        sample = (
            molecular_sobol
            if net.opt.integration == "molecular_sobol"
            else atomic_sobol
        )
        x, logq = sample(net, rng, opt.fit_samples)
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
    amplitude = v[:, :n] @ u[:, i]
    center = net.ne * np.asarray(net.center)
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
        if net.opt.packet_width:
            defect = (w - root.energy * v) @ transform
            refined = action_ordered_projection(
                refined, transform.T @ action @ transform, defect.T @ defect
            )
        root.initial_energy = root.energy
        root.energy = refined.energy[0]
        root.radial_coefficients = refined.vectors[:, 0]
        amplitude = v @ (transform @ root.radial_coefficients)
    if net.opt.projection != "singlet_odd":
        g2 = amplitude**2
        root.center = g2 @ x.sum(1) / g2.sum()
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
        opt = self.net.opt
        psi, columns = self.net.frozen_amplitudes(
            self.p,
            x,
            self.second,
            derivatives=not opt.extended_response,
            stretch=bool(opt.envelope_scales),
        )
        if self.net.radial:
            extra = self.net.radial.evaluate(
                x, self.net.spectator_minors(self.p, x), self.axes
            )
            columns = jnp.concatenate((columns, extra))
        return self.with_sources(psi, x, columns)

    def packet_minors(self, x: jax.Array) -> jax.Array:
        return self.net.spectator_minors(self.p, x)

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
            g = (
                coeff[0] * g
                + self.net.radial.evaluate(x, self.net.spectator_minors(self.p, x))
                @ coeff[1:]
            )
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
        if fields.net.opt.integration != "mcmc":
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
            if self.fields.net.opt.integration == "molecular_sobol":
                return molecular_sobol(self.fields.net, self.rng, count)
            return atomic_sobol(self.fields.net, self.rng, count)
        chains = Chains(
            self.guide, np.random.default_rng(self.rng.integers(2**63)), opt.chains
        )
        chains.x = initial_positions(self.fields.net, chains.rng, opt.chains)
        return chains.draw(self.density, self.guide, {}, self.kernels, count, opt)

    def draw(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x, logq = self.positions(count)
        return weighted_fields(self.fields.fields_batch, x, logq, self.opt.batch_size)


def weighted_fields(
    evaluate: Callable, x: np.ndarray, logq: np.ndarray, batch_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize all weighted fields by the same measured ground norm.

    Returns:
        Amplitudes, Hamiltonian and spin actions, and original configurations.

    Raises:
        FloatingPointError: The measured ground norm is zero or nonfinite.
    """
    v, w, spin = batched(evaluate, x, batch_size)
    weight = np.exp(-logq / 2)
    den = linalg.norm(v[:, 0] * weight)
    if not np.isfinite(den) or den <= 0:
        raise FloatingPointError("Unresolved frozen ground normalization")
    for a in (v, w, spin):
        a[:] *= (weight / den)[:, None]
    return v, w, spin, x
