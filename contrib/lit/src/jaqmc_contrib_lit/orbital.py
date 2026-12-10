# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Wavefunction derivatives of the native full-determinant orbital projection."""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from scipy import linalg

from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc_contrib_lit.config import ResponseConfig
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.network import MolecularHamiltonian, determinant
from jaqmc_contrib_lit.sampling import Chains, Density, Guide, metropolis_kernel

logger = logging.getLogger(__name__)


def orbital_columns(
    model: FermiNetWavefunction, x: jax.Array, atoms: jax.Array
) -> jax.Array:
    """Evaluate determinants and raw weight derivatives in native kernel order.

    Returns:
        Determinants followed by each spin projection's flattened (F, D, N) tangents.
    """
    emb = model.feature_layer(x, atoms)
    h, _ = model.backbone_layer(emb["ae_features"], emb["ee_features"])
    env = model.envelope_layer(emb["ae_vec"], emb["r_ae"])
    matrix = env * model.orbital_layer(h)
    dets = determinant(matrix)
    # d det / d M is the algebraic cofactor, defined even on a node.
    cof = jax.vmap(jax.grad(determinant))(matrix)
    rows = cof * env
    cuts = [model.nspins[0]] if model.orbitals_spin_split and min(model.nspins) else []
    parts = [
        jnp.einsum("dip,if->fdp", block, features).ravel()
        for block, features in zip(
            jnp.split(rows, cuts, axis=1), jnp.split(h, cuts), strict=True
        )
    ]
    return jnp.concatenate([dets, *parts])


class OrbitalBasis(MolecularHamiltonian):
    """Frozen exact sources, original determinants and native orbital tangents."""

    def __init__(self, ground: Ground, additions: tuple[Callable, ...] = ()) -> None:
        super().__init__(ground)
        self.additions = additions
        self.model = ground.model.clone(precision="standard")
        self.ndet = self.model.ndets
        self.weights = ground.params["params"]["orbital_layer"]
        self.flat, self.unpack = ravel_pytree(self.weights)
        self.batched = jax.jit(jax.vmap(self.columns))
        self.fields = jax.jit(jax.vmap(self.field, in_axes=(0, None)))

    def columns(self, x: jax.Array) -> jax.Array:
        base = self.model.apply(
            self.ground.params, x, self.atoms, method=orbital_columns
        )
        return (
            jnp.concatenate((base, *(fn(x) for fn in self.additions)))
            if self.additions
            else base
        )

    def values(self, x: jax.Array, center: jax.Array) -> jax.Array:
        basis = self.columns(x)
        source = basis[: self.ndet].sum() * (center - x.sum(0))
        return jnp.concatenate((source, basis))

    def combination(self, x: jax.Array, center: jax.Array, raw: jax.Array) -> jax.Array:
        """Contract a frozen response with native weight directions before spatial AD.

        Returns:
            Complex many-electron amplitude including the protected physical sources.
        """
        start = 3 + self.ndet
        direction = raw[start : start + len(self.flat)]

        def dets(w: dict) -> jax.Array:
            params = {
                **self.ground.params,
                "params": {**self.ground.params["params"], "orbital_layer": w},
            }
            return determinant(
                self.model.orbitals(
                    params,
                    self.ground.data.merge({"electrons": x}),
                    precision="standard",
                )
            )

        d, du = jax.jvp(dets, (self.weights,), (self.unpack(direction.real),))
        _, dv = jax.jvp(dets, (self.weights,), (self.unpack(direction.imag),))
        value = (
            d.sum() * ((center - x.sum(0)) @ raw[:3])
            + d @ raw[3:start]
            + du.sum()
            + 1j * dv.sum()
        )
        if self.additions:
            value += (
                jnp.concatenate([fn(x) for fn in self.additions])
                @ raw[start + len(self.flat) :]
            )
        return value

    def field(self, x: jax.Array, center: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.action(lambda y: self.values(y, center), x)

    def ibp(self, x: jax.Array, center: jax.Array, v: jax.Array) -> jax.Array:
        """Evaluate the kinetic-plus-potential density for frozen Ritz vectors.

        Returns:
            One integration-by-parts energy density per vector.
        """

        def fun(y: jax.Array) -> jax.Array:
            return self.values(y, center) @ v

        psi = fun(x)
        grad = jax.jacfwd(fun)(x)
        return 0.5 * jnp.sum(grad**2, axis=(-1, -2)) + self.potential(x) * psi**2


class OrbitalPools:
    """Independent full-support pools shared by the two nested spaces."""

    def __init__(
        self,
        ground: Ground,
        omega: np.ndarray,
        eta: float,
        opt: ResponseConfig,
        seed: int,
        additions: tuple[Callable, ...] = (),
        center: np.ndarray | None = None,
    ) -> None:
        self.basis = OrbitalBasis(ground, additions)
        self.opt = opt
        self.omega = omega
        self.eta = eta
        self.rng = np.random.default_rng(seed)
        self.guide = Guide(
            ground.data.atoms,
            ground.data.charges,
            self.basis.ne,
            np.geomspace(1, max(1, np.sqrt(2 * omega.max()) / eta), 4),
        )
        x = self.guide.sample(self.rng, opt.presamples)
        w = np.exp(-0.5 * self.guide.logpdf(x))
        first, second, g2 = np.zeros(3), np.zeros(3), 0.0
        norms = None
        for i in range(0, len(x), opt.batch_size):
            sl = slice(i, i + opt.batch_size)
            f = np.asarray(self.basis.batched(x[sl])) * w[sl, None]
            g = f[:, : self.basis.ndet].sum(1) ** 2
            pos = x[sl].sum(1)
            first += g @ pos
            second += g @ (pos**2)
            g2 += g.sum()
            t = (f[:, self.basis.ndet :] ** 2).sum(0)
            norms = t if norms is None else norms + t
        center = first / g2 if center is None else center
        src = second - 2 * first * center + g2 * center**2
        self.density = Density(center, np.r_[g2, src, norms] / len(x))
        if (
            not np.isfinite(self.density.norms).all()
            or min(self.density.norms[:4]) <= 0
        ):
            raise ValueError(
                "Unresolved ground or dipole scale in independent guide draws"
            )
        self.zero_tangents = np.flatnonzero(self.density.norms[4:] == 0)

        def target(
            p: dict, center: jax.Array, norms: jax.Array, x: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            del p

            def one(r: jax.Array) -> jax.Array:
                f = self.basis.columns(r)
                g = f[: self.basis.ndet].sum()
                tang = f[self.basis.ndet :]
                active = norms[4:] > 0
                safe = jnp.where(active, norms[4:], 1)
                # Ignored zero-norm candidates contribute no probability mass.
                return (
                    0.2 * g * g / norms[0]
                    + (0.2 / 3) * jnp.sum((g * (center - r.sum(0))) ** 2 / norms[1:4])
                    + 0.4
                    * jnp.sum(jnp.where(active, tang**2 / safe, 0.0))
                    / active.sum()
                )

            density = jax.lax.map(one, x, batch_size=min(64, len(x)))
            logg = self.guide._logpdf(x, jnp, jax.scipy.special.logsumexp)
            return jnp.logaddexp(jnp.log(density), jnp.log(0.2) + logg), logg

        self.kernels = metropolis_kernel(target)
        self.sample_seconds = self.field_seconds = 0.0

    def with_addition(self, fun: Callable) -> "OrbitalPools":
        """Calibrate the mixture on a new frozen snapshot with the original sources.

        Returns:
            Independently seeded pools including the additional real functions.
        """
        return OrbitalPools(
            self.basis.ground,
            self.omega,
            self.eta,
            self.opt,
            int(self.rng.integers(2**63)),
            (*self.basis.additions, fun),
            self.density.center,
        )

    def new_chain(self) -> Chains:
        return Chains(
            self.guide, np.random.default_rng(self.rng.integers(2**63)), self.opt.chains
        )

    def draw(
        self, count: int, chain: Chains | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        t = perf_counter()
        chain = self.new_chain() if chain is None else chain
        x, logq = chain.draw(
            self.density, self.guide, {}, self.kernels, count, self.opt
        )
        self.sample_seconds += perf_counter() - t
        return x, np.exp(-0.5 * logq)

    def blocks(
        self, sample: tuple[np.ndarray, np.ndarray]
    ) -> Iterator[tuple[jax.Array, jax.Array]]:
        x, w = sample
        for i in range(0, len(x), self.opt.batch_size):
            t = perf_counter()
            sl = slice(i, i + self.opt.batch_size)
            v, a = self.basis.fields(x[sl], self.density.center)
            v, a = jax.block_until_ready((v * w[sl, None], a * w[sl, None]))
            self.field_seconds += perf_counter() - t
            yield v, a

    def matrices(
        self, sample: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        s = h = None
        for v, a in self.blocks(sample):
            ss, hh = v.T @ v, v.T @ a
            s = ss if s is None else s + ss
            h = hh if h is None else h + hh
        if s is None or h is None:
            raise ValueError("Empty coefficient sample")
        den = s[3 : 3 + self.basis.ndet, 3 : 3 + self.basis.ndet].sum()
        return np.asarray(s / den), np.asarray((h + h.T) / (2 * den))


@dataclass
class Ritz:
    energy: np.ndarray
    vectors: np.ndarray
    dipoles: np.ndarray

    def amplitudes(self, z: np.ndarray) -> np.ndarray:
        return self.dipoles[None, :, :] / (
            self.energy[None, :, None] - z[:, None, None]
        )

    def norm(self, z: np.ndarray) -> np.ndarray:
        return np.einsum(
            "nf,na,nb->fab",
            1 / abs(self.energy[:, None] - z) ** 2,
            self.dipoles,
            self.dipoles,
            optimize=True,
        )


def fit_spaces(
    s: np.ndarray, h: np.ndarray, ndet: int, tolerances: tuple[float, ...]
) -> dict[str, Ritz]:
    """Protect source and determinant spans before analyzing the tangent complement.

    Returns:
        Ritz solutions for reweighting and each relative tangent rank threshold.

    Raises:
        ValueError: The overlap or the physical source span is unresolved.
    """
    n = 3 + ndet
    norms = np.sqrt(np.maximum(np.diag(s), 0))
    norms = np.where(norms > 0, norms, 1)
    gram = s / norms[:, None] / norms
    eps = np.finfo(float).eps

    def whiten(g: np.ndarray, tol: float) -> np.ndarray:
        e, u = linalg.eigh(g, driver="evd")
        if e[0] < -max(tol, 1e-10) * e[-1]:
            raise ValueError("Indefinite fitted overlap")
        use = e > tol * e[-1]
        return u[:, use] / np.sqrt(e[use])

    src = whiten(gram[:3, :3], eps * 3)
    if src.shape[1] != 3:
        raise ValueError("Unresolved physical dipole source")
    cross = src @ (src.T @ gram[:3, 3:n])
    det = whiten(gram[3:n, 3:n] - cross.T @ gram[:3, 3:n], eps * n * 8)
    protected = np.block([[src, -cross @ det], [np.zeros((ndet, 3)), det]])
    cross = protected @ (protected.T @ gram[:n, n:])
    complement = gram[n:, n:] - cross.T @ gram[:n, n:]
    e, u = linalg.eigh(
        (complement + complement.T) * 0.5, driver="evd", overwrite_a=True
    )

    def fit(transform: np.ndarray) -> Ritz:
        basis = transform / norms[:, None]
        # Carry out the large dense contractions on the active JAX device.
        b = jnp.asarray(basis)
        hs = np.asarray(b.T @ (jnp.asarray(h) @ b))
        ss = np.asarray(b.T @ (jnp.asarray(s) @ b))
        en, v = linalg.eigh((hs + hs.T) * 0.5, (ss + ss.T) * 0.5, driver="gvd")
        vec = basis @ v
        return Ritz(en, vec, vec.T @ s[:, :3])

    out = {"determinant": fit(np.pad(protected, ((0, len(s) - n), (0, 0))))}
    for tol in dict.fromkeys(tolerances):
        use = e > tol * e[-1]
        rem = u[:, use] / np.sqrt(e[use])
        out[f"{tol:g}"] = fit(
            np.block(
                [
                    [protected, -cross @ rem],
                    [np.zeros((len(rem), protected.shape[1])), rem],
                ]
            )
        )
    return out
