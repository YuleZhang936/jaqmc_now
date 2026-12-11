# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Full-support molecular mixture and independent Markov-chain pools."""

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp

from jaqmc_contrib_lit.config import FrequencyTrainingConfig, ResponseConfig
from jaqmc_contrib_lit.network import ResponseNetwork


def batched(
    fn: Callable, x: np.ndarray, size: int, *args: dict
) -> tuple[np.ndarray, ...]:
    """Evaluate a compiled field in fixed-size batches including the final tail.

    Returns:
        Arrays with one row per input configuration in their original order.
    """
    columns = []
    for start in range(0, len(x), size):
        batch = x[start : start + size]
        padded = np.pad(batch, ((0, size - len(batch)), (0, 0), (0, 0)), mode="edge")
        out = fn(*args, padded)
        if not isinstance(out, tuple):
            out = (out,)
        columns.append(tuple(np.asarray(a)[: len(batch)] for a in out))
    return tuple(np.concatenate(col) for col in zip(*columns, strict=True))


class Guide:
    """Normalized mixture of nuclear, pair-cusp and long-range proposals."""

    def __init__(
        self, atoms: ArrayLike, charges: ArrayLike, electrons: int, lengths: ArrayLike
    ) -> None:
        self.atoms = np.asarray(atoms)
        self.charges = np.asarray(charges)
        self.ne = electrons
        self.lengths = np.asarray(lengths)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        ne = self.ne

        def cauchy(shape: tuple[int, ...]) -> np.ndarray:
            return rng.normal(size=(*shape, 3)) / np.abs(rng.normal(size=(*shape, 1)))

        def cusp(length: float | np.ndarray) -> np.ndarray:
            unit = rng.normal(size=(n, 3))
            return (
                unit
                / np.linalg.norm(unit, axis=1)[:, None]
                * (rng.exponential(size=n) * length)[:, None]
            )

        x = self.atoms[rng.integers(len(self.atoms), size=(n, ne))] + cauchy((n, ne))
        row = np.arange(n)
        i = rng.integers(ne, size=n)
        kind = rng.integers(3, size=n)
        center = rng.integers(len(self.atoms), size=n)
        nu = self.atoms[center] + cusp(0.5 / self.charges[center])
        tail = self.atoms[center] + self.lengths[
            rng.integers(len(self.lengths), size=n), None
        ] * cauchy((n,))
        if ne == 1:
            pair = nu
        else:
            j = (i + rng.integers(1, ne, size=n)) % ne
            pair = x[row, j] + cusp(0.1)
        x[row, i] = np.where(
            (kind == 0)[:, None], nu, np.where((kind == 1)[:, None], pair, tail)
        )
        return x

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        return self._logpdf(x, np, logsumexp)

    def _logpdf[T: (np.ndarray, jax.Array)](
        self, x: T, xp: ModuleType, lse: Callable
    ) -> T:
        r = xp.linalg.norm(x[:, :, None] - self.atoms, axis=-1)

        def heavy(length: np.ndarray | jax.Array) -> T:
            return (
                xp.log(length)
                - 2 * xp.log(xp.pi)
                - 2 * xp.log(length**2 + r[..., None] ** 2)
            )

        def cusp(radius: T, length: float | np.ndarray) -> T:
            return -radius / length - xp.log(4 * xp.pi * length) - 2 * xp.log(radius)

        g = lse(heavy(xp.ones(1)), axis=(-1, -2)) - xp.log(len(self.atoms))
        nu = lse(cusp(r, 0.5 / self.charges), axis=-1) - xp.log(len(self.atoms))
        tail = lse(heavy(self.lengths), axis=(-2, -1)) - xp.log(
            len(self.atoms) * len(self.lengths)
        )
        if self.ne == 1:
            pair = nu
        else:
            dist = xp.linalg.norm(x[:, :, None] - x[:, None, :], axis=-1)
            dist = xp.where(xp.eye(self.ne, dtype=bool), xp.inf, dist)
            pair = lse(cusp(dist, 0.1), axis=-1) - xp.log(self.ne - 1)
        local = xp.logaddexp(xp.logaddexp(nu, pair), tail) - xp.log(3)
        return g.sum(1) + lse(local - g, axis=1) - xp.log(self.ne)


@dataclass
class Density:
    """Frozen dipole center and positive norm estimates for one sampling density."""

    center: np.ndarray
    norms: np.ndarray


def calibrate(
    net: ResponseNetwork,
    p: dict,
    guide: Guide,
    rng: np.random.Generator,
    count: int,
    batch: int,
    center: np.ndarray | None = None,
) -> Density:
    """Estimate the dipole center and squared norms on independent guide draws.

    Returns:
        Calibration shared by all draws at these network parameters.

    Raises:
        FloatingPointError: A source or head has no resolved positive finite norm.
    """
    x = guide.sample(rng, count)
    logq = guide.logpdf(x)
    (g,) = batched(net.batched_ground, x, batch)
    (chi,) = batched(net.batched_values, x, batch, p)
    inv = np.exp(-0.5 * logq)
    g = g * inv
    if center is None:
        center = np.einsum("b,ba->a", g * g, x.sum(1)) / (g @ g)
    source = g[:, None] * (center - x.sum(1))
    norms = (np.column_stack((source, chi * inv[:, None])) ** 2).mean(0)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise FloatingPointError("Independent source and head norms must be resolved")
    return Density(center, norms)


def make_kernel(net: ResponseNetwork, guide: Guide) -> tuple[Callable, Callable]:
    """Compile Metropolis sweeps while keeping the actual generating density.

    Returns:
        Batched log-density and sweep kernels.
    """

    def target(
        p: dict, center: jax.Array, norms: jax.Array, x: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def one(r: jax.Array) -> jax.Array:
            g = net.ground.amplitude(r)
            chi = net.values(p, r)
            src = g * (center - r.sum(0))
            s = jax.scipy.special.logsumexp(
                2 * jnp.log(abs(src)) - jnp.log(norms[:3])
            ) + jnp.log(0.4 / 3)
            h = jax.scipy.special.logsumexp(
                2 * jnp.log(abs(chi)) - jnp.log(norms[3:])
            ) + jnp.log(0.4 / len(chi))
            return jnp.logaddexp(s, h)

        if len(x) <= 128:
            physical = jax.vmap(one)(x)
        else:
            physical = jax.lax.map(one, x, batch_size=128)
        guide_log = guide._logpdf(x, jnp, jax.scipy.special.logsumexp)
        return jnp.logaddexp(physical, jnp.log(0.2) + guide_log), guide_log

    return metropolis_kernel(target)


def metropolis_kernel(target: Callable) -> tuple[Callable, Callable]:
    """Compile Metropolis updates for a joint target and guide log density.

    Returns:
        Vectorized density and Markov sweep kernels.
    """

    @jax.jit
    def advance(
        p: dict,
        center: jax.Array,
        norms: jax.Array,
        state: tuple[jax.Array, ...],
        proposals: tuple[jax.Array, ...],
        adapt: jax.Array,
    ) -> tuple[jax.Array, ...]:
        def sweep(
            carry: tuple[jax.Array, ...], args: tuple[tuple[jax.Array, ...], jax.Array]
        ) -> tuple[tuple[jax.Array, ...], None]:
            x, logq, logg, width = carry
            draws, gain = args

            def move(
                s: tuple[jax.Array, jax.Array, jax.Array],
                randoms: tuple[jax.Array, ...],
            ) -> tuple[
                tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]
            ]:
                x, logq, logg = s
                which, gaussian, replace, external, log_u = randoms
                y = x.at[jnp.arange(len(x)), which].add(width * gaussian)
                y = jnp.where(replace[:, None, None], external, y)
                yq, yg = target(p, center, norms, y)
                take = log_u < yq - logq + jnp.where(replace, logg - yg, 0)
                return (
                    jnp.where(take[:, None, None], y, x),
                    jnp.where(take, yq, logq),
                    jnp.where(take, yg, logg),
                ), (jnp.sum(take & ~replace), jnp.sum(~replace))

            (x, logq, logg), (accepted, proposed) = jax.lax.scan(
                move, (x, logq, logg), draws
            )
            width = width * jnp.exp(
                gain * (accepted.sum() / jnp.maximum(proposed.sum(), 1) - 0.5)
            )
            return (x, logq, logg, width), None

        return jax.lax.scan(sweep, state, (proposals, adapt))[0]

    return jax.jit(target), advance


class Chains:
    """Independent chains with Gaussian electron moves and whole-guide proposals."""

    def __init__(self, guide: Guide, rng: np.random.Generator, chains: int) -> None:
        self.rng = rng
        self.x = guide.sample(rng, chains)
        self.width = 0.5
        self.fresh = True

    def draw(
        self,
        density: Density,
        guide: Guide,
        p: dict,
        kernels: tuple[Callable, Callable],
        count: int,
        opt: ResponseConfig | FrequencyTrainingConfig,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = self.rng
        n, ne, _ = self.x.shape
        if count % n:
            raise ValueError("Sample counts must be multiples of the number of chains")
        target, advance = kernels
        q, g = target(p, density.center, density.norms, self.x)
        state = (self.x, q, g, self.width)
        xx, ww = [], []
        warm = opt.warmup_sweeps if self.fresh else 0
        total = warm + opt.between_sweeps * (count // n)
        sweep = 0
        while sweep < total:
            steps = (
                min(opt.between_sweeps, warm - sweep)
                if sweep < warm
                else opt.between_sweeps
            )
            shape = (steps, ne, n)
            which = np.empty(shape, dtype=np.int32)
            gaussian = np.empty((*shape, 3))
            replace = np.empty(shape, dtype=bool)
            external = np.zeros((*shape, ne, 3))
            log_u = np.empty(shape)
            for i in range(steps):
                for j in range(ne):
                    mask = np.asarray(rng.random(n)) < 0.1
                    replace[i, j] = mask
                    which[i, j] = rng.integers(ne, size=n)
                    gaussian[i, j] = rng.normal(size=(n, 3))
                    if mask.any():
                        external[i, j, mask] = guide.sample(rng, mask.sum())
                    log_u[i, j] = np.log(rng.random(n))
            gain = (
                1 / np.sqrt(1 + sweep + np.arange(steps))
                if sweep < warm
                else np.zeros(steps)
            )
            state = advance(
                p,
                density.center,
                density.norms,
                state,
                (which, gaussian, replace, external, log_u),
                gain,
            )
            if sweep >= warm:
                xx.append(np.asarray(state[0]))
                ww.append(np.asarray(state[1]))
            sweep += steps
        self.x, self.width = state[0], state[3]
        self.fresh = False
        weights = np.stack(ww, axis=1).ravel()
        if not np.isfinite(weights).all():
            raise FloatingPointError(
                "Nonfinite sampling density at retained configurations"
            )
        return np.stack(xx, axis=1).reshape(-1, ne, 3), weights
