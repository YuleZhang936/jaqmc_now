# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Full-determinant column replacements for conditional response-space enrichment."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree
from scipy import linalg

from jaqmc_contrib_lit.network import MolecularHamiltonian, determinant
from jaqmc_contrib_lit.orbital import OrbitalBasis, OrbitalPools


def _hidden(module, x: jax.Array, atoms: jax.Array) -> tuple:
    f = module.feature_layer(x, atoms)
    h, _ = module.backbone_layer(f["ae_features"], f["ee_features"])
    return h, f["ae_vec"], f["r_ae"]


def _native(module, h: jax.Array, ae: jax.Array, r: jax.Array) -> tuple:
    env = module.envelope_layer(ae, r)
    return module.orbital_layer(h) * env, env


def _project(module, h: jax.Array) -> jax.Array:
    return module.orbital_layer(h)


class ColumnBank(MolecularHamiltonian):
    """One shared trainable backbone with independent native orbital/envelope copies."""

    def __init__(self, basis: OrbitalBasis, count: int, oscillatory: bool) -> None:
        super().__init__(basis.ground)
        self.model = basis.model
        self.count = count
        self.oscillatory = oscillatory
        self.spin = jnp.repeat(jnp.arange(2), np.asarray(self.spins))
        self.raw = basis.ground.params["params"]
        self.flat, self.unpack = ravel_pytree(self.raw["orbital_layer"])
        self.vmap_values = jax.jit(jax.vmap(self.values, in_axes=(None, 0)))
        self.vmap_fields = jax.jit(jax.vmap(self.fields, in_axes=(None, 0)))

    def initialize(
        self,
        seeds: np.ndarray | None,
        lengths: np.ndarray,
        kmax: float,
        rng: np.random.Generator,
    ) -> dict:
        def copies(x: jax.Array) -> jax.Array:
            return jnp.broadcast_to(x, (self.count, *x.shape))

        params = {
            "trunk": self.raw["backbone_layer"],
            "base": jax.tree.map(
                copies, {k: self.raw[k] for k in ("orbital_layer", "envelope_layer")}
            ),
        }
        if not self.oscillatory:
            if seeds is None:
                raise ValueError("Orbital seed vectors are required")
            params["replacement"] = jax.vmap(self.unpack)(jnp.asarray(seeds.T))
            return params
        f, d, n = jax.tree.leaves(self.raw["orbital_layer"])[0].shape
        shape = (self.count, 2, d, n, len(self.atoms))
        group = np.arange(d) * 4 // d
        params["features"] = jnp.asarray(
            rng.normal(size=(*shape, 3, f + 1)) / np.sqrt(3 * (f + 1) * len(self.atoms))
        )
        params["log_length"] = jnp.asarray(
            np.broadcast_to(np.log(lengths[group])[None, None, :, None, None], shape)
        )
        params["log_wave"] = jnp.asarray(
            np.broadcast_to(
                np.log((group + 1) * kmax / 4)[None, None, :, None, None], shape
            )
        )
        params["mix"] = jnp.eye(2)
        return params

    def values(self, p: dict, x: jax.Array) -> jax.Array:
        h, ae, r = self.model.apply(
            {"params": {"backbone_layer": p["trunk"]}}, x, self.atoms, method=_hidden
        )

        def cofactor(base: dict) -> tuple:
            m, env = self.model.apply({"params": base}, h, ae, r, method=_native)
            return jax.vmap(jax.grad(determinant))(m), env

        cof, env = jax.vmap(cofactor)(p["base"])
        if self.oscillatory:
            aug = jnp.column_stack((jnp.ones(len(x)), h))
            radius = r[None, :, None, None, :]
            phase = radius * jnp.exp(p["log_wave"][:, self.spin])
            radial = jnp.stack(
                (jnp.ones_like(phase), jnp.sin(phase), jnp.cos(phase)), axis=-1
            )
            orbital = jnp.einsum(
                "kedpnch,eh,kedpnc->kedpn", p["features"][:, self.spin], aug, radial
            )
            delta = (
                (orbital * jnp.exp(-radius / jnp.exp(p["log_length"][:, self.spin])))
                .sum(-1)
                .swapaxes(1, 2)
            )
            return (cof * delta).sum((1, 2, 3)) @ p["mix"]

        def replacement(w: dict) -> jax.Array:
            return self.model.apply(
                {"params": {"orbital_layer": w}}, h, method=_project
            )

        delta = env * jax.vmap(replacement)(p["replacement"])
        return (cof * delta).sum((1, 2, 3))

    def fields(self, p: dict, x: jax.Array) -> tuple:
        return self.action(lambda y: self.values(p, y), x)


def low_seeds(pool: OrbitalPools, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Project the pure orbital tangents off the frozen ground before finding seeds.

    Returns:
        Excitation energies and native flattened projection-weight directions.
    """
    b = pool.basis
    flat, _ = ravel_pytree(b.ground.params["params"]["orbital_layer"])
    s, h = pool.matrices(pool.draw(pool.opt.refit_samples))
    dets = slice(3, 3 + b.ndet)
    ts = slice(3 + b.ndet, 3 + b.ndet + len(flat))
    a = s[dets, ts].sum(0)
    ha = h[dets, ts].sum(0)
    sp = s[ts, ts] - np.outer(a, a)
    hp = (
        h[ts, ts]
        - np.outer(ha, a)
        - np.outer(a, ha)
        + h[dets, dets].sum() * np.outer(a, a)
    )
    scale = np.sqrt(np.maximum(np.diag(sp), 0))
    scale = np.where(scale > 0, scale, 1)
    e, u = linalg.eigh(sp / scale[:, None] / scale, driver="evd")
    keep = e > pool.opt.rank_tolerance * e[-1]
    w = u[:, keep] / np.sqrt(e[keep]) / scale[:, None]
    hsmall = np.asarray(jnp.asarray(w).T @ (jnp.asarray(hp) @ jnp.asarray(w)))
    e, v = linalg.eigh(
        (hsmall + hsmall.T) / 2, subset_by_index=[0, min(limit, len(hsmall)) - 1]
    )
    coeff = w @ v
    return e, coeff - np.asarray(flat)[:, None] / b.ne * (a @ coeff)


def _pools_fields(bank: ColumnBank, params: dict, sample: tuple, bs: int) -> tuple:
    x, w = sample
    values = []
    actions = []
    for i in range(0, len(x), bs):
        u, au = bank.vmap_fields(params, x[i : i + bs])
        values.append(np.asarray(u) * w[i : i + bs, None])
        actions.append(np.asarray(au) * w[i : i + bs, None])
    return np.vstack(values), np.vstack(actions)


def _ground_fields(pool: OrbitalPools, sample: tuple, kernel: Callable) -> tuple:
    x, w = sample
    vals = [
        kernel(xx)
        for xx in np.array_split(x, int(np.ceil(len(x) / pool.opt.batch_size)))
    ]
    return tuple(np.concatenate(col) * w for col in zip(*vals, strict=True))


def _trace(u: np.ndarray, au: np.ndarray, g: np.ndarray, hg: np.ndarray) -> tuple:
    alpha = g @ u / (g @ g)
    v = u - g[:, None] * alpha
    a = au - hg[:, None] * alpha
    s = v.T @ v / (g @ g)
    h = v.T @ a / (g @ g)
    e, w = linalg.eigh((h + h.T) / 2, s)
    return (
        e.sum(),
        w @ np.diag(e) @ w.T,
        w @ w.T,
        alpha,
        e,
        np.linalg.norm(a @ w - (v @ w) * e, axis=0) / np.linalg.norm(v @ w, axis=0),
    )


def _batch_pull(
    pull: Callable, p: dict, sample: tuple, bs: int, *cotangents: np.ndarray
) -> dict:
    x, w = sample
    grads = jax.tree.map(jnp.zeros_like, p)
    for i in range(0, len(x), bs):
        chunk = slice(i, i + bs)
        add = pull(p, x[chunk], *(c[chunk] * w[chunk, None] for c in cotangents))
        grads = jax.tree.map(jnp.add, grads, add)
    return grads


def train_low_states(
    pool: OrbitalPools, seeds: np.ndarray, previous: dict | None = None
) -> tuple[ColumnBank, dict, dict]:
    """Independently estimate the variational trace pencil and projected gradient.

    Returns:
        The column bank, retained full-rank weights, and monitoring history.
    """
    opt = pool.opt
    bank = ColumnBank(pool.basis, seeds.shape[1], False)
    p = bank.initialize(seeds, pool.guide.lengths, 1, pool.rng)
    if previous is not None:
        p["trunk"] = previous["trunk"]
        for key in ("base", "replacement"):
            p[key] = jax.tree.map(
                lambda new, old: new.at[: len(old)].set(old), p[key], previous[key]
            )
    optimizer = optax.adam(opt.learning_rate)
    state = optimizer.init(p)
    action = jax.jit(jax.vmap(lambda x: bank.action(bank.ground.amplitude, x)))
    pull = jax.jit(
        lambda p, x, d: jax.vjp(lambda a: bank.vmap_values(a, x), p)[1](d)[0]
    )
    count = opt.chains * opt.draws
    sampling = pool.with_addition(partial(bank.values, p))
    cchain, lchain = sampling.new_chain(), sampling.new_chain()
    best = np.inf
    best_se = 0.0
    best_p = p
    history = []
    best_energies = np.empty(0)
    for step in range(opt.low_state_steps + 1):
        if step % opt.orbital_monitor_steps == 0 or step == opt.low_state_steps:
            sample = sampling.draw(opt.monitor_samples)
            u, au = _pools_fields(bank, p, sample, opt.batch_size)
            g, hg = _ground_fields(pool, sample, action)
            try:
                trace, _, _, _, energies, defects = _trace(u, au, g, hg)
            except linalg.LinAlgError:
                break
            groups = np.array_split(np.arange(opt.chains), min(8, opt.chains))
            per = len(g) // opt.chains
            jack = []
            for group in groups:
                mask = np.ones(len(g), bool)
                mask[group[0] * per : (group[-1] + 1) * per] = False
                jack.append(_trace(u[mask], au[mask], g[mask], hg[mask])[0])
            se = np.std(jack) * np.sqrt(len(jack) - 1)
            history.append((step, trace, se, defects.max()))
            if trace < best - np.hypot(best_se, se):
                best, best_se, best_p = trace, se, p
                best_energies = energies
        if step == opt.low_state_steps:
            break
        coef = sampling.draw(count, cchain)
        u, au = _pools_fields(bank, p, coef, opt.batch_size)
        g, hg = _ground_fields(pool, coef, action)
        try:
            _, hs, inv, alpha, _, _ = _trace(u, au, g, hg)
        except linalg.LinAlgError:
            break
        loss = sampling.draw(count, lchain)
        u, au = _pools_fields(bank, p, loss, opt.batch_size)
        g, hg = _ground_fields(pool, loss, action)
        # hs is S^-1 h S^-1. Differentiating the ground projection removes
        # the component of the residual covector parallel to g.
        rhs = (au - hg[:, None] * alpha) @ inv - (u - g[:, None] * alpha) @ hs
        rhs = 2 * (rhs - g[:, None] * (g @ rhs) / (g @ g)) / (g @ g)
        grad = _batch_pull(pull, p, loss, opt.batch_size, rhs)
        updates, state = optimizer.update(grad, state, p)
        p = optax.apply_updates(p, updates)
    return (
        bank,
        best_p,
        dict(
            trace_history=np.asarray(history),
            training_steps=step,
            monitored_energies=best_energies,
        ),
    )


def correction(
    pool: OrbitalPools, raw: np.ndarray, e: np.ndarray, z: complex, omega_max: float
) -> tuple[ColumnBank, dict, dict]:
    """Train two real full-space functions against a fixed minimum-residual anchor.

    Returns:
        The oscillatory bank, selected parameters and held-out loss history.
    """
    opt = pool.opt
    bank = ColumnBank(pool.basis, 2, True)
    p = bank.initialize(None, pool.guide.lengths, np.sqrt(2 * omega_max), pool.rng)
    center = jnp.asarray(pool.density.center)

    def fixed(x: jax.Array) -> tuple:
        v, a = pool.basis.action(
            lambda y: pool.basis.combination(y, center, jnp.asarray(raw)), x
        )
        src = pool.basis.ground.amplitude(x) * ((center - x.sum(0)) @ e)
        return a - z * v - src, src

    frozen = jax.jit(jax.vmap(fixed))

    def terms(sample: tuple) -> tuple:
        x, w = sample
        chunks = [
            frozen(x[i : i + opt.batch_size]) for i in range(0, len(x), opt.batch_size)
        ]
        return tuple(np.concatenate(arr) * w for arr in zip(*chunks, strict=True))

    count = opt.chains * opt.draws
    init = pool.draw(count)
    u, au = _pools_fields(bank, p, init, opt.batch_size)
    r, _ = terms(init)
    coef = linalg.lstsq(au - z * u, -r, lapack_driver="gelsd")[0]
    p["mix"] = jnp.asarray(np.column_stack((coef.real, coef.imag)))
    optimizer = optax.adam(opt.learning_rate)
    state = optimizer.init(p)
    pull = jax.jit(
        lambda p, x, g, h: jax.vjp(lambda a: bank.vmap_fields(a, x), p)[1]((g, h))[0]
    )
    best = np.inf
    best_p = p
    history = []
    sampling = pool.with_addition(partial(bank.values, p))
    chain = sampling.new_chain()
    for step in range(opt.correction_steps + 1):
        monitor = step % opt.orbital_monitor_steps == 0 or step == opt.correction_steps
        if monitor:
            sample = sampling.draw(opt.monitor_samples)
            u, au = _pools_fields(bank, p, sample, opt.batch_size)
            r, src = terms(sample)
            err = r + (au - z * u) @ np.array([1, 1j])
            value = float(np.vdot(err, err).real / np.vdot(src, src).real)
            history.append((step, value))
            if value < best:
                best, best_p = value, p
        if step == opt.correction_steps:
            break
        sample = sampling.draw(count, chain)
        u, au = _pools_fields(bank, p, sample, opt.batch_size)
        r, src = terms(sample)
        err = r + (au - z * u) @ np.array([1, 1j])
        cot = 2 * err.conj()[:, None] * np.array([1, 1j]) / np.vdot(src, src).real
        grad = _batch_pull(pull, p, sample, opt.batch_size, (-z * cot).real, cot.real)
        upd, state = optimizer.update(grad, state, p)
        p = optax.apply_updates(p, upd)
    return (
        bank,
        best_p,
        dict(correction_history=np.asarray(history), training_steps=step),
    )
