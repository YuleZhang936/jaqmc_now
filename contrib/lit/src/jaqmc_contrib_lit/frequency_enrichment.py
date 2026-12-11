# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Paired ordinary and residual-guided neural extensions of a frozen space."""

import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy import linalg
from upath import UPath

from jaqmc.utils.checkpoint import tree_to_npz
from jaqmc_contrib_lit.frequency import band_loss, projected_space
from jaqmc_contrib_lit.frequency_pools import restore, sample_factor
from jaqmc_contrib_lit.frequency_run import FrequencyExperiment, field_moments
from jaqmc_contrib_lit.sampling import Density, batched
from jaqmc_contrib_lit.workflow import _write_archive

logger = logging.getLogger(__name__)


def residual_targets(
    fit: np.ndarray,
    g2: float,
    development: np.ndarray,
    z: np.ndarray,
    ns: int,
    count: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select independent real directions of the projected response residual.

    Returns:
        Coefficients on [AB,B], selected grid indices and source-axis indices.

    Raises:
        ValueError: The bank has too few independent residual directions.
    """
    w, v = np.hsplit(fit, 2)
    model = projected_space(v, w, np.array([np.sqrt(g2)]), ns, tol)
    transform = model.vectors
    projection = transform @ ((v @ transform).T @ w) / g2
    wd, vd = np.hsplit(development, 2)
    c = model.vectors @ model.amplitudes(z)
    c = c / np.linalg.norm(vd[:, :ns], axis=0)
    directions = c.transpose(1, 0, 2).reshape(v.shape[1], -1)
    candidates = np.column_stack((directions.real, directions.imag))
    outside = wd - vd @ projection
    _, r, indices = linalg.qr(outside @ candidates, mode="economic", pivoting=True)
    roundoff = (linalg.norm(wd) + linalg.norm(vd @ projection)) * np.max(
        np.linalg.norm(candidates, axis=0)
    )
    threshold = np.finfo(float).eps * max(r.shape) * roundoff
    if count > min(r.shape) or abs(r[count - 1, count - 1]) <= threshold:
        raise ValueError("The residual has fewer independent directions than requested")
    selected = indices[:count]
    modes = candidates[:, selected] @ linalg.solve_triangular(
        r[:count, :count], np.eye(count)
    )
    modes *= np.sqrt(np.mean(np.sum(vd[:, :ns] ** 2, axis=0)))
    index = selected % (len(z) * ns)
    return np.vstack((modes, -projection @ modes)), index // ns, index % ns


def enrich(run: Path, output: Path, seed: int, heads: int, steps: int) -> None:
    """Fit paired new FermiNets and validate the spaces on shared fresh draws.

    Raises:
        FloatingPointError: An extension loss is nonfinite.
    """
    exp, parent_step = restore(run, seed)
    opt = exp.opt
    ns = len(exp.axes)
    parent = exp.p
    parent_gains = exp.gains
    parent_norms = exp.density.norms
    count = opt.chains * opt.draws
    batch = min(count, opt.batch_size)
    output.mkdir(parents=True, exist_ok=True)

    fit, den = sample_factor(exp, opt.fit_samples)
    dev, _ = sample_factor(exp, opt.monitor_samples)
    targets, indices, axes = residual_targets(
        fit, den, dev, exp.train_z, ns, heads, opt.rank_tolerance
    )
    start = exp.bank.initialize(heads, exp.rng)
    # Calibrate each added raw network on the frozen parent density.
    vs, _, g, x, weight = exp.fields(opt.monitor_samples)
    initial = batched(exp.bank.batched_values, x, batch, start)[0] * weight[:, None]
    new_norms = (initial**2).sum(0) / (g @ g)
    gains = np.sqrt(np.mean((vs[:, :ns] ** 2).sum(0)) / np.sum(initial**2, axis=0))
    exp.p = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), parent, start)
    exp.gains = np.r_[parent_gains, gains]
    exp.density = Density(exp.density.center, np.r_[parent_norms, new_norms])
    # Train on common draws from the frozen parent plus initial added functions.
    n = ns + len(parent_gains)
    mix = jnp.asarray(
        exp.rng.normal(size=(heads, len(exp.poles), ns))
        * 1e-3
        / np.sqrt(len(exp.poles))
    )
    ordinary = guided = start

    def band(
        mix: jax.Array, nv: jax.Array, nw: jax.Array, v: jax.Array, w: jax.Array
    ) -> jax.Array:
        return band_loss(
            jnp.concatenate((exp.gamma, mix)),
            exp.poles,
            jnp.column_stack((v, nv)),
            jnp.column_stack((w, nw)),
            jnp.asarray(exp.train_z),
            jnp.asarray(exp.quad),
        )

    ordinary_grad = jax.jit(jax.value_and_grad(band, argnums=(0, 1, 2)))
    adam = optax.adam(opt.network_lr)
    mix_adam = optax.adam(opt.mixing_lr)
    states = [adam.init(start), adam.init(start), mix_adam.init(mix)]

    @jax.jit
    def update(params: tuple, grads: tuple, state: list) -> tuple:
        changes, newstate = zip(
            *(
                o.update(d, s, p)
                for o, d, s, p in zip(
                    (adam, adam, mix_adam), grads, state, params, strict=True
                )
            ),
            strict=True,
        )
        return optax.apply_updates(params, changes), list(newstate)

    def backprop(
        params: dict, x: np.ndarray, scale: np.ndarray, gv: np.ndarray, gw: np.ndarray
    ) -> dict:
        pad = (-len(x)) % batch
        xx = np.pad(x, ((0, pad), (0, 0), (0, 0)), mode="edge")

        def reshape(adj: np.ndarray) -> np.ndarray:
            return np.pad(adj * scale, ((0, pad), (0, 0))).reshape(-1, batch, heads)

        return exp.bank.pull(
            params, xx.reshape(-1, batch, *xx.shape[1:]), reshape(gv), reshape(gw)
        )

    history = []
    for step in range(steps):
        v, w, _, x, weight = exp.fields(count, exp.training_chain)
        v, w = v[:, :n], w[:, :n]
        scale = weight[:, None] * gains
        nv, nw = batched(exp.bank.batched_fields, x, batch, ordinary)
        loss, (dg, dv, dw) = ordinary_grad(mix, nv * scale, nw * scale, v, w)
        normal_grad = backprop(ordinary, x, scale, np.asarray(dv), np.asarray(dw))
        target = np.column_stack((w, v)) @ targets
        prediction = batched(exp.bank.batched_values, x, batch, guided)[0] * scale
        error = prediction - target
        denom = np.sum(v[:, :ns] ** 2) / ns * heads
        guide_grad = backprop(guided, x, scale, 2 * error / denom, np.zeros_like(error))
        history.append([float(loss), np.sum(error**2) / denom])
        if not np.isfinite(history[-1]).all():
            raise FloatingPointError(f"Nonfinite extension loss at update {step}")
        (ordinary, guided, mix), states = update(
            (ordinary, guided, mix), (normal_grad, guide_grad, dg), states
        )
        if (step + 1) % 100 == 0 or step + 1 == steps:
            logger.info(
                "Extension update %d/%d, band loss %.4g, target loss %.4g",
                step + 1,
                steps,
                *history[-1],
            )
    _write_archive(
        UPath(output / "extension_networks.npz"),
        dict(
            **tree_to_npz({"ordinary": ordinary, "guided": guided}),
            gains=gains,
            mix=mix,
            targets=targets,
            selected_omega=exp.train_z[indices].real,
            selected_axes=exp.axes[axes],
            seed=seed,
            parent_step=parent_step,
            loss=history,
        ),
    )
    # One union density gives the three final spaces identical draws and weights.
    _, _, g, x, weight = exp.fields(opt.monitor_samples)
    pair = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), ordinary, guided)
    raw = batched(exp.bank.batched_values, x, batch, pair)[0] * weight[:, None]
    exp.p = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), parent, pair)
    exp.gains = np.r_[parent_gains, gains, gains]
    exp.density = Density(
        exp.density.center, np.r_[parent_norms, (raw**2).sum(0) / (g @ g)]
    )
    fits = [sample_factor(exp, opt.fit_samples) for _ in range(2)]
    blind = [sample_factor(exp, opt.blind_samples) for _ in range(opt.blind_groups)]
    norms, rho2, energy = _evaluate_extensions(exp, fits, blind, n, heads)
    _write_archive(
        UPath(output / "extension.npz"),
        dict(
            arms=["parent", "ordinary", "guided"],
            seed=seed,
            parent_step=parent_step,
            steps=steps,
            heads=heads,
            z=exp.z,
            axes=exp.axes,
            norm=norms,
            rho_squared=rho2,
            energies=energy,
            fit_samples=opt.fit_samples,
            blind_samples=opt.blind_samples,
            blind_source_mass=[
                (np.hsplit(r, 2)[1][:, :ns] ** 2).sum(0) / g2 for r, g2 in blind
            ],
        ),
    )


def _evaluate_extensions(
    exp: FrequencyExperiment, fits: list, blind: list, n: int, heads: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ns = len(exp.axes)
    opt = exp.opt
    parent_cols = np.arange(n)
    selections = [
        parent_cols,
        np.r_[parent_cols, n + np.arange(heads)],
        np.r_[parent_cols, n + heads + np.arange(heads)],
    ]
    shape = (len(selections), len(fits), len(blind), len(exp.z), ns)
    norms = np.empty(shape)
    rho2 = np.empty(shape)
    energy = np.full((3, len(fits), n + heads), np.nan)
    for arm, cols in enumerate(selections):
        for i, (r, g2) in enumerate(fits):
            w, v = np.hsplit(r, 2)
            model = projected_space(
                v[:, cols], w[:, cols], np.array([np.sqrt(g2)]), ns, opt.rank_tolerance
            )
            energy[arm, i, : len(model.energy)] = model.energy
            coeff = model.vectors @ model.amplitudes(exp.z)
            for j, (br, bg) in enumerate(blind):
                bw, bv = np.hsplit(br, 2)
                norms[arm, i, j], rho2[arm, i, j], _ = field_moments(
                    bv[:, cols], bw[:, cols], bg, coeff, exp.z
                )
    return norms, rho2, energy
