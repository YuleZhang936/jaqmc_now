# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Two-stage molecular LIT with joint spatial and frequency optimization."""

import hashlib
import logging
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from upath import UPath

from jaqmc.utils.checkpoint import tree_to_npz
from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.frequency import (
    FrequencyBank,
    band_loss,
    projected_space,
    rational_coefficients,
    simpson_grid,
)
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.inversion import lit_block_statistics
from jaqmc_contrib_lit.sampling import (
    Chains,
    Density,
    Guide,
    batched,
    metropolis_kernel,
)
from jaqmc_contrib_lit.workflow import _write_archive

logger = logging.getLogger(__name__)


def measurements(
    v: np.ndarray, w: np.ndarray, g: np.ndarray, c: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute norm and strong residual using the thin QR on this independent pool.

    Returns:
        Norm spectrum, relative equation residual and normalized source strengths.
    """
    r = np.linalg.qr(np.column_stack((w, v)), mode="r")
    ar, vr = np.split(r, 2, axis=1)
    norm, residual_squared, strengths = field_moments(vr, ar, g @ g, c, z)
    return norm, np.sqrt(residual_squared), strengths


def field_moments(
    v: np.ndarray, w: np.ndarray, g2: float, c: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return norm, squared relative residual and source mass on aligned fields."""
    x = v @ c
    source = v[:, : c.shape[2]]
    source_sq = (source**2).sum(0)
    diff = w @ c - z[:, None, None] * x - source
    return (
        (abs(x) ** 2).sum(1) / g2,
        (abs(diff) ** 2).sum(1) / source_sq,
        source_sq / g2,
    )


class FrequencySampler:
    """Neural fields and chain pools shared by frequency-domain methods."""

    def __init__(
        self,
        ground: Ground,
        cfg: LITConfig,
        omega: np.ndarray,
        axes: tuple[int, ...],
        seed: int,
    ) -> None:
        self.p: dict
        self.bank = FrequencyBank(ground, axes)
        self.axes = np.asarray(axes)
        self.opt = cfg.frequency
        self.z = omega + 1j * cfg.eta
        grid, self.quad = simpson_grid(omega[0], omega[-1], cfg.eta)
        self.train_z = grid + 1j * cfg.eta
        self.rng = np.random.default_rng(seed)
        self.guide = Guide(
            self.bank.atoms,
            self.bank.charges,
            self.bank.ne,
            np.geomspace(1, max(128, np.sqrt(2 * omega[-1]) / cfg.eta), 4),
        )

        def target(
            p: dict, center: jax.Array, norms: jax.Array, x: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            g = self.bank.batched_ground(x)
            s = (center - x.sum(1))[:, self.bank.axes] * g[:, None]
            heads = self.bank.batched_values(p, x)
            cols = jnp.column_stack((s, heads))
            logq = jax.scipy.special.logsumexp(
                2 * jnp.log(jnp.abs(cols)) - jnp.log(norms), axis=1
            )
            return logq, self.guide._logpdf(x, jnp, jax.scipy.special.logsumexp)

        self.kernels = metropolis_kernel(target)

    def calibrate(self, p: dict) -> None:
        x = self.guide.sample(self.rng, self.opt.presamples)
        weight = np.exp(-self.guide.logpdf(x) / 2)
        (ground_v,) = batched(self.bank.batched_ground, x, self.opt.batch_size)
        ground_sq = (ground_v * weight) ** 2
        center = ground_sq @ x.sum(1) / ground_sq.sum()
        src = (center - x.sum(1))[:, self.axes] * (ground_v * weight)[:, None]
        (heads,) = batched(self.bank.batched_values, x, self.opt.batch_size, p)
        norms = np.r_[(src**2).mean(0), ((heads * weight[:, None]) ** 2).mean(0)]
        if not np.isfinite(norms).all() or np.min(norms) <= 0:
            raise ValueError("Unresolved frequency-basis scale in guide calibration")
        self.gains = np.sqrt(norms[: len(self.axes)].mean() / norms[len(self.axes) :])
        self.density = Density(center, norms)
        self.initial_src_norm = (src**2).sum(0) / ground_sq.sum()

    def chain(self, n: int) -> Chains:
        return Chains(self.guide, np.random.default_rng(self.rng.integers(2**63)), n)

    def fields(self, count: int, chain: Chains | None = None) -> tuple:
        chain = self.chain(self.opt.eval_chains) if chain is None else chain
        x, logq = chain.draw(
            self.density, self.guide, self.p, self.kernels, count, self.opt
        )
        weights = np.exp(-logq / 2)
        src, act, g = batched(
            lambda xx: self.bank.source_fields(xx, self.density.center),
            x,
            self.opt.batch_size,
        )
        v, w = batched(self.bank.batched_fields, x, self.opt.batch_size, self.p)
        return (
            np.column_stack((src, v * self.gains)) * weights[:, None],
            np.column_stack((act, w * self.gains)) * weights[:, None],
            g * weights,
            x,
            weights,
        )


class FrequencyExperiment(FrequencySampler):
    def __init__(
        self,
        ground: Ground,
        cfg: LITConfig,
        omega: np.ndarray,
        axes: tuple[int, ...],
        seed: int,
    ) -> None:
        super().__init__(ground, cfg, omega, axes, seed)
        opt = self.opt
        self.p = self.bank.initialize(opt.functions, self.rng)
        self.gamma = jnp.asarray(
            self.rng.normal(size=(opt.functions + len(axes), opt.poles, len(axes)))
            * (1e-3 / np.sqrt(opt.poles))
        )
        self.poles = jnp.linspace(omega[0], omega[-1], opt.poles)
        self.calibrate(self.p)
        self.initial_network = self.p
        self.training_chain = self.chain(opt.chains)
        self.loss_grad = jax.jit(jax.value_and_grad(band_loss, argnums=(0, 1, 2, 3)))

    def gradient(
        self, chain: Chains | None = None, count: int | None = None
    ) -> tuple[jax.Array, tuple]:
        opt = self.opt
        v, w, _, x, weights = self.fields(
            opt.chains * opt.draws if count is None else count,
            self.training_chain if chain is None else chain,
        )
        val, (dg, dl, dv, dw) = self.loss_grad(
            self.gamma, self.poles, v, w, self.train_z, self.quad
        )
        ns = len(self.axes)
        dp = self.bank.pull_fields(
            self.p,
            x,
            weights[:, None] * self.gains,
            np.asarray(dv[:, ns:]),
            np.asarray(dw[:, ns:]),
            opt.batch_size,
        )
        return val, (dp, dg, dl)

    def monitor(self) -> tuple[float, float]:
        opt = self.opt
        v, w, g, _, _ = self.fields(opt.monitor_samples)
        c = np.asarray(
            rational_coefficients(self.gamma, self.poles, jnp.asarray(self.z))
        )
        _, rho, _ = measurements(v, w, g, c, self.z)
        score = float(rho.max())
        if not np.isfinite(score):
            raise FloatingPointError(
                "Nonfinite development residual in frequency training"
            )
        # The old and new mixtures have the same support. Absolute scales
        # share an unknown normalization and can be refreshed by ratios.
        norms = (v**2).sum(0) / np.r_[np.ones(len(self.axes)), self.gains] ** 2
        if not np.isfinite(norms).all() or norms.min() <= 0:
            raise FloatingPointError("Unresolved sampling scales at development check")
        self.density = Density(self.density.center, norms / (g @ g))
        dev_loss = float(
            band_loss(
                self.gamma,
                self.poles,
                jnp.asarray(v),
                jnp.asarray(w),
                jnp.asarray(self.train_z),
                jnp.asarray(self.quad),
            )
        )
        return score, dev_loss

    def train(self, path: UPath) -> tuple[list, int, float]:
        opt = self.opt
        schedules = [
            optax.cosine_decay_schedule(lr, opt.schedule_steps, alpha=0.001)
            for lr in (opt.network_lr, opt.mixing_lr, opt.pole_lr)
        ]
        network_schedule = schedules[0]
        if opt.network_lr_floor:
            schedules[0] = lambda step: jnp.maximum(
                network_schedule(step), opt.network_lr_floor
            )
        optimizers = [optax.adam(schedule) for schedule in schedules]

        def update(params: tuple, grad: tuple, state: tuple) -> tuple:
            changes, new_state = zip(
                *(
                    o.update(d, s, p)
                    for o, p, d, s in zip(optimizers, params, grad, state, strict=True)
                ),
                strict=True,
            )
            return optax.apply_updates(params, changes), new_state

        update = jax.jit(update)
        state = tuple(
            o.init(p)
            for o, p in zip(optimizers, (self.p, self.gamma, self.poles), strict=True)
        )
        history = []
        best = np.inf
        start = perf_counter()
        loss = np.nan
        for step in range(opt.steps + 1):
            if step % opt.monitor_every == 0 or step == opt.steps:
                score, dev_loss = self.monitor()
                if step == 0:
                    loss = dev_loss
                if score < best:
                    best = score
                    chosen = (self.p, self.gamma, self.poles, self.density, step)
                    _write_archive(
                        path / "frequency_best.npz",
                        dict(
                            step=step,
                            gamma=self.gamma,
                            poles=self.poles,
                            center=self.density.center,
                            norms=self.density.norms,
                            gains=self.gains,
                            axes=self.axes,
                            **tree_to_npz({"networks": self.p}),
                        ),
                    )
                history.append((step, loss, score, perf_counter() - start, dev_loss))
                logger.info(
                    "Frequency step %d, loss %.5g, development max rho %.5g, %.1f s",
                    step,
                    loss,
                    score,
                    history[-1][3],
                )
            if step == opt.steps:
                break
            val, grad = self.gradient()
            (self.p, self.gamma, self.poles), state = update(
                (self.p, self.gamma, self.poles), grad, state
            )
            loss = float(val)
            if not np.isfinite(loss):
                raise FloatingPointError("Nonfinite band loss during joint training")
        self.p, self.gamma, self.poles, self.density, step = chosen
        return history, step, perf_counter() - start

    def finish(self) -> dict:
        opt = self.opt
        ns = len(self.axes)
        train_c = np.asarray(
            rational_coefficients(self.gamma, self.poles, jnp.asarray(self.z))
        )
        coeff = [train_c]
        result = {}
        for label in ("fit", "refit"):
            v, w, g, _, _ = self.fields(opt.fit_samples)
            model = projected_space(v, w, g, ns, opt.rank_tolerance)
            c = model.vectors @ model.amplitudes(self.z)
            coeff.append(c)
            result.update(
                {
                    f"{label}_energies": model.energy,
                    f"{label}_pole_norm": (abs(model.amplitudes(self.z)) ** 2).sum(1),
                    f"{label}_dipoles": model.dipoles,
                    f"{label}_source_gram": v[:, :ns].T @ v[:, :ns] / (g @ g),
                    f"{label}_coefficients": c,
                }
            )
        norms = []
        residual = []
        strengths = []
        position_sum = []
        tail = []
        weight_stats = []
        region_stats = []
        region_counts = []
        digest = hashlib.sha256()
        all_c = np.concatenate(coeff)
        all_z = np.tile(self.z, len(coeff))
        for k in range(opt.blind_groups):
            v, w, g, x, _ = self.fields(opt.blind_samples)
            digest.update(x.tobytes())
            position_sum.append((g**2) @ x.sum(1) / (g @ g))
            y, r, src = measurements(v, w, g, all_c, all_z)
            y = y.reshape(len(coeff), len(self.z), ns)
            r = r.reshape(y.shape)
            norms.append(y)
            residual.append(r)
            strengths.append(src)
            distances = np.linalg.norm(
                x[:, :, None, :] - np.asarray(self.bank.atoms), axis=-1
            ).min(2)
            radius = distances.max(1)
            vv = v[:, :ns] ** 2
            weight_stats.append(
                np.r_[(g @ g) ** 2 / (g**4).sum(), vv.sum(0) ** 2 / (vv**2).sum(0)]
            )
            near = distances.min(1)
            masks = [near < 1.0, *(radius > r for r in (5.0, 15.0, 40.0))]
            regions = []
            for mask in masks:
                cols = np.column_stack((g[mask], v[mask]))
                if len(cols):
                    maximum = np.max(abs(cols), axis=0)
                    squared = (cols / np.where(maximum > 0, maximum, 1.0)) ** 2
                    den = (squared**2).sum(0)
                    regions.append(
                        np.divide(
                            squared.sum(0) ** 2,
                            den,
                            out=np.zeros_like(den),
                            where=den > 0,
                        )
                    )
                else:
                    regions.append(np.zeros(v.shape[1] + 1))
            region_stats.append(regions)
            region_counts.append([mask.sum() for mask in masks])
            local = []
            for cutoff in (5.0, 15.0, 40.0):
                use = radius > cutoff
                if use.any():
                    # Tail contributions use the full ground normalization.
                    rt = np.linalg.qr(v[use], mode="r")
                    mass = (abs(rt @ coeff[-1]) ** 2).sum(1) / (g @ g)
                else:
                    mass = np.zeros_like(y[-1])
                local.append(mass)
            tail.append(local)
            logger.info(
                "Blind frequency group %d/%d evaluated", k + 1, opt.blind_groups
            )
        y = np.asarray(norms)
        rho = np.asarray(residual)
        src = np.asarray(strengths)
        # Each group estimates a normalized integral. Equal-size independent
        # groups provide repeatability errors at fixed functions and coefficients.
        norm = y.mean(0)
        rel = np.sqrt((rho**2 * src[:, None, None, :]).mean(0) / src.mean(0))
        n = opt.blind_groups
        rho_jack = np.sqrt(
            ((rho**2 * src[:, None, None, :]).sum(0) - (rho**2 * src[:, None, None, :]))
            / (src.sum(0) - src)[:, None, None, :]
        )
        delta = rel * np.sqrt(src.mean(0)) / self.z.imag[:, None]
        bound = 2 * np.sqrt(norm) * delta + delta**2
        valid = (rel <= 0.01) & (bound <= norm * 0.02 / 1.02)
        group_delta = rho * np.sqrt(src[:, None, None, :]) / self.z.imag[:, None]
        group_pass = (rho <= 0.01) & (
            2 * np.sqrt(y) * group_delta + group_delta**2 <= y * 0.02 / 1.02
        )
        result.update(
            method="frequency_galerkin",
            axis_indices=self.axes,
            training_omega=self.train_z.real,
            mixing=self.gamma,
            training_poles=self.poles,
            source_centers=self.density.center,
            guide_source_strength=self.initial_src_norm,
            source_strength=src.mean(0),
            source_strength_se=src.std(0, ddof=1) / np.sqrt(n),
            blind_position_sum=position_sum,
            coefficients=coeff[-1],
            rational_coefficients=train_c,
            stage_names=["rational", "fit", "refit"],
            stage_norm=norm,
            stage_residual=rel,
            stage_norm_se=y.std(0, ddof=1) / np.sqrt(n),
            stage_residual_se=rho_jack.std(0) * np.sqrt(n - 1),
            stage_norm_by_group=y,
            stage_residual_by_group=rho,
            stage_error_bound=bound,
            stage_internal_pass=valid,
            stage_group_internal_pass=group_pass,
            internal_residual_passed=(rel <= 0.01).all(axis=(1, 2)),
            protocol_passed=bool(
                valid[1:].all()
                and group_pass[:, 1:].all()
                and n >= 5
                and opt.blind_samples >= 65536
                and opt.fit_samples >= 131072
            ),
            validation_pool="blind",
            tail_radii=[5.0, 15.0, 40.0],
            tail_norm_by_group=tail,
            blind_importance_ess=weight_stats,
            region_names=[
                "any_electron_within_1",
                "outer_electron_beyond_5",
                "outer_electron_beyond_15",
                "outer_electron_beyond_40",
            ],
            regional_ess=region_stats,
            regional_counts=region_counts,
            network_parameter_change=np.sqrt(
                sum(
                    float(jnp.vdot(x - y, x - y))
                    for x, y in zip(
                        jax.tree.leaves(self.p),
                        jax.tree.leaves(self.initial_network),
                        strict=True,
                    )
                )
            ),
            signed_lit=norm[-1].T,
            norm_lit=norm[-1].T,
            broadened=norm[-1].T * self.z.imag / np.pi,
            signed_lit_jackknife_blocks=y[:, -1].transpose(2, 1, 0),
            equation_relative_residual=rel[-1].T,
            worst_relative_residual=rel[-1].max(1),
            error_bound_monitor=bound[-1].T,
            error_d_valid=np.isfinite(bound[-1].T),
            eval_pool_sha256=[digest.hexdigest()] * ns,
            fit_samples=opt.fit_samples,
            blind_samples=opt.blind_samples,
        )
        stat = lit_block_statistics(result["signed_lit_jackknife_blocks"])
        result.update(
            signed_lit_standard_error=stat.standard_error,
            signed_lit_covariance=stat.covariance,
        )
        return result


def run_frequency(
    ground: Ground,
    cfg: LITConfig,
    omega: np.ndarray,
    axes: tuple[int, ...],
    seed: int,
    path: UPath,
) -> dict:
    experiment = FrequencyExperiment(ground, cfg, omega, axes, seed)
    history, step, seconds = experiment.train(path)
    result = experiment.finish()
    result.update(
        training_history=history,
        training_history_columns=[
            "step",
            "batch_loss",
            "development_max_rho",
            "elapsed_seconds",
            "development_band_loss",
        ],
        selected_step=step,
        adam_updates=cfg.frequency.steps,
        training_seconds=seconds,
    )
    return result
