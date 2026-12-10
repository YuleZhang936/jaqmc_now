# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Full-grid optimization on independent coefficient and strong-residual pools."""

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.linalg import eigh

from jaqmc_contrib_lit.config import ResponseConfig
from jaqmc_contrib_lit.galerkin import (
    UnresolvedRank,
    blind_metrics,
    equilibrate,
    loss_gradient,
    metrics,
    solve,
    source_space,
    tensor_blocks,
)
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.inversion import lit_block_statistics
from jaqmc_contrib_lit.network import ResponseNetwork
from jaqmc_contrib_lit.sampling import (
    Chains,
    Density,
    Guide,
    batched,
    calibrate,
    make_kernel,
)

logger = logging.getLogger(__name__)


@dataclass
class Pool:
    x: np.ndarray
    v: np.ndarray
    a: np.ndarray
    weight: np.ndarray
    g2: np.ndarray
    logq: np.ndarray
    ground_defect: np.ndarray

    def normalized(self) -> tuple[np.ndarray, np.ndarray]:
        scale = np.sqrt(self.g2.sum())
        return self.v / scale, self.a / scale


def pool(
    net: ResponseNetwork,
    p: dict,
    guide: Guide,
    density: Density,
    chains: Chains,
    count: int,
    opt: ResponseConfig,
) -> Pool:
    x, logq = chains.draw(density, guide, p, net.sampling_kernels, count, opt)
    g, hg, dg = batched(net.ground_fields, x, opt.batch_size)
    chi, hchi = batched(net.batched_fields, x, opt.batch_size, p)
    d = density.center - x.sum(1)
    w = np.exp(-0.5 * logq)
    v = np.column_stack((d * g[:, None], chi)) * w[:, None]
    a = np.column_stack((d * hg[:, None] + dg, hchi)) * w[:, None]
    if not np.isfinite(v).all() or not np.isfinite(a).all():
        raise FloatingPointError("Nonfinite full-space field or Hamiltonian image")
    return Pool(x, v, a, w, (g * w) ** 2, logq, hg * w)


class Trainer:
    def __init__(
        self,
        ground: Ground,
        omega: np.ndarray,
        eta: float,
        opt: ResponseConfig,
        seed: int,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.omega = omega
        self.eta = eta
        self.opt = opt
        lengths = np.geomspace(1, max(1, np.sqrt(2 * max(omega)) / eta), 4)
        self.guide = Guide(
            ground.data.atoms,
            ground.data.charges,
            sum(ground.system.electron_spins),
            lengths,
        )
        self.net = ResponseNetwork(ground, lengths)
        self.net.sampling_kernels = make_kernel(self.net, self.guide)
        self.p = self.net.initialize(opt.heads, opt.determinants, self.rng)
        normals = calibrate(
            self.net, self.p, self.guide, self.rng, opt.presamples, opt.batch_size
        )
        self.p["heads"]["gain"] = 1 / jnp.sqrt(normals.norms[3:])
        normals.norms[3:] = 1
        self.density = normals
        self.num_chains = opt.chains
        self.train_size = opt.draws * opt.chains
        self.max_train_size = self.train_size * 2**opt.max_pool_doublings
        self.history: list[tuple] = []
        self.times = dict(
            training=0.0,
            monitoring=0.0,
            expansion=0.0,
            contraction=0.0,
            final_coefficients=0.0,
            blind=0.0,
        )
        self.make_chains()

    def chain(self) -> Chains:
        return Chains(
            self.guide, np.random.default_rng(self.rng.integers(2**63)), self.num_chains
        )

    def make_chains(self) -> None:
        self.coef_chain, self.loss_chain = self.chain(), self.chain()

    def draw(self, n: int, chain: Chains | None = None) -> Pool:
        return pool(
            self.net,
            self.p,
            self.guide,
            self.density,
            chain or self.chain(),
            n,
            self.opt,
        )

    def gradient(
        self, ps: tuple[Pool, Pool], pairs: tuple[tuple[jax.Array, jax.Array], ...]
    ) -> dict:
        grad = jax.tree.map(jnp.zeros_like, self.p)
        for data, (gv, ga) in zip(ps, pairs, strict=True):
            weights = data.weight / np.sqrt(data.g2.sum())
            bs = self.opt.batch_size
            for i in range(0, len(weights), bs):
                sl = slice(i, i + bs)
                x = data.x[sl]
                pad = bs - len(x)

                def cot(t: jax.Array) -> np.ndarray:
                    return np.pad(
                        np.asarray(t[sl, 3:]) * weights[sl, None], ((0, pad), (0, 0))
                    )

                inc = self.net.pull(
                    self.p,
                    np.pad(x, ((0, pad), (0, 0), (0, 0)), mode="edge"),
                    cot(gv),
                    cot(ga),
                )
                grad = jax.tree.map(jnp.add, grad, inc)
        return grad

    def inspect(
        self, c: np.ndarray, z: np.ndarray, count: int, bootstrap: bool = False
    ) -> tuple[Pool, tuple[np.ndarray, ...], dict]:
        d = self.draw(count)
        contraction_start = perf_counter()
        blocks = tensor_blocks(d.v, d.a, d.g2, c, z, self.num_chains)
        m = (
            blind_metrics(blocks, z.imag[0], self.rng, self.opt.bootstrap)
            if bootstrap
            else metrics(*(x.sum(0) for x in blocks), eta=z.imag[0])
        )
        self.times["contraction"] += perf_counter() - contraction_start
        return d, blocks, m

    def update_segment(
        self,
        steps: int,
        z: np.ndarray,
        transform: np.ndarray | None,
        previous_norm: np.ndarray | None,
        final: bool,
        optimizer: optax.GradientTransformation,
        state: optax.OptState,
        rate: float,
    ) -> tuple[optax.OptState, float]:
        for index in range(steps):
            coef = self.draw(self.train_size, self.coef_chain)
            independent = self.draw(self.train_size, self.loss_chain)
            v, a = coef.normalized()
            y, k = independent.normalized()
            if transform is None:
                transform = source_space(v, self.opt.rank_tolerance, self.num_chains)
            basis = equilibrate(v, transform, self.opt.rank_tolerance)
            if previous_norm is None:
                _, previous_norm, _ = solve(v, a, basis, z, self.opt.rank_tolerance)
            tau = z.imag**2 * (0.02 / 1.02) * np.linalg.eigvalsh(previous_norm)[:, 0]
            if not np.all(tau > 0):
                raise UnresolvedRank("Unresolved model polarization spectrum")
            value, deriv = loss_gradient(v, a, y, k, basis, z, tau, final)
            grad = self.gradient(
                (coef, independent), ((deriv[0], deriv[1]), (deriv[2], deriv[3]))
            )
            updates, state = optimizer.update(grad, state, self.p)
            self.p = optax.apply_updates(
                self.p, jax.tree.map(lambda q: -rate * q, updates)
            )
            if not np.isfinite(float(value)) or not all(
                np.isfinite(np.asarray(u)).all() for u in jax.tree.leaves(self.p)
            ):
                raise FloatingPointError(
                    f"Nonfinite full-grid gradient at segment update {index + 1}"
                )
            if index == 0 or (index + 1) % 100 == 0:
                logger.info(
                    "Segment update %d, loss %.4g, %d retained directions",
                    index + 1,
                    float(value),
                    basis.shape[1],
                )
        return state, float(value)

    @staticmethod
    def monitor_error(
        blocks: tuple[np.ndarray, ...], result: dict, eta: float, final: bool
    ) -> tuple[float, float]:
        def target(m: dict) -> float:
            return float(m["score"].max() if final else m["worst"].max() / 0.1)

        jack = [
            target(metrics(*(b.sum(0) - b[i] for b in blocks), eta=eta))
            for i in range(len(blocks[0]))
        ]
        se = (
            np.sqrt(len(jack) - 1) * np.std(jack) if np.isfinite(jack).all() else np.inf
        )
        return target(result), se

    def double_check(
        self, t: np.ndarray, z: np.ndarray, target: float, se: float, final: bool
    ) -> bool:
        bigger = self.draw(2 * self.train_size)
        bv, ba = bigger.normalized()
        try:
            c, _, _ = solve(bv, ba, t, z, self.opt.rank_tolerance)
        except UnresolvedRank:
            return False
        _, blocks, m = self.inspect(c, z, 2 * self.opt.monitor_samples)
        score, error = self.monitor_error(blocks, m, z.imag[0], final)
        return bool(abs(score - target) <= np.hypot(se, error))

    def increase_training_samples(self, reason: str) -> None:
        if self.train_size >= self.max_train_size:
            raise UnresolvedRank(f"Training pool budget exhausted: {reason}")
        self.train_size *= 2
        self.make_chains()
        logger.warning(
            "Increasing each training pool to %d: %s", self.train_size, reason
        )

    def fit_fresh(
        self, z: np.ndarray, count: int, limit: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        while True:
            data = self.draw(count)
            v, a = data.normalized()
            try:
                t = source_space(v, self.opt.rank_tolerance, self.num_chains)
                c, norm, e = solve(v, a, t, z, self.opt.rank_tolerance)
            except UnresolvedRank:
                if 2 * count > limit:
                    raise
                count *= 2
                continue
            return t, c, norm, e, count

    def train(self, save_monitor: Callable[[int, dict], None]) -> tuple[int, float]:
        opt = self.opt
        optimizer = optax.scale_by_adam()
        state = optimizer.init(self.p)
        lr = opt.learning_rate
        step = 0
        stage = 0
        scales = (8, 4, 2, 1)
        growth: list[float] = []
        count_at_capacity = 0
        trend: list[tuple[float, float]] = []
        best = None
        t = None
        prev_norm = None
        initial = self.p
        while step < opt.max_steps and stage < 4:
            z = self.omega + 1j * self.eta * scales[stage]
            begin = perf_counter()
            steps = min(opt.segment_steps, opt.max_steps - step)
            before = self.p
            try:
                state, value = self.update_segment(
                    steps, z, t, prev_norm, stage == 3, optimizer, state, lr
                )
            except UnresolvedRank as error:
                self.p = before
                self.increase_training_samples(str(error))
                t = prev_norm = None
                self.times["training"] += perf_counter() - begin
                continue
            step += steps
            count_at_capacity += steps
            self.times["training"] += perf_counter() - begin
            begin = perf_counter()
            # The monitor freezes coefficients estimated with the updated network.
            t, c, prev_norm, _, new_count = self.fit_fresh(
                z, self.train_size, self.max_train_size
            )
            self.train_size = new_count
            d, blocks, m = self.inspect(c, z, opt.monitor_samples)
            target, se = self.monitor_error(blocks, m, z.imag[0], stage == 3)
            self.history.append(
                (
                    step,
                    scales[stage],
                    self.p["heads"]["weight"].shape[0],
                    t.shape[1],
                    float(value),
                    target,
                    se,
                    lr,
                    self.train_size,
                )
            )
            logger.info(
                "Update %d, width %.4g, monitor residual %.3g, target %.3g",
                step,
                z.imag[0],
                m["worst"].max(),
                target,
            )
            guide_weight = np.exp(self.guide.logpdf(d.x) - d.logq).sum()
            self.density = Density(
                self.density.center, (d.v * d.v).sum(0) / guide_weight
            )
            save_monitor(
                step,
                dict(
                    step=step,
                    stage=stage,
                    omega=self.omega,
                    eta=float(z.imag[0]),
                    monitor_target=target,
                    monitor_standard_error=se,
                    coefficient_samples=self.train_size,
                    response_parameters=self.p,
                    adam_state=state,
                    learning_rate=lr,
                    source_centers=self.density.center,
                    density_norms=self.density.norms,
                    basis_transform=t,
                    coefficients=c,
                    model_norm=prev_norm,
                ),
            )
            self.times["monitoring"] += perf_counter() - begin
            if target <= 1:
                stage += 1
                best = None
                prev_norm = None
                t = None
                trend = []
                count_at_capacity = 0
                growth = []
                continue
            if (
                best is not None
                and np.isfinite(target)
                and target > best[0] + np.hypot(se, best[1])
            ):
                self.p, state = best[2:4]
                self.density = best[4]
                prev_norm = best[5]
                lr *= 0.5
                t = None
                self.make_chains()
                trend = []
                continue
            if best is None or target < best[0]:
                best = (target, se, self.p, state, self.density, prev_norm)
            trend.append((target, se))
            if count_at_capacity < 2000 or len(trend) < 4 or step >= opt.max_steps:
                continue
            recent = np.array(trend[-4:])
            improve = 1 - recent[1:, 0] / recent[:-1, 0]
            if not (np.all(np.isfinite(improve)) and np.all(improve < 0.05)):
                continue
            # Cross-check estimation at double the sample count before growth.
            if np.any(recent[:, 1] > 0.05 * recent[:, 0]) or not self.double_check(
                t, z, target, se, stage == 3
            ):
                self.increase_training_samples("unresolved capacity stagnation")
                trend = []
                continue
            begin = perf_counter()
            widen = len(growth) >= 2 and target > 0.9 * growth[-2]
            growth = [] if widen else growth
            growth.append(target)
            old_heads = self.p["heads"]["weight"].shape[0]
            self.p = self.net.grow(self.p, widen, self.rng)
            self.density = calibrate(
                self.net,
                self.p,
                self.guide,
                self.rng,
                opt.presamples,
                opt.batch_size,
                self.density.center,
            )
            new_norms = self.density.norms[3 + old_heads :]
            gain = self.p["heads"]["gain"]
            self.p["heads"]["gain"] = gain.at[old_heads:].divide(jnp.sqrt(new_norms))
            new_norms[:] = 1
            state = optimizer.init(self.p)
            self.make_chains()
            t = prev_norm = best = None
            trend = []
            count_at_capacity = 0
            self.times["expansion"] += perf_counter() - begin
        change = np.linalg.norm(
            np.asarray(self.p["single"][0]["kernel"])[
                ..., : initial["single"][0]["kernel"].shape[-1]
            ]
            - np.asarray(initial["single"][0]["kernel"])
        )
        return stage, float(change)

    def finish(self, stage: int, axes: tuple[int, ...]) -> dict:
        opt = self.opt
        begin = perf_counter()
        z = self.omega + 1j * self.eta
        _, c, _, e, final_count = self.fit_fresh(
            z, opt.final_samples, opt.final_samples * 2**opt.max_pool_doublings
        )
        self.times["final_coefficients"] = perf_counter() - begin
        begin = perf_counter()
        groups = []
        sums = []
        dig = hashlib.sha256()
        ground_ess = []
        extremes = []
        autocorr = []
        variance = []
        dipoles = []
        ground_norms = []
        for _ in range(opt.blind_groups):
            d, blocks, m = self.inspect(c, z, opt.blind_samples, True)
            dig.update(d.x.tobytes())
            groups.append(m)
            sums.append(tuple(b.sum(0) for b in blocks))
            ground_ess.append(d.g2.sum() ** 2 / (d.g2 @ d.g2))
            variance.append(d.ground_defect @ d.ground_defect / d.g2.sum())
            nuclei = np.asarray(self.net.charges) @ np.asarray(self.net.atoms)
            dipoles.append(nuclei - d.g2 @ d.x.sum(1) / d.g2.sum())
            ground_norms.append(
                d.g2.sum() / np.exp(self.guide.logpdf(d.x) - d.logq).sum()
            )
            # Diagnose the largest source-relative residual frequency in each group.
            j = int(m["worst"].argmax())
            r = (d.a - z[j] * d.v) @ c[j] - d.v[:, :3]

            _, dirs = eigh(m["t"][j], m["g"])
            power = abs(r @ dirs[:, -1]) ** 2
            extremes.append(power.max() / power.sum() if power.sum() > 0 else 0.0)
            chain = power.reshape(self.num_chains, -1)
            if (
                chain.shape[1] > 1
                and np.std(chain[:, :-1]) > 0
                and np.std(chain[:, 1:]) > 0
            ):
                autocorr.append(
                    np.corrcoef(chain[:, :-1].ravel(), chain[:, 1:].ravel())[0, 1]
                )
            else:
                autocorr.append(np.nan)
        total = tuple(np.array(t) for t in zip(*sums, strict=True))
        aggregate = metrics(*(b.sum(0) for b in total), eta=self.eta)
        selected = np.asarray(axes)
        signed = aggregate["stationary"][:, selected, selected].T

        ng = opt.blind_groups
        jack = np.stack(
            [
                ng * signed
                - (ng - 1)
                * ((total[3].sum(0) - total[3][k]) / (total[0].sum() - total[0][k]))[
                    :, selected, selected
                ].T
                for k in range(ng)
            ],
            axis=-1,
        )
        stats = lit_block_statistics(jack)
        rel = np.sqrt(
            aggregate["t"][:, selected, selected].real.T
            / np.diag(aggregate["g"])[selected, None]
        )
        by_group = np.stack(
            [
                np.sqrt(
                    m["t"][:, selected, selected].real.T
                    / np.diag(m["g"])[selected, None]
                )
                for m in groups
            ],
            axis=-1,
        )
        upper = np.array([m["global_upper"] for m in groups])
        self.times["blind"] = perf_counter() - begin
        return dict(
            signed_lit=signed,
            norm_lit=aggregate["norm"][:, selected, selected].real.T,
            broadened=signed * self.eta / np.pi,
            axis_indices=selected,
            signed_lit_jackknife_blocks=jack,
            signed_lit_covariance=stats.covariance,
            signed_lit_standard_error=stats.standard_error,
            eval_pool_sha256=[dig.hexdigest()] * len(axes),
            residual_by_group=by_group,
            equation_relative_residual=rel,
            error_bound_monitor=aggregate["t"][:, selected, selected].real.T
            / self.eta**2,
            error_d_valid=np.isfinite(rel),
            source_gram=aggregate["g"],
            residual_tensor=aggregate["t"],
            stationary_tensor=aggregate["stationary"],
            norm_tensor=aggregate["norm"],
            worst_relative_residual=aggregate["worst"],
            tensor_error_bound=aggregate["bound"],
            blind_score_upper=upper,
            point_score_upper=np.array([m["point_upper"] for m in groups]),
            blind_bound_upper=np.array([m["bound_upper"] for m in groups]),
            blind_least_lower=np.array([m["least_lower"] for m in groups]),
            blind_criteria_passed=bool(
                np.all(upper <= 1) and all(np.all(m["score"] <= 1) for m in groups)
            ),
            protocol_passed=bool(
                stage == 4
                and ng >= 5
                and final_count >= 262144
                and opt.blind_samples >= 131072
                and np.all(upper <= 1)
                and all(np.all(m["score"] <= 1) for m in groups)
            ),
            blind_worst_residual=np.array([m["worst"] for m in groups]),
            final_sample_count=final_count,
            blind_samples_per_group=opt.blind_samples,
            blind_dipole_mean=dipoles,
            blind_ground_norm=ground_norms,
            stages_completed=stage,
            training_history=np.asarray(self.history),
            validation_ground_ess=ground_ess,
            validation_ground_energy_mse=variance,
            maximum_residual_sample_fraction=extremes,
            residual_lag1=autocorr,
            ritz_energies=e,
            coefficients=c,
            source_centers=self.density.center,
            density_norms=self.density.norms,
            dipole_mean=np.asarray(self.net.charges) @ np.asarray(self.net.atoms)
            - self.density.center,
            **{f"{k}_seconds": v for k, v in self.times.items()},
        )
