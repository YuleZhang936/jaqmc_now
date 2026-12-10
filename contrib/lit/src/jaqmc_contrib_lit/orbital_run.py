# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent fits and held-out diagnostics for the frozen orbital experiment."""

import hashlib
import logging
import resource
from collections.abc import Iterator
from dataclasses import dataclass, field
from time import perf_counter

import jax
import numpy as np
from upath import UPath

from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.orbital import OrbitalPools, Ritz, fit_spaces
from jaqmc_contrib_lit.orbital_learning import ColumnBank, correction, train_low_states

logger = logging.getLogger(__name__)


def prepare(
    pools: OrbitalPools, omega: np.ndarray, eta: float, path: UPath
) -> list[dict[str, Ritz]]:
    """Fit both nested spaces and checkpoint both independent Ritz pencils.

    Returns:
        Determinant and tangent models from each fit, including rank controls.
    """
    opt = pools.opt
    fits = []
    for label, count in [("fit", opt.fit_samples), ("refit", opt.refit_samples)]:
        start = perf_counter()
        sample = pools.draw(count)
        sampling_time = perf_counter() - start
        field_start = pools.field_seconds
        logger.info(
            "%s: %d new samples in %.1f s", label, count, perf_counter() - start
        )
        s, h = pools.matrices(sample)
        field_seconds = pools.field_seconds - field_start
        logger.info(
            "%s: measured %d-column pencil in %.1f s",
            label,
            len(s),
            perf_counter() - start,
        )
        diagonalize = perf_counter()
        spaces = fit_spaces(s, h, pools.basis.ndet, (opt.rank_tolerance, 1e-6, 1e-10))
        solve_seconds = perf_counter() - diagonalize
        matrix_seconds = diagonalize - start - sampling_time - field_seconds
        fields: dict = {}
        for name, model in spaces.items():
            prefix = "tangent" if name == f"{opt.rank_tolerance:g}" else name
            fields.update(
                {
                    f"{prefix}_energies": model.energy,
                    f"{prefix}_dipoles": model.dipoles,
                    f"{prefix}_sum_rule_relative_error": np.linalg.norm(
                        model.dipoles.T @ model.dipoles - s[:3, :3]
                    )
                    / np.linalg.norm(s[:3, :3]),
                    f"{prefix}_norm_tensor": model.norm(omega + 1j * eta),
                }
            )
            if prefix in ("tangent", "determinant"):
                fields[prefix + "_vectors"] = model.vectors
            logger.info(
                "%s/%s: retained %d directions", label, prefix, len(model.energy)
            )
        with (path / f"orbital_{label}.npz").open("wb") as stream:
            np.savez(
                stream,
                allow_pickle=False,
                omega=omega,
                eta=eta,
                source_gram=s[:3, :3],
                ground_step=pools.basis.ground.step,
                ground_energy=pools.basis.ground.energy,
                density_norms=pools.density.norms,
                source_centers=pools.density.center,
                zero_tangents=pools.zero_tangents,
                sample_count=count,
                sampling_seconds=sampling_time,
                field_seconds=field_seconds,
                matrix_seconds=matrix_seconds,
                eigensolve_seconds=solve_seconds,
                seconds=perf_counter() - start,
                **fields,
            )
        fits.append(
            {
                "determinant": spaces["determinant"],
                "tangent": spaces[f"{opt.rank_tolerance:g}"],
            }
        )
    return fits


def load_fits(path: UPath) -> list[dict[str, Ritz]]:
    return [
        {
            key: Ritz(d[f"{key}_energies"], d[f"{key}_vectors"], d[f"{key}_dipoles"])
            for key in ("determinant", "tangent")
        }
        for d in _archives(path)
    ]


def _archives(path: UPath) -> Iterator[np.lib.npyio.NpzFile]:
    for label in ("fit", "refit"):
        with (
            (path / f"orbital_{label}.npz").open("rb") as stream,
            np.load(stream) as data,
        ):
            yield data


def compare_clusters(
    reference: Ritz, other: Ritz, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    from scipy.optimize import linear_sum_assignment

    from jaqmc_contrib_lit.orbital_validation import peak_clusters

    a, aw = peak_clusters(reference, z)
    b, bw = peak_clusters(other, z)
    if not len(a) or not len(b):
        return np.array([]), np.array([]), False
    i, j = linear_sum_assignment(abs(a[:, None] - b))
    drift = abs(a[i] - b[j])
    strength = np.linalg.norm(aw[i] - bw[j], axis=(1, 2)) / np.maximum(
        np.linalg.norm(aw[i], axis=(1, 2)), 1e-300
    )
    return (
        drift,
        strength,
        bool(
            len(a) == len(b)
            and len(z) > 1
            and np.all(drift < np.min(np.diff(z.real)) / 2)
            and np.all(strength < 0.02)
            and np.all(np.trace(aw[i], axis1=1, axis2=2) > 0)
        ),
    )


def assess(
    pools: OrbitalPools,
    fits: list[dict[str, Ritz]],
    sample: tuple[np.ndarray, np.ndarray],
    omega: np.ndarray,
    eta: float,
    axes: tuple[int, ...],
    path: UPath,
) -> dict:

    from jaqmc_contrib_lit.galerkin import metrics
    from jaqmc_contrib_lit.inversion import lit_block_statistics
    from jaqmc_contrib_lit.orbital_validation import (
        evaluate,
        minres_checks,
        peak_clusters,
        project,
        root_energy_checks,
    )

    z = omega + 1j * eta
    checked = {}
    stable = True
    for label, data in zip(("fit", "refit"), _archives(path), strict=True):
        index = int(label == "refit")
        chosen = fits[index]["tangent"]
        for key in ("1e-06", "1e-10"):
            if key + "_energies" not in data:
                continue
            other = Ritz(data[key + "_energies"], np.empty(0), data[key + "_dipoles"])
            dw, ds, ok = compare_clusters(chosen, other, z)
            checked.update(
                {f"{label}_{key}_peak_drift": dw, f"{label}_{key}_strength_change": ds}
            )
            stable &= ok
    dw, ds, ok = compare_clusters(fits[0]["tangent"], fits[1]["tangent"], z)
    checked.update(refit_peak_drift=dw, refit_strength_change=ds)
    stable &= ok
    final = {}
    for label, spaces in zip(("fit", "refit"), fits, strict=True):
        projections = project(pools, sample, list(spaces.values()))
        for (space, model), proj in zip(spaces.items(), projections, strict=True):
            logger.info(
                "Independent %s/%s strong equation check, rank %d",
                label,
                space,
                len(model.energy),
            )
            blocks, root = evaluate(proj, model, z, pools.opt.chains)
            sums = tuple(b.sum(0) for b in blocks)
            m = metrics(*sums, eta=eta)
            # Fit C* on one half of the development chains and check on the other.
            extras = minres_checks(proj, model, z, m["worst"], pools.opt.chains)
            extras.update(root_energy_checks(pools, sample, model, z, proj))
            centers, weight = peak_clusters(model, z)
            out = dict(
                omega=omega,
                eta=eta,
                stationary_tensor=m["stationary"],
                norm_tensor=m["norm"],
                worst_relative_residual=m["worst"],
                bound=m["bound"],
                score=m["score"],
                source_gram=m["g"],
                root_energies=model.energy,
                root_dipoles=model.dipoles,
                peak_centers=centers,
                cluster_strength=weight,
                **root,
                **extras,
            )
            with (path / f"{label}_{space}_development.npz").open("wb") as stream:
                np.savez_compressed(stream, **out)
            if label == "refit" and space == "tangent":
                a = np.asarray(axes)
                signed = m["stationary"][:, a, a].T
                n = len(blocks[0])
                jk = np.stack(
                    [
                        n * signed
                        - (n - 1)
                        * (sums[3] - blocks[3][i])[:, a, a].T
                        / (sums[0] - blocks[0][i])
                        for i in range(n)
                    ],
                    axis=-1,
                )
                stat = lit_block_statistics(jk)
                residual = np.sqrt(m["t"][:, a, a].real.T / np.diag(m["g"])[a, None])
                left = metrics(
                    *(
                        total[None, ...] - block
                        for total, block in zip(sums, blocks, strict=True)
                    ),
                    eta=eta,
                )
                final = dict(
                    residual_delete_block=left["worst"],
                    bound_delete_block=left["bound"],
                    score_delete_block=left["score"],
                    signed_lit=signed,
                    norm_lit=m["norm"][:, a, a].real.T,
                    broadened=signed * eta / np.pi,
                    axis_indices=a,
                    signed_lit_jackknife_blocks=jk,
                    signed_lit_covariance=stat.covariance,
                    signed_lit_standard_error=stat.standard_error,
                    equation_relative_residual=residual,
                    error_bound_monitor=m["t"][:, a, a].real.T / eta**2,
                    error_d_valid=np.isfinite(residual),
                    eval_pool_sha256=[hashlib.sha256(sample[0].tobytes()).hexdigest()]
                    * len(a),
                    residual_tensor=m["t"],
                    **out,
                    development_criteria_passed=bool(np.all(m["score"] <= 1)),
                )
        del projections, proj
    return dict(
        **final,
        **checked,
        method="frozen_orbital_tangent",
        matrix_stability_passed=stable,
        protocol_passed=False,
        validation_pool="development",
        adam_updates=0,
        source_centers=pools.density.center,
        raw_tangent_count=len(pools.basis.flat),
        sampling_seconds=pools.sample_seconds,
        field_seconds=pools.field_seconds,
    )


def run_orbital(
    ground: Ground,
    cfg: LITConfig,
    omega: np.ndarray,
    axes: tuple[int, ...],
    seed: int,
    path: UPath,
) -> dict:
    start = perf_counter()
    pools = OrbitalPools(ground, omega, cfg.eta, cfg.response, seed)
    fits = prepare(pools, omega, cfg.eta, path)
    dev = pools.draw(cfg.response.monitor_samples)
    result = assess(pools, fits, dev, omega, cfg.eta, axes, path)
    result["zero_step_seconds"] = perf_counter() - start
    if result["matrix_stability_passed"] and not result["development_criteria_passed"]:
        learned = Enrichment(
            pools, fits[-1]["tangent"], result, dev, omega, cfg.eta, axes, path
        )
        start = perf_counter()
        learned.relax_low_states()
        learned.correct_residual()
        pools, result = (
            learned.pool,
            {
                **learned.current,
                "method": "enriched_orbital_tangent"
                if learned.accepted_steps
                else "frozen_orbital_tangent",
                "zero_step_seconds": result["zero_step_seconds"],
                "enrichment_seconds": perf_counter() - start,
                "enrichment_trials": np.asarray(learned.trials, dtype=str).reshape(
                    -1, 3
                ),
                "adam_updates": learned.total_steps,
                "accepted_adam_updates": learned.accepted_steps,
            },
        )
    if result["matrix_stability_passed"] and result["development_criteria_passed"]:
        start = perf_counter()
        result.update(blind_test(pools, omega, cfg.eta, axes, path))
        result["blind_seconds"] = perf_counter() - start
    memory = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in memory:
        result["peak_device_mib"] = memory["peak_bytes_in_use"] / 2**20
    result["peak_host_rss_mib"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )
    return result


def blind_test(
    pools: OrbitalPools,
    omega: np.ndarray,
    eta: float,
    axes: tuple[int, ...],
    path: UPath,
) -> dict:
    """Refit once and evaluate frozen coefficients on fresh independent chain groups.

    Returns:
        The simultaneous group scores, blind spectra and inverse-fit observables.
    """
    from jaqmc_contrib_lit.galerkin import blind_metrics, metrics
    from jaqmc_contrib_lit.inversion import lit_block_statistics
    from jaqmc_contrib_lit.orbital_validation import evaluate, project

    opt = pools.opt
    s, h = pools.matrices(pools.draw(opt.final_samples))
    model = fit_spaces(s, h, pools.basis.ndet, (opt.rank_tolerance,))[
        f"{opt.rank_tolerance:g}"
    ]
    z = omega + 1j * eta
    groups = []
    upper = []
    point_upper = []
    totals = []
    digest = hashlib.sha256()
    with (path / "orbital_final.npz").open("wb") as stream:
        np.savez(
            stream,
            energy=model.energy,
            vectors=model.vectors,
            dipoles=model.dipoles,
            source_centers=pools.density.center,
        )
    for _ in range(opt.blind_groups):
        sample = pools.draw(opt.blind_samples)
        digest.update(sample[0].tobytes())
        group_blocks = []
        x, w = sample
        per = len(x) // opt.chains
        for rows in np.array_split(np.arange(opt.chains), min(8, opt.chains)):
            sl = slice(rows[0] * per, (rows[-1] + 1) * per)
            (p,) = project(pools, (x[sl], w[sl]), [model])
            small, _ = evaluate(p, model, z, len(rows))
            group_blocks.append(tuple(b.sum(0) for b in small))
        blocks = tuple(np.stack(col) for col in zip(*group_blocks, strict=True))
        m = blind_metrics(blocks, eta, pools.rng, opt.orbital_bootstrap)
        groups.append(m["worst"])
        upper.append(m["global_upper"])
        point_upper.append(m["point_upper"])
        totals.append(tuple(a.sum(0) for a in blocks))
    sums = tuple(np.stack(t) for t in zip(*totals, strict=True))
    m = metrics(*(a.sum(0) for a in sums), eta=eta)
    idx = np.asarray(axes)
    y = m["stationary"][:, idx, idx].T
    ng = len(totals)
    jk = np.stack(
        [
            ng * y
            - (ng - 1)
            * (sums[3].sum(0) - sums[3][k])[:, idx, idx].T
            / (sums[0].sum() - sums[0][k])
            for k in range(ng)
        ],
        axis=-1,
    )
    stats = lit_block_statistics(jk)
    rel = np.sqrt(m["t"][:, idx, idx].real.T / np.diag(m["g"])[idx, None])
    return dict(
        signed_lit=y,
        broadened=y * eta / np.pi,
        norm_lit=m["norm"][:, idx, idx].real.T,
        signed_lit_jackknife_blocks=jk,
        signed_lit_covariance=stats.covariance,
        signed_lit_standard_error=stats.standard_error,
        equation_relative_residual=rel,
        error_bound_monitor=m["t"][:, idx, idx].real.T / eta**2,
        error_d_valid=np.isfinite(rel),
        eval_pool_sha256=[digest.hexdigest()] * len(idx),
        stationary_tensor=m["stationary"],
        norm_tensor=m["norm"],
        source_gram=m["g"],
        residual_tensor=m["t"],
        worst_relative_residual=m["worst"],
        bound=m["bound"],
        score=m["score"],
        blind_score_upper=upper,
        point_score_upper=point_upper,
        blind_worst_residual=groups,
        validation_pool="blind",
        protocol_passed=bool(
            ng >= 5
            and opt.final_samples >= 262144
            and opt.blind_samples >= 131072
            and opt.orbital_bootstrap >= 2000
            and np.all(np.array(upper) <= 1)
        ),
        final_energies=model.energy,
        final_dipoles=model.dipoles,
    )


def _seed_clusters(
    pool: OrbitalPools, dev: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    from jaqmc_contrib_lit.orbital_learning import low_seeds
    from jaqmc_contrib_lit.orbital_validation import project

    _, seeds = low_seeds(pool, 33)
    # Compare neighboring seed energies on development chains with the full covariance.
    basis = pool.basis
    offset = 3 + basis.ndet
    raw = np.zeros((3 + basis.ndet + len(pool.density.norms) - 4, seeds.shape[1]))
    raw[offset : offset + len(basis.flat)] = seeds
    (p,) = project(pool, dev, [Ritz(np.zeros(seeds.shape[1]), raw, np.empty((0, 3)))])
    den = p.value**2
    num = p.value * p.action
    estimates = []
    for group in np.array_split(np.arange(pool.opt.chains), min(8, pool.opt.chains)):
        n = len(den) // pool.opt.chains
        sl = slice(group[0] * n, (group[-1] + 1) * n)
        estimates.append((num.sum(0) - num[sl].sum(0)) / (den.sum(0) - den[sl].sum(0)))
    gaps = np.diff(estimates, axis=1)
    unresolved = gaps.mean(0) <= np.sqrt(len(gaps) - 1) * gaps.std(0)
    return seeds, unresolved


def _choose_anchor(
    current: dict,
    pool: OrbitalPools,
    dev: tuple[np.ndarray, np.ndarray],
    model: Ritz,
    z: np.ndarray,
) -> tuple[int, np.ndarray, np.ndarray] | None:
    from scipy import linalg

    from jaqmc_contrib_lit.orbital_validation import minres_checks, project

    relative = current["worst_relative_residual"].max() > 0.01
    measure = current["worst_relative_residual"] if relative else current["score"]
    details = current
    for index in np.argsort(-measure, kind="stable"):
        if index not in details["minres_indices"]:
            (p,) = project(pool, dev, [model])
            details = minres_checks(
                p,
                model,
                z,
                current["worst_relative_residual"],
                pool.opt.chains,
                (int(index),),
            )
        pos = int(np.flatnonzero(details["minres_indices"] == index)[0])
        if not (
            details["galerkin_holdout_rho"][pos] > 0.01
            and max(
                details["minres_train_rho"][pos], details["minres_holdout_rho"][pos]
            )
            <= 0.01
        ):
            break
    else:
        return None
    t = current["residual_tensor"][index]
    g = current["source_gram"] if relative else None
    e = linalg.eigh(t, g)[1][:, -1]
    raw = model.vectors @ (details["minres_coefficients"][pos] @ e)
    return int(index), e, raw


def _paired_gain(
    incumbent: tuple[OrbitalPools, Ritz],
    proposed: tuple[OrbitalPools, Ritz],
    z: complex,
    relative: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    from jaqmc_contrib_lit.galerkin import metrics
    from jaqmc_contrib_lit.orbital_validation import evaluate, project

    pools, _ = incumbent
    # Anchor selection and C* used the development data. Measure any gain on
    # fresh chains, pairing old and new functions on exactly the same draws.
    sample = pools.draw(pools.opt.monitor_samples)
    leave_out = []
    for pool, model in (incumbent, proposed):
        (p,) = project(pool, sample, [model])
        blocks, _ = evaluate(p, model, np.array([z]), pool.opt.chains)
        m = metrics(*(a.sum(0) - a for a in blocks), eta=z.imag)
        leave_out.append(m["worst" if relative else "score"][:, 0])
    before, after = leave_out
    if np.isinf(before).all() and np.isfinite(after).all():
        gain = True
    elif np.isfinite(before).all() and np.isfinite(after).all():
        diff = before - after
        gain = diff.mean() > diff.std() * np.sqrt(len(diff) - 1)
    else:
        gain = False
    return before, after, bool(gain)


@dataclass
class Enrichment:
    """Current accepted space and accumulated independent decisions for a single run."""

    pool: OrbitalPools
    model: Ritz
    current: dict
    dev: tuple[np.ndarray, np.ndarray]
    omega: np.ndarray
    eta: float
    axes: tuple[int, ...]
    path: UPath
    total_steps: int = 0
    accepted_steps: int = 0
    trials: list[tuple[str, str, str]] = field(default_factory=list)

    def candidate(
        self, bank: ColumnBank, params: dict, log: dict, folder: str, index: int
    ) -> bool:
        from functools import partial

        from jaqmc.utils.checkpoint import tree_to_npz
        from jaqmc_contrib_lit.workflow import _write_archive

        started = perf_counter()
        target = self.path / folder
        target.mkdir(parents=True, exist_ok=True)
        self.total_steps += int(log["training_steps"])
        _write_archive(target / "learned_functions.npz", {**tree_to_npz(params), **log})
        proposal = self.pool.with_addition(partial(bank.values, params))
        fits = prepare(proposal, self.omega, self.eta, target)
        updated = assess(
            proposal, fits, self.dev, self.omega, self.eta, self.axes, target
        )
        before, after, gain = _paired_gain(
            (self.pool, self.model),
            (proposal, fits[-1]["tangent"]),
            self.omega[index] + 1j * self.eta,
            self.current["worst_relative_residual"].max() > 0.01,
        )
        accepted = bool(updated["matrix_stability_passed"] and gain)
        self.trials.append((folder, str(accepted), str(index)))
        _write_archive(
            target / "development_decision.npz",
            dict(
                accepted=accepted,
                index=index,
                before=before,
                after=after,
                assessment_seconds=perf_counter() - started,
            ),
        )
        if accepted:
            self.pool, self.model, self.current = proposal, fits[-1]["tangent"], updated
            self.accepted_steps += int(log["training_steps"])
        return accepted

    def relax_low_states(self) -> None:
        seeds, unresolved = _seed_clusters(self.pool, self.dev)
        count = 0
        previous = None
        while (
            count < min(32, seeds.shape[1])
            and not self.current["development_criteria_passed"]
        ):
            count = min(count + 8, seeds.shape[1])
            while count < seeds.shape[1] and unresolved[count - 1]:
                count += 1
            if count > 32:
                break
            bank, params, log = train_low_states(self.pool, seeds[:, :count], previous)
            if not len(log["monitored_energies"]):
                self.total_steps += int(log["training_steps"])
                self.trials.append((f"low_{count}", "False", "rank"))
                break
            index = int(np.argmax(self.current["worst_relative_residual"]))
            if not self.candidate(bank, params, log, f"low_{count}", index):
                break
            previous = params
            if log["monitored_energies"][-1] >= self.omega.max():
                break

    def correct_residual(self) -> None:
        z = self.omega + 1j * self.eta
        failures = 0
        for attempt in range(8):
            if self.current["development_criteria_passed"] or failures >= 2:
                break
            selected = _choose_anchor(self.current, self.pool, self.dev, self.model, z)
            if selected is None:
                break
            index, e, raw = selected
            bank, params, log = correction(
                self.pool, raw, e, z[index], self.omega.max()
            )
            accepted = self.candidate(
                bank, params, log, f"correction_{attempt + 1}", index
            )
            failures = 0 if accepted else failures + 1
