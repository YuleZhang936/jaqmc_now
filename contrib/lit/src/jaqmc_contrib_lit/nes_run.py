# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Static natural excited states followed by a frequency-independent LIT fit."""

import hashlib
import logging
from time import perf_counter

import numpy as np
from scipy import linalg
from upath import UPath

from jaqmc_contrib_lit.common import response_statistics
from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_packet_training import train_packets
from jaqmc_contrib_lit.nes_projection import (
    ValidationFields,
    action_ordered_projection,
    folded_projection,
    minimum_residual,
    nested_projections,
    response_defect,
)
from jaqmc_contrib_lit.nes_sampling import NESFields, NESPool, infer_ground
from jaqmc_contrib_lit.nes_screening import screen_derivatives
from jaqmc_contrib_lit.nes_training import frozen_parameters
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_ground import PacketPool
from jaqmc_contrib_lit.packet_regions import EDGES, residual_regions
from jaqmc_contrib_lit.sampling import Guide

logger = logging.getLogger(__name__)


def _fit_matrices(
    pool: NESPool | PacketPool,
    z: np.ndarray,
    result: dict,
    *,
    folded: bool,
    extended: bool,
) -> tuple[str, ...]:
    center = (z[0].real + z[-1].real) / 2
    half_width = (z[-1].real - z[0].real) / 2
    if folded:
        result.update(folded_center=center, folded_half_width=half_width)
    for name in ("fit", "refit"):
        v, w, _, _x = pool.draw(pool.opt.fit_samples)
        v, w = v[:, 1:], w[:, 1:]
        s, action = v.T @ v, v.T @ w
        if folded:
            w -= center * v
            result[f"{name}_shifted_gram"] = w.T @ w
        elif extended:
            result[f"{name}_squared"] = w.T @ w
        del v, w
        result[f"{name}_overlap"] = s
        result[f"{name}_action"] = action
        result[f"{name}_relative_skew"] = linalg.norm(action - action.T) / linalg.norm(
            action
        )
    names: tuple[str, ...] = ("fit", "refit")
    if folded or extended:
        names += ("pooled",)
        gram = "shifted_gram" if folded else "squared"
        for key in ("overlap", "action", gram):
            result[f"pooled_{key}"] = (
                result[f"fit_{key}"] + result[f"refit_{key}"]
            ) / 2
    return names


def fit_response(
    pool: NESPool | PacketPool, z: np.ndarray, ends: tuple[int, ...], result: dict
) -> dict[str, Ritz]:
    """Return prefix models from independent fits and an optional pooled fit."""
    ns = len(pool.fields.axes)
    opt = pool.fields.net.opt
    folded = isinstance(pool, NESPool) and pool.fields.net.opt.folded_spectrum
    extended = isinstance(pool, PacketPool) or pool.fields.net.opt.extended_response
    names = _fit_matrices(pool, z, result, folded=folded, extended=extended)
    half_width = (z[-1].real - z[0].real) / 2
    fitted = [
        nested_projections(
            result[f"{name}_overlap"],
            result[f"{name}_action"],
            ns,
            opt.rank_tolerance,
            ends,
        )
        for name in names
    ]
    result["stage_second_order_columns"] = np.repeat(
        np.asarray(ends) - ends[0], len(names)
    )
    models = {}
    for end, parents in zip(ends, zip(*fitted, strict=True), strict=True):
        prefix = (
            ""
            if end == ends[-1]
            else ("first_" if end == ends[0] else f"second_{end - ends[0]}_")
        )
        for name, parent in zip(names, parents, strict=True):
            label = prefix + name
            if folded:
                result[f"{label}_parent_rank"] = len(parent.energy)
                model, values = folded_projection(
                    parent, result[f"{name}_shifted_gram"], half_width
                )
                result[f"{label}_folded_values"] = values
                if not len(values):
                    logger.warning("NES %s has no window modes, only sources", label)
            elif extended:
                model = action_ordered_projection(
                    parent, result[f"{name}_action"], result[f"{name}_squared"]
                )
            else:
                model = parent
            models[label] = model
            logger.info(
                "LIT %s retained %d of %d columns", label, len(model.energy), end
            )
            result.update(
                {
                    f"{label}_energies": model.energy,
                    f"{label}_vectors": model.vectors,
                    f"{label}_dipoles": model.dipoles,
                    f"{label}_projected_lit": (abs(model.amplitudes(z)) ** 2).sum(1).T,
                }
            )
        u = models[prefix + "fit"].vectors
        result[prefix + "independent_metric"] = (
            u.T @ result["refit_overlap"][:end, :end] @ u
        )
    return models


def diagnostic_fit(
    pool: NESPool, models: dict[str, Ritz], z: np.ndarray, result: dict
) -> list[np.ndarray]:
    """Return minimum-residual coefficients fitted on separate diagnostic samples."""
    opt = pool.fields.net.opt
    v, w, _, _x = pool.draw(opt.diagnostic_samples)
    coefficients, ranks, fitted = [], [], []
    for shift in z:
        c, r, rho = minimum_residual(
            v[:, 1:], w[:, 1:], list(models.values()), shift, opt.rank_tolerance
        )
        coefficients.append(c)
        ranks.append(r)
        fitted.append(rho)
    result["diagnostic_fit_residual"] = np.stack(fitted, axis=1)
    result["diagnostic_omega"] = z.real
    result["diagnostic_ranks"] = np.asarray(ranks).T
    outputs = []
    for label, fit in zip(models, zip(*coefficients, strict=True), strict=True):
        array = np.stack(fit)
        result[f"{label}_diagnostic_coefficients"] = array
        outputs.append(array)
    return outputs


def spin_diagnostics(
    model: Ritz, overlap: np.ndarray, spin: np.ndarray, defect: np.ndarray
) -> np.ndarray:
    u = model.vectors
    m = len(u)
    norm = (u * (overlap[:m, :m] @ u)).sum(0)
    expectation = (u * (spin[:m, :m] @ u)).sum(0) / norm
    rms = np.sqrt(np.maximum(0, (u * (defect[:m, :m] @ u)).sum(0) / norm))
    return np.stack((norm, expectation, rms))


def validate(
    pool: NESPool | PacketPool, models: dict[str, Ritz], z: np.ndarray, result: dict
) -> None:
    opt = pool.opt
    ns = len(pool.fields.axes)
    target = pool.fields.net.spin_target
    coefficients = {
        name: model.vectors @ model.amplitudes(z) for name, model in models.items()
    }
    spin_stats: dict[str, list] = {name: [] for name in models}
    measurements, sources, ground_stats, ess = [], [], [], []
    diagnostic = []
    if isinstance(pool, NESPool) and pool.fields.net.opt.diagnostic_omega:
        dz = np.asarray(pool.fields.net.opt.diagnostic_omega) + 1j * z[0].imag
        diagnostic = diagnostic_fit(pool, models, dz, result)
    diagnostic_values = []
    if isinstance(pool, PacketPool):
        indices = np.argmax(result["pooled_projected_lit"], axis=1)
        c = coefficients["pooled"][indices, :, np.arange(ns)].T
        result.update(
            region_peak_index=indices,
            region_sums_by_group=np.empty((opt.blind_groups, ns, 3, len(EDGES) - 1, 4)),
            region_distance_edges=EDGES,
            region_distances=["nearest_nucleus", "nearest_electron", "outermost"],
            region_observables=[
                "response",
                "residual_squared",
                "ground_defect_squared",
                "source",
            ],
        )
    digest = hashlib.sha256()
    for group in range(opt.blind_groups):
        v, w, spin, x = pool.draw(opt.blind_samples)
        digest.update(x.tobytes())
        if isinstance(pool, PacketPool):
            result["region_sums_by_group"][group] = residual_regions(
                x, np.asarray(pool.fields.net.atoms), v, w, c, z[indices]
            )
        g = v[:, 0]
        ground_stats.append(
            np.r_[g @ w[:, 0], w[:, 0] @ w[:, 0], g @ spin[:, 0], g @ v[:, 1 : ns + 1]]
        )
        masses = (v**2).sum(0)
        fourth = (v**4).sum(0)
        ess.append(
            np.divide(masses**2, fourth, out=np.zeros_like(masses), where=fourth > 0)
        )
        v, w, spin = v[:, 1:], w[:, 1:], spin[:, 1:]
        blind = ValidationFields.from_fields(v, w)
        # Preserve the independent inner products for rechecking new grids
        # and rank cutoffs without drawing another Monte Carlo sample.
        result[f"blind_{group}_overlap"] = blind.overlap
        result[f"blind_{group}_action"] = blind.action
        result[f"blind_{group}_squared"] = blind.squared
        sources.append(np.diag(blind.overlap)[:ns])
        spin_matrix = v.T @ spin
        diff = spin - target * (target + 1) * v
        defect = diff.T @ diff
        measures = []
        for name, model in models.items():
            spin_stats[name].append(
                spin_diagnostics(model, blind.overlap, spin_matrix, defect)
            )
            measures.append(blind.measure(coefficients[name], z))
        if diagnostic:
            diagnostic_values.append([blind.measure(c, dz) for c in diagnostic])
        measurements.append(measures)
        logger.info("LIT blind group %d/%d evaluated", group + 1, opt.blind_groups)
    for label, stats in spin_stats.items():
        result[f"{label}_validation_ritz"] = np.asarray(stats)
    result.update(
        ritz_diagnostic_columns=["norm_squared", "spin_squared", "spin_defect_rms"],
        ground_validation=np.asarray(ground_stats),
        ground_validation_columns=[
            "energy_shift",
            "variance_about_E0",
            "spin_squared",
            *[f"source_overlap_{i}" for i in pool.fields.axes.tolist()],
        ],
        blind_importance_ess=np.asarray(ess),
        eval_pool_sha256=[digest.hexdigest()] * ns,
    )
    if diagnostic:
        measured = np.asarray(diagnostic_values)
        result["diagnostic_norm_by_group"] = measured[:, :, 0]
        result["diagnostic_residual_by_group"] = measured[:, :, 1]
        result["diagnostic_norm"] = measured[:, :, 0].mean(0)
        mass = np.asarray(sources)[:, None, None, :]
        result["diagnostic_residual"] = np.sqrt(
            (measured[:, :, 1] ** 2 * mass).sum(0) / mass.sum(0)
        )
    final = next(reversed(models.values()))
    try:
        result.update(
            response_defect(
                final,
                z,
                *(
                    np.mean(
                        [result[f"blind_{i}_{key}"] for i in range(opt.blind_groups)],
                        axis=0,
                    )
                    for key in ("overlap", "action", "squared")
                ),
            )
        )
    except ValueError as exc:
        logger.warning("LIT residual decomposition unavailable: %s", exc)
    data = np.asarray(measurements)
    result.update(
        response_statistics(
            data[:, :, 0],
            data[:, :, 1],
            np.asarray(sources),
            z,
            list(models),
            opt.fit_samples,
            opt.blind_samples,
            final_stages=3 if "pooled" in models else 2,
        )
    )


def run_nes(
    cfg: LITConfig, omega: np.ndarray, axes: tuple[int, ...], seed: int, path: UPath
) -> dict:
    net = NESNetwork(cfg.nes, seed=seed)
    if cfg.nes.folded_spectrum and len(omega) < 2:
        raise ValueError("Folded spectrum requires a nonzero frequency interval")
    start = perf_counter()
    p, history = frozen_parameters(net, seed, path)
    training_time = perf_counter() - start
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    if cfg.nes.krylov_steps:
        from jaqmc_contrib_lit.nes_krylov import run_krylov

        result = run_krylov(net, p, cfg.response, axes, omega + 1j * cfg.eta, rng)
        result.update(
            training_history=history,
            training_seconds=training_time,
            ground_step=len(history),
        )
        return result
    guide = Guide(net.atoms, net.charges, net.ne, np.array([1.0, 4.0, 16.0]))
    root = infer_ground(net, p, cfg.response, guide, rng)
    logger.info(
        "NES physical ground energy %.9f Ha, raw roots %s", root.energy, root.energies
    )
    fields = NESFields(net, p, root, axes)
    screening: dict = {}
    z = omega + 1j * cfg.eta
    if cfg.nes.packet_width:
        pilot_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
        screening.update(train_packets(fields, z, pilot_rng, cfg.response.batch_size))
        fields = NESFields(net, p, root, axes)
    first = len(axes) + p["weight"].size
    if cfg.nes.extended_response:
        first = len(axes) + cfg.nes.states * (1 + len(cfg.nes.envelope_scales))
        screening.update(envelope_scales=np.asarray(cfg.nes.envelope_scales))
    if net.radial:
        first += len(axes) * len(net.radial.odd)
        screening.update(
            radial_order=cfg.nes.radial_order,
            radial_even=np.asarray(net.radial.even),
            radial_odd=np.asarray(net.radial.odd),
            radial_ground_coefficients=root.radial_coefficients,
            uncorrected_ground_energy=root.initial_energy,
        )
    ends = (first,)
    if cfg.nes.second_order_columns:
        pilot = NESPool(fields, cfg.response, guide, rng, pilot=True)
        screening = screen_derivatives(pilot)
        selected = screening["second_indices"]
        logger.info(
            "NES selected %d of %d second derivatives, protected graph rank %d",
            len(selected),
            screening["second_candidate_count"],
            screening["graph_protected_rank"],
        )
        if len(selected):
            fields = NESFields(net, p, root, axes, selected)
            ends += tuple(
                dict.fromkeys(
                    first + min(level, len(selected))
                    for level in cfg.nes.second_order_columns
                )
            )
    pool = NESPool(fields, cfg.response, guide, rng)
    result = dict(
        **screening,
        folded_spectrum=cfg.nes.folded_spectrum,
        method="nes_vmc",
        projection=cfg.nes.projection,
        electrons=net.spins,
        ground_step=len(history),
        ground_energy=root.energy,
        ground_coefficients=root.coefficients,
        raw_energies=root.energies,
        raw_spins=root.spins,
        raw_condition=root.condition,
        source_centers=root.center,
        integration=cfg.nes.integration,
        sampling_scales=pool.density.norms if pool.density is not None else np.empty(0),
        training_history=history,
        training_history_columns=["trace", "variance", "acceptance"],
        training_seconds=training_time,
        rank_tolerance=cfg.nes.rank_tolerance,
        axis_indices=axes,
    )
    models = fit_response(pool, z, ends, result)
    validate(pool, models, z, result)
    return result
