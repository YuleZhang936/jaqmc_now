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
from jaqmc_contrib_lit.nes_projection import ValidationFields, nes_projection
from jaqmc_contrib_lit.nes_sampling import NESFields, NESPool, infer_ground
from jaqmc_contrib_lit.nes_training import frozen_parameters
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.sampling import Guide

logger = logging.getLogger(__name__)


def fit_response(
    pool: NESPool, z: np.ndarray, ns: int, label: str, result: dict
) -> Ritz:
    opt = pool.fields.net.opt
    v, w, _, _ = pool.draw(pool.opt.fit_samples)
    v, w = v[:, 1:], w[:, 1:]
    s, action = v.T @ v, v.T @ w
    model = nes_projection(s, action, ns, opt.rank_tolerance)
    logger.info("NES %s retained %d of %d columns", label, len(model.energy), len(s))
    result.update(
        {
            f"{label}_overlap": s,
            f"{label}_action": action,
            f"{label}_relative_skew": linalg.norm(action - action.T)
            / linalg.norm(action),
            f"{label}_energies": model.energy,
            f"{label}_vectors": model.vectors,
            f"{label}_dipoles": model.dipoles,
            f"{label}_projected_lit": (abs(model.amplitudes(z)) ** 2).sum(1).T,
        }
    )
    return model


def spin_diagnostics(
    model: Ritz, overlap: np.ndarray, spin: np.ndarray, defect: np.ndarray
) -> np.ndarray:
    u = model.vectors
    metric = u.T @ overlap @ u
    norm = np.diag(metric)
    expectation = (u * (spin @ u)).sum(0) / norm
    rms = np.sqrt(np.maximum(0, (u * (defect @ u)).sum(0) / norm))
    return np.stack((norm, expectation, rms))


def validate(
    pool: NESPool, models: dict[str, Ritz], z: np.ndarray, result: dict
) -> None:
    opt = pool.opt
    ns = len(pool.fields.axes)
    target = pool.fields.net.spin_target
    coefficients = {
        name: model.vectors @ model.amplitudes(z) for name, model in models.items()
    }
    spin_stats: dict[str, list] = {name: [] for name in models}
    measurements, sources, ground_stats, ess = [], [], [], []
    digest = hashlib.sha256()
    for group in range(opt.blind_groups):
        v, w, spin, x = pool.draw(opt.blind_samples)
        digest.update(x.tobytes())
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
        measurements.append(measures)
        logger.info("NES blind group %d/%d evaluated", group + 1, opt.blind_groups)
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
        )
    )


def run_nes(
    cfg: LITConfig, omega: np.ndarray, axes: tuple[int, ...], seed: int, path: UPath
) -> dict:
    net = NESNetwork(cfg.nes)
    start = perf_counter()
    p, history = frozen_parameters(net, seed, path)
    training_time = perf_counter() - start
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    guide = Guide(net.atoms, net.charges, net.ne, np.array([1.0, 4.0, 16.0]))
    root = infer_ground(net, p, cfg.response, guide, rng)
    logger.info(
        "NES physical ground energy %.9f Ha, raw roots %s", root.energy, root.energies
    )
    fields = NESFields(net, p, root, axes)
    pool = NESPool(fields, cfg.response, guide, rng)
    result = dict(
        method="nes_vmc",
        electrons=net.spins,
        ground_step=len(history),
        ground_energy=root.energy,
        ground_coefficients=root.coefficients,
        raw_energies=root.energies,
        raw_spins=root.spins,
        raw_condition=root.condition,
        source_centers=root.center,
        sampling_scales=pool.density.norms,
        training_history=history,
        training_history_columns=["trace", "variance", "acceptance"],
        training_seconds=training_time,
        rank_tolerance=cfg.nes.rank_tolerance,
        axis_indices=axes,
    )
    z = omega + 1j * cfg.eta
    models = {
        name: fit_response(pool, z, len(axes), name, result)
        for name in ("fit", "refit")
    }
    u = models["fit"].vectors
    result["independent_metric"] = u.T @ result["refit_overlap"] @ u
    validate(pool, models, z, result)
    return result
