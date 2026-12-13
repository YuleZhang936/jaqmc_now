# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Small shared helpers and constants for LIT workflows."""

import numpy as np

from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.inversion import lit_block_statistics

_AXIS_NAMES = ("x", "y", "z")


def _lit_omega_grid(config: LITConfig) -> np.ndarray:
    if config.omega.values:
        omega = np.asarray(tuple(float(value) for value in config.omega.values))
        if omega.ndim != 1 or omega.size == 0:
            msg = "lit.omega.values must be a non-empty one-dimensional sequence."
            raise ValueError(msg)
        if not np.all(np.isfinite(omega)):
            msg = "lit.omega.values must contain only finite values."
            raise ValueError(msg)
        if np.any(np.diff(omega) <= 0.0):
            msg = "lit.omega.values must be strictly increasing."
            raise ValueError(msg)
        return omega
    if config.omega.points < 1:
        msg = "lit.omega.points must be positive."
        raise ValueError(msg)
    if not np.isfinite(config.omega.minimum) or not np.isfinite(config.omega.maximum):
        msg = "lit.omega.minimum and lit.omega.maximum must be finite."
        raise ValueError(msg)
    if config.omega.points > 1 and config.omega.maximum <= config.omega.minimum:
        msg = "lit.omega.maximum must exceed lit.omega.minimum for a uniform grid."
        raise ValueError(msg)
    return np.linspace(
        config.omega.minimum,
        config.omega.maximum,
        config.omega.points,
    )


def _axis_indices(axes: str) -> tuple[int, ...]:
    lookup = {name: idx for idx, name in enumerate(_AXIS_NAMES)}
    result = []
    for raw in axes.lower():
        if raw not in lookup:
            msg = f"Unknown dipole axis {raw!r}; expected characters from 'xyz'."
            raise ValueError(msg)
        result.append(lookup[raw])
    if not result:
        msg = "At least one dipole axis is required."
        raise ValueError(msg)
    if len(result) != len(set(result)):
        msg = f"Duplicate dipole axes are not allowed: {axes!r}."
        raise ValueError(msg)
    return tuple(result)


def response_statistics(
    norms: np.ndarray,
    rho: np.ndarray,
    sources: np.ndarray,
    z: np.ndarray,
    stages: list[str],
    fit_samples: int,
    blind_samples: int,
    *,
    final_stages: int = 2,
) -> dict:
    """Return per-stage validation statistics and the last model's blind spectrum."""
    # Independently refined grounds may have distinct source masses per fit.
    if sources.ndim == 3:
        mass = sources[:, :, None, :]
        sources = sources[:, -1, :]
    else:
        mass = sources[:, None, None, :]
    residual2 = rho**2 * mass
    rel = np.sqrt(residual2.mean(0) / mass.mean(0))
    loo = np.sqrt((residual2.sum(0) - residual2) / (mass.sum(0) - mass))
    avg = norms.mean(0)
    delta = rel * np.sqrt(mass.mean(0)) / z.imag[:, None]
    bound = 2 * np.sqrt(avg) * delta + delta**2
    group_delta = rho * np.sqrt(mass) / z.imag[:, None]
    group_bound = 2 * np.sqrt(norms) * group_delta + group_delta**2
    valid = (rel <= 0.01) & (bound <= avg * 0.02 / 1.02)
    group_pass = (rho <= 0.01) & (group_bound <= norms * 0.02 / 1.02)
    blocks = norms[:, -1].transpose(2, 1, 0)
    stat = lit_block_statistics(blocks)
    return dict(
        stage_names=stages,
        fit_samples=fit_samples,
        blind_samples=blind_samples,
        stage_norm=avg,
        stage_norm_se=norms.std(0, ddof=1) / np.sqrt(len(norms)),
        stage_residual=rel,
        stage_residual_se=loo.std(0) * np.sqrt(len(loo) - 1),
        stage_norm_by_group=norms,
        stage_residual_by_group=rho,
        stage_error_bound=bound,
        stage_internal_pass=valid,
        stage_group_internal_pass=group_pass,
        source_strength_by_group=sources,
        source_strength=sources.mean(0),
        source_strength_se=sources.std(0, ddof=1) / np.sqrt(len(sources)),
        validation_pool="blind",
        signed_lit=avg[-1].T,
        norm_lit=avg[-1].T,
        broadened=avg[-1].T * z.imag / np.pi,
        signed_lit_jackknife_blocks=blocks,
        signed_lit_standard_error=stat.standard_error,
        signed_lit_covariance=stat.covariance,
        equation_relative_residual=rel[-1].T,
        worst_relative_residual=rel[-1].max(1),
        error_bound_monitor=bound[-1].T,
        error_d_valid=np.isfinite(bound[-1].T),
        internal_residual_passed=(rel <= 0.01).all(axis=(1, 2)),
        protocol_passed=bool(
            valid[-final_stages:].all()
            and group_pass[:, -final_stages:].all()
            and len(norms) >= 5
            and blind_samples >= 65536
            and fit_samples >= 131072
        ),
    )
