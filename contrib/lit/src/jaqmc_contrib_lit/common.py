# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Small shared helpers and constants for LIT workflows."""

import numpy as np

from jaqmc_contrib_lit.config import LITConfig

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
