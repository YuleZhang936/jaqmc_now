# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
# ruff: file-ignore[docstring-missing-returns, docstring-missing-exception]

"""Lorentz integral transform helpers for direct NQS response calculations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class LITBlockStatistics:
    """Mean and correlated Monte Carlo uncertainty from matched blocks."""

    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    block_count: int


def lit_block_statistics(block_estimates: ArrayLike) -> LITBlockStatistics:
    """Estimate covariance of a signed-LIT mean from matched blocks."""
    values = np.asarray(block_estimates, dtype=np.float64)
    if values.ndim < 2:
        msg = (
            "block_estimates must have at least observation and block "
            f"dimensions, got {values.shape}"
        )
        raise ValueError(msg)
    block_count = int(values.shape[-1])
    if block_count < 2:
        msg = "at least two matched blocks are required for a covariance estimate"
        raise ValueError(msg)
    if values.shape[-2] < 1:
        msg = "block_estimates must contain at least one observation"
        raise ValueError(msg)
    if not np.all(np.isfinite(values)):
        msg = "block_estimates must contain only finite values"
        raise ValueError(msg)

    mean = np.mean(values, axis=-1)
    centered = values - mean[..., np.newaxis]
    covariance = np.einsum(
        "...ib,...jb->...ij",
        centered,
        centered,
        optimize=True,
    ) / (block_count * (block_count - 1))
    standard_error = np.sqrt(
        np.maximum(np.diagonal(covariance, axis1=-2, axis2=-1), 0.0)
    )
    return LITBlockStatistics(
        mean=mean,
        covariance=covariance,
        standard_error=standard_error,
        block_count=block_count,
    )


def lit_from_poles(
    omega: ArrayLike,
    excitation_energies: ArrayLike,
    strengths: ArrayLike,
    eta: float,
) -> NDArray[np.float64]:
    """Evaluate ``sum_n strengths_n / ((Omega_n - omega)^2 + eta^2)``."""
    if eta <= 0:
        msg = f"eta must be positive, got {eta}"
        raise ValueError(msg)
    omega_arr = np.asarray(omega, dtype=np.float64)
    poles = np.asarray(excitation_energies, dtype=np.float64)
    strengths_arr = np.asarray(strengths, dtype=np.float64)
    if poles.ndim != 1:
        msg = f"excitation_energies must be one-dimensional, got {poles.shape}"
        raise ValueError(msg)
    if strengths_arr.shape[0] != poles.shape[0]:
        msg = (
            "strengths first dimension must match excitation energies, got "
            f"{strengths_arr.shape} and {poles.shape}"
        )
        raise ValueError(msg)
    kernel = 1 / ((poles - omega_arr[..., np.newaxis]) ** 2 + float(eta) ** 2)
    return np.einsum("...n,n...->...", kernel, strengths_arr)


def broadened_from_lit(lit: ArrayLike, eta: float) -> NDArray[np.float64]:
    """Convert a LIT value to the corresponding Lorentzian-convolved spectrum."""
    if eta <= 0:
        msg = f"eta must be positive, got {eta}"
        raise ValueError(msg)
    return float(eta) * np.asarray(lit, dtype=np.float64) / np.pi


def lit_error_bound(
    fidelity: float,
    phi_norm: float,
    normalization_abs: float,
    eta: float,
    d_factor: float = 1.0,
) -> float:
    """Evaluate the LIT fidelity-based error monitor."""
    if not 0 < fidelity <= 1:
        msg = f"fidelity must be in (0, 1], got {fidelity}"
        raise ValueError(msg)
    if phi_norm < 0:
        msg = f"phi_norm must be nonnegative, got {phi_norm}"
        raise ValueError(msg)
    if normalization_abs <= 0:
        msg = f"normalization_abs must be positive, got {normalization_abs}"
        raise ValueError(msg)
    if eta <= 0:
        msg = f"eta must be positive, got {eta}"
        raise ValueError(msg)
    return float(
        d_factor
        * phi_norm
        / (float(eta) * normalization_abs)
        * np.sqrt((1.0 - fidelity) / fidelity)
    )
