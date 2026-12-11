# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Two-sided LIT variational functionals for one real dipole source."""

from typing import Literal, NamedTuple

import numpy as np
from scipy import linalg

type Objective = Literal["difference", "log_ratio"]


class BoundMeasurement(NamedTuple):
    lower: float
    upper: float
    response_norm_squared: float
    rho_squared: float
    rho: float
    gap_mismatch: float
    skew_correction: float
    interval_valid: bool
    harmonic_lit: float
    relative_half_width: float
    log_ratio: float


def _validate_fields(v: np.ndarray, w: np.ndarray, eta: float) -> None:
    if (
        v.shape != w.shape
        or v.ndim != 2
        or min(v.shape) == 0
        or np.iscomplexobj(v)
        or np.iscomplexobj(w)
        or not np.isfinite(eta)
        or eta <= 0
        or not np.isfinite(v).all()
        or not np.isfinite(w).all()
        or not np.any(v[:, 0])
    ):
        raise ValueError(
            "Expected paired real fields, a nonzero source and positive eta"
        )


def fit_bounds(v: np.ndarray, w: np.ndarray, omega: float, eta: float) -> np.ndarray:
    """Fit both real coefficient vectors on weighted fields, with the source first.

    Returns:
        A basis-by-two matrix of real and imaginary coefficients.

    Raises:
        ValueError: Fields, broadening, source or numerical rank are unresolved.
    """
    _validate_fields(v, w, eta)
    design = np.vstack((w - omega * v, eta * v))
    scales = linalg.norm(design, axis=0)
    if np.any(scales == 0):
        raise ValueError("Zero column in variational response space")
    rhs = np.zeros((len(design), 2))
    rhs[: len(v), 0] = rhs[len(v) :, 1] = v[:, 0]
    coeff, _, rank, _ = linalg.lstsq(
        design / scales, rhs, cond=1e-11, lapack_driver="gelsy"
    )
    if rank != v.shape[1]:
        raise ValueError("Rank-deficient variational response space")
    return coeff / scales[:, None]


class _Response(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    f: np.ndarray
    g: np.ndarray
    upper_scaled: float
    lower_scaled: float


def _response(
    v: np.ndarray, w: np.ndarray, omega: float, eta: float, coeff: np.ndarray
) -> _Response:
    x, y = (v @ coeff).T
    kx, g = ((w - omega * v) @ coeff).T
    s = v[:, 0]
    f = kx - s
    upper = f @ f + eta**2 * (x @ x)
    lower = 2 * eta * (s @ y) - g @ g - eta**2 * (y @ y)
    return _Response(x, y, f, g, upper, lower)


def measure_bounds(
    v: np.ndarray, w: np.ndarray, omega: float, eta: float, coeff: np.ndarray
) -> BoundMeasurement:
    """Evaluate frozen coefficients on fields normalized to unit ground norm.

    Returns:
        Raw functionals, direct residual and relative diagnostics for one pool.
        Interval-derived quantities are NaN for invalid empirical intervals.

    Raises:
        ValueError: Coefficients do not represent a finite real pair on this space.
    """
    _validate_fields(v, w, eta)
    if (
        coeff.shape != (v.shape[1], 2)
        or np.iscomplexobj(coeff)
        or not np.isfinite(coeff).all()
    ):
        raise ValueError("Expected finite real and imaginary coefficient columns")
    x, y, f, g, upper, lower = _response(v, w, omega, eta, coeff)
    s = v[:, 0]
    mass = s @ s
    real, imag = f + eta * y, g - eta * x
    rho2 = (real @ real + imag @ imag) / mass
    skew = 2 * eta * ((w @ coeff[:, 0]) @ y - x @ (w @ coeff[:, 1])) / mass
    valid = bool(0 < lower <= upper and np.isfinite(upper))
    ratio = lower / upper if valid else np.nan
    return BoundMeasurement(
        lower / eta**2,
        upper / eta**2,
        x @ x + y @ y,
        rho2,
        np.sqrt(rho2),
        rho2 - (upper - lower) / mass,
        skew,
        valid,
        (lower / eta**2) * (2 / (1 + ratio)),
        (1 - ratio) / (1 + ratio),
        np.log(upper) - np.log(lower) if valid else np.nan,
    )


def bound_loss_gradient(
    v: np.ndarray,
    w: np.ndarray,
    nodes: np.ndarray,
    eta: float,
    weights: np.ndarray,
    objective: Objective,
    frozen: int = 1,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Differentiate the profiled objective with fixed samples and old columns.

    Returns:
        Weighted loss and adjoints of the trainable V and W columns only.

    Raises:
        ValueError: The objective, quadrature or frozen-column count is invalid.
        FloatingPointError: The lower or upper functional is unresolved at a log node.
    """
    _validate_fields(v, w, eta)
    if objective not in ("difference", "log_ratio") or not 1 <= frozen <= v.shape[1]:
        raise ValueError("Unknown objective or invalid frozen-column count")
    if (
        weights.shape != nodes.shape
        or nodes.ndim != 1
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError("Expected positive total quadrature weight on frequency nodes")
    q, r = linalg.qr(np.column_stack((w, v)), mode="economic")
    wc, vc = np.hsplit(r, 2)
    source = vc[:, 0]
    mass = source @ source
    dv = np.zeros_like(vc[:, frozen:])
    dw = np.zeros_like(dv)
    loss = 0.0
    for omega, weight in zip(nodes, weights / weights.sum(), strict=True):
        coeff = fit_bounds(vc, wc, omega, eta)
        x, y, f, g, upper, lower = _response(vc, wc, omega, eta, coeff)
        if objective == "log_ratio":
            if not (upper > 0 and lower > 0):
                raise FloatingPointError("Unresolved variational log ratio on fit pool")
            loss += weight * (np.log(upper) - np.log(lower))
            lam, nu = weight / upper, weight / lower
        else:
            lam = nu = weight / mass
            loss += lam * (upper - lower)
        a, b = coeff[frozen:].T
        d_action = 2 * (lam * np.outer(f, a) + nu * np.outer(g, b))
        dw += d_action
        dv += (
            2
            * (
                lam * eta**2 * np.outer(x, a)
                + nu * np.outer(eta**2 * y - eta * source, b)
            )
            - omega * d_action
        )
    return float(loss), q @ dv, q @ dw


def minimum_action(v: np.ndarray, w: np.ndarray, z: complex) -> float:
    """Compute the minimum driven-action norm per unit response norm on one pool.

    Returns:
        Smallest singular value after whitening the response columns.

    Raises:
        ValueError: The response columns are linearly dependent.
    """
    _validate_fields(v, w, z.imag)
    scale = linalg.norm(v, axis=0)
    if np.any(scale == 0) or np.linalg.matrix_rank(v / scale) != v.shape[1]:
        raise ValueError("Minimum action requires independent response columns")
    r = linalg.qr(v / scale, mode="economic")[1]
    whitened = linalg.solve_triangular(r.T, ((w - z * v) / scale).T, lower=True)
    return float(linalg.svdvals(whitened.T)[-1])
