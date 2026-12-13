# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolvents and continuation of discrete dipole spectral measures."""

import numpy as np
from scipy.interpolate import AAA


def resolvent(energy: np.ndarray, strength: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return the dipole resolvent for each axis and complex frequency."""
    # Block by shift to avoid a full grid by determinant-sized work array.
    out = np.empty((len(z), strength.shape[1]), dtype=complex)
    for i in range(0, len(z), 128):
        sl = slice(i, i + 128)
        out[sl] = (1 / (energy - z[sl, None])) @ strength
    return out.T


def _continue(
    energy: np.ndarray,
    strength: np.ndarray,
    threshold: float,
    z: np.ndarray,
    direct: np.ndarray,
    tolerance: float,
    width: float,
) -> tuple[np.ndarray, np.ndarray]:
    blend = np.clip(((z.real - threshold) / width + 3) / 2, 0.0, 1.0)
    mask = blend > 0
    if not np.any(mask):
        return direct.copy(), np.zeros_like(direct)
    # A family of tilted rays avoids fitting the artificial sequence of
    # real-axis continuum poles. Keep their dispersion as a sensitivity check.
    t = np.geomspace(width / 3, 500 * width, 200) - width / 3
    # Score whole curves on a fixed mesh so the choice does not change
    # with output resolution or jump between rational fits at adjacent points.
    probe = threshold + width * (np.linspace(-3.0, 50.0, 256) + 1j)
    evaluation = np.concatenate((probe, z[mask]))
    samples = []
    active = strength.sum(1) > 1e-15 * strength.sum()
    for offset in (6, 8, 10):
        for angle in np.deg2rad(np.arange(72, 91, 3)):
            ray = threshold - offset * width + 1j * width + t * np.exp(1j * angle)
            f = resolvent(energy[active], strength[active], ray)
            candidate = np.stack(
                [
                    AAA(ray, g, rtol=tolerance, max_terms=50, clean_up=False)(
                        evaluation
                    ).imag
                    / evaluation.imag
                    for g in f
                ]
            )
            samples.append(candidate)
    curves = np.asarray(samples)
    low, median, high = np.quantile(curves, (0.25, 0.5, 0.75), axis=0)
    scale = np.maximum(high - low, 0.005 * abs(median))
    deviation = abs(curves - median) / np.maximum(scale, np.finfo(float).tiny)
    scores = np.median(deviation[:, :, : len(probe)], axis=2)
    keep = np.argsort(scores, axis=0)[: len(curves) // 2]
    central = np.take_along_axis(curves, keep[:, :, None], axis=0).mean(axis=0)
    out = direct.copy()
    spread = np.zeros_like(direct)
    out[:, mask] += blend[mask] * (central[:, len(probe) :] - direct[:, mask])
    spread[:, mask] = blend[mask] * (high - low)[:, len(probe) :]
    return out, spread


def evaluate_poles(
    energy: np.ndarray,
    strength: np.ndarray,
    omega: np.ndarray,
    eta: float,
    *,
    threshold: float | None = None,
    fit_width: float = 0.003,
    tolerance: float = 3.0e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reevaluate saved poles at any positive width without electronic structure work.

    Returns:
        Direct LIT, the estimate with optional continuation and its interquartile
        spread. All arrays are indexed by axis and then frequency.

    Raises:
        ValueError: The grid, poles, strengths or continuation settings are invalid.
    """
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("The broadening must be positive")
    if omega.ndim != 1 or not omega.size or not np.isfinite(omega).all():
        raise ValueError("Expected a nonempty finite frequency vector")
    if (
        energy.ndim != 1
        or strength.ndim != 2
        or len(energy) != len(strength)
        or not np.isfinite(energy).all()
        or not np.isfinite(strength).all()
        or np.any(strength < 0)
        or np.any(strength.sum(0) <= 0)
    ):
        raise ValueError("Expected one finite nonnegative strength per pole and axis")
    z = omega + 1j * eta
    direct = resolvent(energy, strength, z).imag / eta
    if threshold is None:
        return direct, direct, np.zeros_like(direct)
    if (
        not np.isfinite(threshold)
        or threshold <= 0
        or not np.isfinite(fit_width)
        or fit_width <= 0
        or not 0 < tolerance < 1
    ):
        raise ValueError("Invalid threshold, fit width or tolerance for continuation")
    estimate, spread = _continue(
        energy, strength, threshold, z, direct, tolerance, fit_width
    )
    return direct, estimate, spread
