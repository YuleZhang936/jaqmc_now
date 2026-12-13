# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Basis extrapolation and continuation of discrete molecular dipole measures."""

import numpy as np
from scipy.interpolate import AAA

from jaqmc_contrib_lit.cisd import DipoleMeasure, dipole_measure
from jaqmc_contrib_lit.config import CISDConfig


def _resolvent(energy: np.ndarray, strength: np.ndarray, z: np.ndarray) -> np.ndarray:
    # Block by shift to avoid a full grid by determinant-sized work array.
    out = np.empty((len(z), strength.shape[1]), dtype=complex)
    for i in range(0, len(z), 128):
        sl = slice(i, i + 128)
        out[sl] = (1 / (energy - z[sl, None])) @ strength
    return out.T


def _extrapolate(
    primary: DipoleMeasure, small: DipoleMeasure, opt: CISDConfig
) -> tuple[np.ndarray, float, np.ndarray]:
    factor = 1 / ((opt.cardinal / (opt.cardinal - 1)) ** opt.extrapolation_power - 1)
    delta = primary.threshold - small.threshold
    threshold = primary.threshold + factor * delta
    shifted = primary.energy.copy()
    matched = np.full(len(shifted), -1, dtype=int)
    # Match isolated lines by mutual nearest binding energy. Preserve the
    # fine-basis distance to threshold for the dense pseudocontinuum.
    a = primary.energy - primary.threshold
    b = small.energy - small.threshold
    bright = np.flatnonzero(primary.strength.sum(1) > 1e-12 * primary.strength.sum())
    other = np.flatnonzero(small.strength.sum(1) > 1e-12 * small.strength.sum())
    width = opt.fit_width
    shifted[a >= -3 * width] += factor * delta
    for i in bright[a[bright] < -3 * width]:
        j = other[np.argmin(abs(a[i] - b[other]))]
        # Degenerate partners can share a match across Cartesian axes.
        nearest = bright[np.argmin(abs(b[j] - a[bright]))]
        if abs(a[i] - b[j]) <= width and abs(a[i] - a[nearest]) < 1.0e-8:
            shifted[i] += factor * (primary.energy[i] - small.energy[j])
            matched[i] = j
    return shifted, threshold, matched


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
            f = _resolvent(energy[active], strength[active], ray)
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
    direct = _resolvent(energy, strength, z).imag / eta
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


def spectrum(
    opt: CISDConfig,
    primary: DipoleMeasure,
    small: DipoleMeasure | None,
    omega: np.ndarray,
    eta: float,
) -> dict:
    """Evaluate the entire grid and retain each numerical approximation separately.

    Returns:
        Raw poles and norms, optional extrapolated poles, continuation and spread.
    """
    z = omega + 1j * eta
    strength = primary.strength
    energy, threshold = primary.energy, primary.threshold
    result = dict(
        method="cisd",
        basis=opt.basis,
        fit_width=opt.fit_width,
        continuum=opt.continuum,
        continuation_tolerance=opt.continuation_tolerance,
        diffuse_layers=opt.diffuse_layers,
        diffuse_lmax=opt.diffuse_lmax,
        diffuse_ratio=opt.diffuse_ratio,
        uncontract=opt.uncontract,
        orbitals=primary.orbitals,
        frozen_core=primary.frozen_core,
        determinant_count=primary.determinants,
        largest_block=primary.largest_block,
        ground_energy=primary.ground,
        ionization_energy=primary.threshold,
        electronic_seconds=primary.seconds,
        poles=primary.energy,
        dipole_strength=strength,
        weighted_sum=2 * primary.energy @ strength,
        source_strength=strength.sum(0),
        protocol_passed=False,
        real_space_validated=False,
    )
    if small is not None:
        energy, threshold, matches = _extrapolate(primary, small, opt)
        result.update(
            smaller_basis=opt.smaller_basis,
            cardinal=opt.cardinal,
            extrapolation_power=opt.extrapolation_power,
            smaller_poles=small.energy,
            smaller_dipole_strength=small.strength,
            smaller_ground_energy=small.ground,
            smaller_ionization_energy=small.threshold,
            smaller_seconds=small.seconds,
            matched_indices=matches,
        )
    direct, estimate, spread = evaluate_poles(
        energy,
        strength,
        omega,
        eta,
        threshold=threshold if opt.continuum else None,
        tolerance=opt.continuation_tolerance,
        fit_width=opt.fit_width,
    )
    if small is not None:
        result["smaller_lit"] = _resolvent(small.energy, small.strength, z).imag / eta
    result.update(
        orbital_lit=_resolvent(primary.energy, strength, z).imag / eta
        if small is not None
        else direct,
        adjusted_poles=energy,
        adjusted_threshold=threshold,
        adjusted_lit=direct,
        signed_lit=estimate,
        broadened=estimate * eta / np.pi,
        continuation_iqr=spread,
        spectrum_nonnegative=bool(
            np.isfinite(estimate).all() and np.all(estimate >= 0)
        ),
    )
    return result


def run_cisd(
    opt: CISDConfig, omega: np.ndarray, axes: tuple[int, ...], eta: float
) -> dict:
    """Return the molecular response without a neural checkpoint."""
    small = dipole_measure(opt, axes, opt.smaller_basis) if opt.smaller_basis else None
    primary = dipole_measure(opt, axes, opt.basis)
    return dict(
        spectrum(opt, primary, small, omega, eta),
        axis_indices=axes,
        electrons=opt.system.electron_spins,
    )
