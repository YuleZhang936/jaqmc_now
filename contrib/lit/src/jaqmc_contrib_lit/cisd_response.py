# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Basis extrapolation and continuation of discrete molecular dipole measures."""

import numpy as np

from jaqmc_contrib_lit.cisd import DipoleMeasure, dipole_measure
from jaqmc_contrib_lit.config import CISDConfig
from jaqmc_contrib_lit.resolvent import evaluate_poles as evaluate_poles
from jaqmc_contrib_lit.resolvent import resolvent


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
        result["smaller_lit"] = resolvent(small.energy, small.strength, z).imag / eta
    result.update(
        orbital_lit=resolvent(primary.energy, strength, z).imag / eta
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
