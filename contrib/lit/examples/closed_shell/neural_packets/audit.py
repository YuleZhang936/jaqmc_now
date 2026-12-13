# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Audit the direct, independently measured response and optional feature changes."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
SYSTEMS = ("he", "h2plus", "h2", "hehplus", "h3plus", "lih")


def collect(source: Path, label: str) -> None:
    """Retain model weights, independent curves and mean validation matrices."""
    with np.load(source / label / "lit_spectrum.npz") as d:
        fields = (
            "method axes eta seed omega total_seconds ground_seconds training_seconds "
            "ground_energy ground_coefficients spectator_coefficients "
            "ground_validation "
            "source_centers source_strength_by_group radial_even radial_odd "
            "packet_initial packet_omega packet_loss rank_tolerance fit_samples "
            "blind_samples eval_pool_sha256 blind_importance_ess pooled_energies "
            "pooled_vectors pooled_dipoles stage_norm stage_residual "
            "stage_norm_by_group stage_residual_by_group signed_lit "
            "equation_relative_residual in_space_residual out_of_space_residual "
            "stage_internal_pass stage_group_internal_pass protocol_passed"
        )
        out = {key: d[key] for key in fields.split()}
        for key in ("overlap", "action", "squared"):
            out[f"blind_mean_{key}"] = np.mean(
                [d[f"blind_{i}_{key}"] for i in range(len(d["ground_validation"]))],
                axis=0,
            )
    np.savez_compressed(DATA / f"{label}.npz", **out)


def control(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return each comparison on its original grid, with no interpolation."""
    if name == "he":
        data = np.loadtxt(
            HERE.parent / "frequency_he_10000.csv", delimiter=",", skiprows=1
        )
        return data[:, 0], data[:, 3]
    if name in ("h2", "lih"):
        data = np.loadtxt(
            HERE.parent / "nes_molecules" / f"{name}_reference.csv",
            delimiter=",",
            skiprows=1,
        )
        return data[:, 0], data[:, 1]
    with np.load(DATA / f"{name}_ref.npz") as d:
        return d["omega"], d["prolate_110" if name == "h2plus" else "aug-cc-pvtz"]


def audit(name: str, label: str) -> None:
    """Recompute blind statistics and report the first three local maxima."""
    with np.load(DATA / f"{label}.npz") as d:
        x, y = d["omega"], d["signed_lit"][0]
        rho = d["equation_relative_residual"][0]
        mass = d["source_strength_by_group"]
        groups = d["stage_residual_by_group"][:, -1]
        norm = d["stage_norm_by_group"][:, -1]
        np.testing.assert_allclose(y, norm[:, :, 0].mean(0))
        np.testing.assert_allclose(
            rho**2, np.average(groups[:, :, 0] ** 2, axis=0, weights=mass[:, 0])
        )
        np.testing.assert_allclose(
            rho**2,
            d["in_space_residual"][0] ** 2 + d["out_of_space_residual"][0] ** 2,
            atol=1e-4,
            rtol=1e-3,
        )
        peak = find_peaks(y, prominence=10)[0][:3]
        print(
            label,
            "seconds",
            round(float(d["total_seconds"]), 2),
            "energy",
            float(d["ground_energy"]),
            "ground RMS",
            np.sqrt(d["ground_validation"][:, 1].mean()),
            "passed",
            bool(d["protocol_passed"]),
        )
        print("Peaks, heights and residuals", np.c_[x[peak], y[peak], rho[peak]])
        print("Peak residuals by fit", d["stage_residual"][:, peak, 0])
        print("Pooled points below 1% residual", sum(rho < 0.01))
        ref_x, ref = control(name)
        ix = find_peaks(ref, prominence=10)[0][:3]
        print("Control", np.c_[ref_x[ix], ref[ix]])
        if name in ("he", "h2plus"):
            np.testing.assert_allclose(x, ref_x)
            err = abs(y / ref - 1)
            print("Mean, max, count within 2%", err.mean(), err.max(), sum(err < 0.02))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    for system in SYSTEMS:
        for tag in (system,) if system == "he" else (system, system + "_env"):
            if args.collect:
                collect(args.collect, tag)
            audit(system, tag)
