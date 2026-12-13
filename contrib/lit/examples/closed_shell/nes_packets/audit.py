# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare matched NES initializations, with separate continuum diagnostics."""

from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.resolvent import evaluate_poles
from scipy import linalg
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"


def raw_spectrum(omega: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """Return a single ten-state spectrum from the pooled first two scrambles."""
    overlap, action, _, dipole = moments[:2].mean(0)
    energy, c = linalg.eigh((action + action.T) / 2, overlap)
    weight = (c[:, 1:].T @ dipole @ c[:, 0]) ** 2
    return weight @ (1 / ((omega - (energy[1:, None] - energy[0])) ** 2 + 0.003**2))


def compare() -> dict[str, np.ndarray]:
    """Return He curves and print errors, ablations and paired differences."""
    table = np.loadtxt(
        HERE.parent / "frequency_he_10000.csv", delimiter=",", skiprows=1
    )
    x, ref = table[:, 0], table[:, 3]
    curves = {"omega": x, "reference": ref}
    for path in sorted(DATA.glob("*.npz")):
        label = path.stem
        with np.load(path) as data:
            if label.endswith("_raw"):
                curves[label] = raw_spectrum(x, data["moments"])
                continue
            omega = data["omega"]
            y = data["signed_lit"][0]
            rho = data["equation_relative_residual"][0]
            pk = find_peaks(y, prominence=10)[0][:4]
            print(label, "seconds", float(data["total_seconds"]))
            print("energy, height, residual", np.c_[omega[pk], y[pk], rho[pk]])
            ratio = data["pooled_projected_lit"] / data["omit_states_projected"]
            print(
                "mean, max change on ablation",
                abs(ratio - 1).mean(),
                abs(ratio - 1).max(),
            )
            if label.startswith("h2"):
                continue
            np.testing.assert_allclose(omega, x)
            curves[label] = y
            # For this benchmark the ion has one electron and nuclear charge 2.
            # Its analytic ground energy is -Z^2/2. No empirical peak information.
            threshold = -2.0 - float(data["ground_energy"])
            direct, estimate, _ = evaluate_poles(
                data["pooled_energies"],
                data["pooled_dipoles"] ** 2,
                omega,
                float(data["eta"]),
                threshold=threshold,
                fit_width=0.009,
            )
            np.testing.assert_allclose(direct, data["pooled_projected_lit"], rtol=1e-9)
            curves[f"{label}_continued"] = estimate[0]
    for name, curve in list(curves.items())[2:]:
        err = abs(curve / ref - 1)
        print(
            name,
            "first, mean, max, within 2%",
            x[curve.argmax()],
            err.mean(),
            err.max(),
            sum(err <= 0.02),
        )
        if name.startswith("dz_"):
            other = curves[name.replace("dz_", "tz_")]
            delta = 2 * abs(curve - other) / (curve + other)
            print(
                "paired mean, max, max through 0.875 Ha",
                delta.mean(),
                delta.max(),
                delta[x <= 0.875].max(),
            )
    return curves


if __name__ == "__main__":
    compare()
