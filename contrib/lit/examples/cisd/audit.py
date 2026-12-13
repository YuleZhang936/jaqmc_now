# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check molecular spectra after calculation. Reference values enter only here."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.cisd_response import evaluate_poles
from prolate import parallel_response
from pyscf import ci, gto, scf
from scipy.integrate import quad_vec
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent


def hydrogen(omega: np.ndarray, eta: float) -> np.ndarray:
    """Return the H 1s transform from bound and continuum oscillator strengths."""
    n = np.arange(2.0, 20001.0)
    energy = (1.0 - 1 / n**2) / 2
    strengths = (
        (256.0 / 3)
        * n**-3
        * np.exp((2 * n - 4) * np.log1p(-1 / n) - (2 * n + 4) * np.log1p(1 / n))
    )
    weights = strengths / (2 * energy)
    lines = np.zeros(len(omega))
    for b in range(0, len(n), 512):
        sl = slice(b, b + 512)
        lines += 1 / ((omega[:, None] - energy[sl]) ** 2 + eta**2) @ weights[sl]

    def continuum(k: float) -> np.ndarray:
        e = 0.5 * (1 + k * k)
        density = (
            256
            / 3
            * np.exp(-4 * np.arctan(k) / k)
            / ((1 + k * k) ** 4 * (-np.expm1(-2 * np.pi / k)))
        )
        # dE = k dk. Include two independent normalization integrals.
        return np.r_[
            k * density,
            k * density / (2 * e),
            k * density / (2 * e) / ((omega - e) ** 2 + eta**2),
        ]

    integral, _ = quad_vec(continuum, 0, np.inf, epsrel=1e-10)
    np.testing.assert_allclose(
        integral[:2] + np.asarray([strengths.sum(), weights.sum()]), 1.0, rtol=1e-8
    )
    return integral[2:] + lines


def regrid(data: np.lib.npyio.NpzFile, width: float) -> np.ndarray:
    """Evaluate archived poles with a different physical half-width.

    Returns:
        The estimates for each saved polarization.
    """
    return evaluate_poles(
        data["adjusted_poles"],
        data["dipole_strength"],
        data["omega"],
        width,
        threshold=float(data["adjusted_threshold"]) if data["continuum"] else None,
        fit_width=float(data["fit_width"]),
        tolerance=float(data["continuation_tolerance"]),
    )[1]


def check_ground(name: str, data: np.lib.npyio.NpzFile) -> None:
    """Compare against the PySCF iterative ground-state solver.

    Raises:
        ArithmeticError: The independent calculation did not converge.
    """
    atoms = (
        "O 0 0 0; H 0 1.43233673 1.10715266; H 0 -1.43233673 1.10715266"
        if name == "water"
        else "Li 0 0 0; H 0 0 3"
    )
    mol = gto.M(atom=atoms, unit="Bohr", basis=str(data["basis"]), verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    solver = ci.CISD(mf, frozen=int(data["frozen_core"])).run(conv_tol=1e-11)
    if not mf.converged or not solver.converged:
        raise ArithmeticError("Independent PySCF calculation failed")
    diff = float(data["ground_energy"]) - solver.e_tot
    np.testing.assert_allclose(diff, 0, atol=1e-9)
    print("ground energy difference from PySCF CISD", diff)


def audit(folder: Path) -> None:
    """Compare the atomic grids and print each molecular peak list."""
    reference = HERE.parent / "closed_shell"
    separations = {
        "h2plus": 2.0,
        "h2plus_sp": 2.0,
        "h2plus_short": 1.6,
        "h2plus_dense": 1.6,
        "h2plus_long": 2.4,
    }
    for file in sorted(folder.glob("*.npz")):
        with np.load(file) as data:
            x = data["omega"]
            width = float(data["eta"])
            y = regrid(data, width)
            np.testing.assert_allclose(y, data["signed_lit"], rtol=1e-7)
            print(
                file.stem,
                "seconds",
                float(data["total_seconds"]),
                "determinants",
                int(data["determinant_count"]),
            )
            for axis, line in zip(str(data["axes"]), y, strict=True):
                peaks = find_peaks(line, prominence=1.0)[0][:8]
                print(axis, np.column_stack((x[peaks], line[peaks])))
            if file.stem in separations:
                distance = separations[file.stem]
                coarse = parallel_response(x, width, distance, 90, 12, 0.42, 1.25)
                fine = parallel_response(x, width, distance, 110, 14, 0.48, 1.5)
                np.testing.assert_allclose(coarse, fine, rtol=2e-6)
                error = abs(y[0] / fine - 1)
                print(
                    "reference change, mean, maximum, location, within 2%",
                    max(abs(coarse / fine - 1)),
                    error.mean(),
                    error.max(),
                    x[error.argmax()],
                    (error <= 0.02).sum(),
                )
            if file.stem == "h":
                for eta in (0.002, 0.003, 0.004, 0.006):
                    error = abs(regrid(data, eta)[0] / hydrogen(x, eta) - 1)
                    print(
                        "eta, mean, maximum, within 2%",
                        eta,
                        error.mean(),
                        error.max(),
                        (error <= 0.02).sum(),
                    )
            if file.stem == "he":
                ref = np.loadtxt(
                    reference / "frequency_he_10000.csv", delimiter=",", skiprows=1
                )
                np.testing.assert_allclose(x, ref[:, 0])
                for key in ("orbital_lit", "adjusted_lit", "signed_lit"):
                    error = abs(data[key][0] / ref[:, 3] - 1)
                    print(
                        key,
                        "mean, maximum, within 2%",
                        error.mean(),
                        error.max(),
                        (error <= 0.02).sum(),
                    )
            if file.stem == "lih_frozen":
                ref = np.loadtxt(
                    reference / "nes_molecules/lih_reference.csv",
                    delimiter=",",
                    skiprows=1,
                )
                np.testing.assert_allclose(x[::4], ref[:, 0])
                print(
                    "maximum difference against 30-state CI",
                    np.max(abs(y[0, ::4] / ref[:, 1] - 1)),
                )
            if file.stem in {"lih_frozen", "lih_all", "water"}:
                check_ground(file.stem, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=HERE / "results")
    audit(parser.parse_args().folder)
