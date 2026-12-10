# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Export the uniform axial H2 scan and compare with the B and B' lines."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.spectrum) as data:
        frequency = data["omega"]
        eta = float(data["eta"])
        axis = str(data["axes"]).index("z")
        lit = data["signed_lit"][axis]
        norm = data["norm_lit"][axis]
        residual = data["equation_relative_residual"][axis]
        threshold = 16.45 / 27.21138625  # Literature vertical IP at 1.4 bohr.
        table = np.column_stack(
            (
                frequency,
                lit,
                data["signed_lit_standard_error"][axis],
                norm,
                residual,
                data["residual_by_group"][axis],
            )
        )
    np.savetxt(
        args.output / "h2_uniform.csv",
        table,
        delimiter=",",
        fmt="%.10g",
        header="omega_Ha,signed_lit,validation_se,norm_lit,relative_residual,"
        + ",".join(f"validation_residual_{i + 1}" for i in range(table.shape[1] - 5)),
        comments="",
    )
    # H2 at 1.4 bohr, axial polarization. The references are documented in
    # README.md. For a Sigma-to-Sigma transition, |Dz|^2 = 3 f / (2 E).
    energies = np.array([0.46873231, 14.85 / 27.21138625])
    strengths = 3 * np.array([0.301, 0.058]) / (2 * energies)
    two_lines = (strengths / ((frequency[:, None] - energies) ** 2 + eta**2)).sum(1)
    fig, (spectrum, defect) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8.5, 5.8),
        height_ratios=(2, 1),
        layout="constrained",
    )
    for axis in (spectrum, defect):
        axis.axvspan(threshold, frequency[-1], color="#e3eef4", zorder=-1)
        axis.axvline(threshold, color="#6f8e9e", linewidth=0.9)
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.18)
    spectrum.plot(frequency, lit, color="#124c6c", label="Stationary LIT")
    spectrum.plot(
        frequency, norm, color="#99831a", linestyle=":", label="Response norm"
    )
    spectrum.plot(
        frequency,
        two_lines,
        color="#ba5829",
        linestyle="--",
        label="Reference B + B' lines only",
    )
    spectrum.set_yscale("symlog", linthresh=10)
    spectrum.set_ylabel("Axial LIT (atomic units)")
    spectrum.set_title(f"H₂ at 1.4 bohr, Lorentz half-width {eta:g} Ha", loc="left")
    spectrum.legend(frameon=False, fontsize=9)
    defect.plot(frequency, 100 * residual, color="#124c6c")
    defect.set_ylabel("Equation residual (%)")
    defect.set_xlabel("Excitation energy (Ha)")
    defect.set_xlim(frequency[0], frequency[-1])
    defect.set_ylim(bottom=0)
    defect.text(
        0.98,
        0.94,
        "Single-ionization region",
        transform=defect.transAxes,
        ha="right",
        va="top",
        color="#426473",
        fontsize=9,
    )
    fig.savefig(args.output / "h2_uniform.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
