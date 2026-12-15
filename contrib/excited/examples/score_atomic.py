# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Score saved singlet P states against Wiese and Fuhr, Tables 14 and 24."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# https://www.nist.gov/system/files/documents/srd/jpcrd382009565p.pdf#page=49
# The lower level is the ground state in every entry. Energies are in cm^-1.
REFERENCE = {
    2: {
        2: (171134.8951, 0.27625),
        3: (186209.3632, 0.073460),
        4: (191492.7101, 0.029873),
        5: (193942.4605, 0.015045),
        6: (195274.9067, 0.0086306),
        7: (196079.0858, 0.0054073),
        8: (196601.3985, 0.0036108),
    },
    3: {
        2: (501808.59, 0.45668),
        3: (561752.82, 0.11065),
        4: (582830.11, 0.043671),
        5: (592634.91, 0.021698),
        6: (597836.00, 0.012363),
        7: (600998.00, 0.0077136),
    },
}
WAVENUMBER_PER_HARTREE = 219474.63137


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--first-n",
        type=int,
        required=True,
        help="First independently identified P state",
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "charge",
            "seed",
            "n",
            "gap_Ha",
            "delta_mHa",
            "f_length",
            "error_length_pct",
            "f_velocity",
            "error_velocity_pct",
            "residual_mHa",
            "ground_residual_mHa",
            "grid_drift_mHa",
            "overlap_error",
        )
    )
    for path in args.files:
        with np.load(path, allow_pickle=False) as data:
            charge = data["charge"].item()
            if charge not in REFERENCE:
                parser.error("Only He and Li+ are tabulated")
            for row, gap in enumerate(data["gaps"]):
                n = args.first_n + row
                reference = REFERENCE[charge].get(n)
                wavenumber, f = reference or (np.nan, np.nan)
                length = data["length"][row]
                velocity = data["velocity"][row]
                values = [
                    gap,
                    1000 * (gap - wavenumber / WAVENUMBER_PER_HARTREE),
                    length,
                    100 * (length / f - 1),
                    velocity,
                    100 * (velocity / f - 1),
                    1000 * data["residuals"][row],
                    1000 * data["ground_residual"],
                    1000 * data["drift"],
                    data["orthogonality_error"],
                ]
                writer.writerow(
                    [
                        int(charge),
                        data["seed"].item(),
                        n,
                        *[f"{v:.10g}" if np.isfinite(v) else "" for v in values],
                    ]
                )


if __name__ == "__main__":
    main()
