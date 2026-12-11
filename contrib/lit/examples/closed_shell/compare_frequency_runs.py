# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Score two paired He training runs against the archived folded spectrum."""

import argparse
import csv
from pathlib import Path

import numpy as np


def compare(baseline: Path, trial: Path) -> None:
    """Write pointwise spectra and global accuracy for matched ground and grid."""
    ref = np.genfromtxt(
        Path(__file__).with_name("frequency_he_10000.csv"), names=True, delimiter=","
    )
    with (
        np.load(baseline / "lit_spectrum.npz") as base,
        np.load(trial / "lit_spectrum.npz") as changed,
    ):
        for key in (
            "omega",
            "training_omega",
            "seed",
            "ground_step",
            "ground_energy",
            "eta",
            "axes",
            "electrons",
            "adam_updates",
        ):
            np.testing.assert_array_equal(base[key], changed[key])
        omega = base["omega"]
        np.testing.assert_allclose(omega, ref["omega_Ha"], rtol=0, atol=1e-12)
        reference = ref["reference_Lz"]
        points = [np.argmin(abs(omega - x)) for x in (0.77975, 0.84850, 0.95)]
        columns = [omega, reference]
        with (trial / "paired_scores.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "arm",
                    "selected_step",
                    "first_line_Lz",
                    "second_line_Lz",
                    "continuum_Lz",
                    "median_absolute_relative_error",
                    "within_2_percent",
                    "worst_blind_rho",
                ]
            )
            for arm, result in (("baseline", base), ("trial", changed)):
                norm = result["stage_norm"][-1, :, 0]
                rho = result["stage_residual"][-1, :, 0]
                error = abs(norm / reference - 1)
                writer.writerow(
                    [
                        arm,
                        int(result["selected_step"]),
                        *norm[points],
                        np.median(error),
                        np.count_nonzero(error <= 0.02),
                        rho.max(),
                    ]
                )
                columns.extend((norm, rho))
        np.savetxt(
            trial / "paired_spectrum.csv",
            np.column_stack(columns),
            delimiter=",",
            comments="",
            header="omega_Ha,reference,baseline_Lz,baseline_rho,trial_Lz,trial_rho",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.trial)
