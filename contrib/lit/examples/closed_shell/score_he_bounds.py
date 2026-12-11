# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Score a completed variational He run against the same-width reference."""

import argparse
import csv
from pathlib import Path

import numpy as np

from jaqmc.utils.cli import load_yaml


def score(run: Path) -> None:
    """Write per-fit scores with pointwise tests across all held-out groups.

    Raises:
        ValueError: The system, polarization, broadening or reference grid differs.
    """
    with (run / "lit_config.yaml").open() as config:
        checkpoint = Path(load_yaml(config)["lit"]["ground"]["checkpoint_path"])
    ground = checkpoint if checkpoint.is_dir() else checkpoint.parent
    with (ground / "train_config.yaml").open() as config:
        system = load_yaml(config)["system"]
    reference = np.genfromtxt(
        Path(__file__).with_name("frequency_he_10000.csv"), names=True, delimiter=","
    )
    with np.load(run / "lit_spectrum.npz") as data:
        if (
            system.get("symbol") != "He"
            or str(data["method"]) != "variational_bounds"
            or str(data["axes"]) != "z"
            or not np.isclose(data["eta"], 0.003, rtol=0, atol=1e-14)
        ):
            raise ValueError(
                "This reference requires a He z-dipole bounds run at eta=0.003 Ha"
            )
        omega = data["omega"]
        # Grid rounding can put an equal node on either side of its reference.
        index = np.abs(omega[:, None] - reference["omega_Ha"]).argmin(axis=1)
        if not np.allclose(omega, reference["omega_Ha"][index], rtol=0, atol=1e-12):
            raise ValueError(
                "Every output frequency must appear in the He reference grid"
            )
        error = np.abs(
            data["response_norm_squared"] / reference["reference_Lz"][index] - 1
        )
        rho = np.sqrt(data["rho_squared"])
        joint = (rho <= 0.01) & (error <= 0.02)
        with (run / "he_bounds_scores.csv").open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(
                (
                    "space",
                    "fit",
                    "frequencies",
                    "groups",
                    "valid_intervals",
                    "internal_pass_points",
                    "external_pass_points",
                    "mean_log_ratio",
                    "mean_rho_squared",
                    "worst_rho",
                    "worst_norm_relative_error",
                )
            )
            for arm, name in enumerate(data["arms"]):
                for fit in range(joint.shape[1]):
                    ix = (arm, fit)
                    out.writerow(
                        (
                            name,
                            fit,
                            len(omega),
                            joint.shape[2],
                            np.count_nonzero(data["interval_valid"][ix]),
                            np.count_nonzero(
                                data["group_internal_pass"][ix].all(axis=0)
                            ),
                            np.count_nonzero(joint[ix].all(axis=0)),
                            data["mean_log_ratio"][ix],
                            data["mean_rho_squared"][ix],
                            rho[ix].max(),
                            error[ix].max(),
                        )
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    score(parser.parse_args().run)
