# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refit the archived He matrices and check the published blind measurements."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from jaqmc_contrib_lit.bounds_run import evaluate_spaces
from upath import UPath


def replay(run: Path, reference: np.ndarray) -> None:
    with (
        np.load(run / "bounds_fields.npz", allow_pickle=False) as fields,
        np.load(run / "lit_spectrum.npz", allow_pickle=False) as saved,
        TemporaryDirectory() as temp,
    ):
        result = evaluate_spaces(
            fields["fit"],
            fields["holdout"],
            fields["z"],
            int(fields["parent_dim"]),
            int(fields["heads"]),
            UPath(temp),
        )
        for key, value in result.items():
            if np.asarray(value).dtype.kind in "USb":
                np.testing.assert_array_equal(value, saved[key], err_msg=key)
            else:
                np.testing.assert_allclose(
                    value, saved[key], rtol=1e-8, atol=1e-10, err_msg=key
                )

        # Evaluate the complex driven equation directly on every held-out factor.
        for group, factor in enumerate(fields["holdout"]):
            w, v = np.hsplit(factor, 2)
            coeff = result["coefficients"]
            c = coeff[..., 0] + 1j * coeff[..., 1]
            response = c @ v.T
            residual = c @ w.T - fields["z"][:, None] * response - v[:, 0]
            np.testing.assert_allclose(
                np.linalg.norm(residual, axis=-1) / np.linalg.norm(v[:, 0]),
                saved["rho"][:, :, group],
                rtol=1e-9,
            )
            np.testing.assert_allclose(
                np.sum(abs(response) ** 2, axis=-1),
                saved["response_norm_squared"][:, :, group],
                rtol=1e-9,
            )

        omega = fields["z"].real
        index = abs(omega[:, None] - reference["omega_Ha"]).argmin(axis=1)
        np.testing.assert_allclose(
            reference["omega_Ha"][index], omega, rtol=0, atol=1e-12
        )
        error = abs(
            result["response_norm_squared"] / reference["reference_Lz"][index] - 1
        )
        passing = ((result["rho"] <= 0.01) & (error <= 0.02)).all(axis=2).sum(axis=-1)
        with (run / "he_bounds_scores.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        for arm, name in enumerate(result["arms"]):
            for fit, count in enumerate(passing[arm]):
                row = next(
                    row
                    for row in scores
                    if row["space"] == name and int(row["fit"]) == fit
                )
                np.testing.assert_equal(count, int(row["external_pass_points"]))
        print(
            f"{run.name}: {result['rho'].size:,} measurements verified; "
            f"passing frequencies per space and fit: {passing.tolist()}"
        )


if __name__ == "__main__":
    archive = Path(__file__).resolve().parent
    table = np.genfromtxt(
        archive.parents[1] / "examples/closed_shell/frequency_he_10000.csv",
        names=True,
        delimiter=",",
    )
    for experiment in ("he_bounds_pilot", "he_bounds_validation"):
        replay(archive / "runs/frequency_lit" / experiment, table)
