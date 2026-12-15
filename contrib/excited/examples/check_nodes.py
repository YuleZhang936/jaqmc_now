# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Identify radial sign changes in the ionic ground-state projection."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from jaqmc_contrib_excited.singlet import Hidden
from numpy.polynomial.legendre import leggauss


def project(
    model: Hidden, coefficients: np.ndarray, radii: np.ndarray, order: int
) -> np.ndarray:
    """Project the second electron on the hydrogenic 1s ionic state.

    Returns:
        The projection along the polar axis, up to constant normalization.
    """
    x, w = leggauss(order)
    scale = 10 / model.charge
    y = scale * (x + 1)
    s = np.repeat(y, order)[:, None]
    mu = np.tile(x, order)[:, None]
    weights = np.outer(scale * w * y * y * np.exp(-model.charge * y), w).ravel()
    projection = []
    for radius in radii:
        r = np.full_like(s, radius)
        u = np.sqrt(s * s + r * r - 2 * r * s * mu)
        direct = model.fields(r, s, u)[2] @ coefficients
        exchange = model.fields(s, r, u)[2] @ coefficients
        projection.append(weights @ (r * direct + s * mu * exchange))
    return np.array(projection)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--order", type=int, default=18)
    args = parser.parse_args()
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["seed", "column", "order", "relative_cutoff", "sign_changes"])
    for path in args.files:
        with np.load(path, allow_pickle=False) as data:
            z = float(data["charge"])
            model = Hidden(
                z, data["decay"], data["kernel"], data["bias"], data["frequency"]
            )
            radii = np.geomspace(0.08 / z, 450 / (z - 1), 550)
            projected = project(model, data["state_weights"], radii, args.order)
            for i, v in enumerate(projected.T, 1):
                for cutoff in (0.0, 1.0e-6, 1.0e-4, 1.0e-2):
                    signs = np.sign(v[np.abs(v) > cutoff * np.max(np.abs(v))])
                    output.writerow(
                        (
                            int(data["seed"]),
                            i,
                            args.order,
                            cutoff,
                            np.count_nonzero(np.diff(signs)),
                        )
                    )


if __name__ == "__main__":
    main()
