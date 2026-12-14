# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Diagnose direction and coefficient reuse on two Be development groups."""

import argparse
import csv
from itertools import islice
from pathlib import Path

import jax
import numpy as np
from balance_fields import field_rows, start_point
from balance_solve import PENALTY, amplitudes, grow, reduced, statistics
from partition_solve import unpack


def pilot(folder: Path, cache: Path, fit: Path, output: Path) -> None:
    """Compare direct transfer and refitting on the second development group."""
    base, c, trial = start_point("be", folder, 701)
    with np.load(fit) as data:
        np.testing.assert_equal(data["digests"], base["digests"])
        grid = data["grid"]
        degree = int(data["degree"])
    matrices = []
    groups = field_rows("be", folder, cache, base, trial, degree)
    for rows, _, _ in islice(groups, 2):
        g = unpack(np.asarray(rows.T @ rows / 2))
        matrices.append(g / g[0, 1, 1])
    first, second = matrices
    z = base["z"]
    high = z.real >= base["threshold"]
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("ridge", "fit", "all_gain_pct", "above_gain_pct"))
        for ridge in (1e-10, 1e-7, 1e-5, 1e-3, 0.1):
            basis, _ = grow(c, z, first, grid, None, ridge=ridge)
            train = reduced(c, z, first, basis)
            check = reduced(c, z, second, basis)
            width = basis.shape[1]
            a, _ = amplitudes(train, width, PENALTY, "paired")
            b, _ = amplitudes(check, width, PENALTY, "paired")
            for name, model, amp in (
                ("selection", train, a),
                ("transfer", check, a),
                ("refit", check, b),
            ):
                sq = statistics(model, amp)[1]
                gain = 100 * (1 - sq / model["baseline"])
                writer.writerow((ridge, name, gain.mean(), gain[high].mean()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "cache", "fit", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        pilot(args.folder, args.cache, args.fit, args.output)
