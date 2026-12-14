# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refit only the reduced response on samples excluded from proposing the directions."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from audit import DATA
from drive_solve import Model, realize
from drive_validate import blocks
from partition_solve import unpack
from solve_ions import measure


def refit(tag: str, folder: Path, fit: Path, output: Path) -> None:
    """Measure both fixed direction sets on the same independent parent draws."""
    start = perf_counter()
    with (
        np.load(fit) as original,
        np.load(folder / "parent.npz") as base,
        np.load(DATA / f"{tag}_scatter_test.npz") as prior,
    ):
        for key in ("tag", "seed", "z", "energy", "dipole", "threshold"):
            np.testing.assert_equal(original[key], base[key])
        np.testing.assert_equal(base["stream"], 571)
        np.testing.assert_equal(base["tag"], tag)
        digests = base["digests"]
        np.testing.assert_equal(digests, prior["digests"])
        model = dict(original)
        c, z = base["c"], base["z"]
        info: Model = dict(
            tag=tag, readout_digests=digests, readout_cache_s=base["seconds"]
        )
    total = None
    for i, (rows, angular, _) in enumerate(blocks(folder, model, digests, 571)):
        # Match the proposal fit's sample count and ordinary estimator.
        original_rows = rows[: len(angular)]
        gram = original_rows.T @ original_rows
        total = gram if total is None else total + gram
        total.block_until_ready()
        print(tag, i, perf_counter() - start, flush=True)
    assert total is not None
    full = unpack(np.asarray(total))
    full = full / full[0, 1, 1]
    start_idx = len(c)
    for label in ("initial", "trained"):
        end = start_idx + model[label + "_directions"].shape[1]
        cols = np.r_[0 : len(c), start_idx:end]
        reduced = full[:, cols[:, None], cols]
        solutions, _ = realize(tag, c, z, reduced)
        info[label + "_grams"] = reduced
        info[label + "_metrics"] = np.stack([measure(reduced, a, z) for a in solutions])
        start_idx = end
    np.testing.assert_equal(start_idx, len(full[0]))
    np.savez_compressed(output, **info, readout_s=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("input", "fit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        refit(args.tag, args.input, args.fit, args.output)
