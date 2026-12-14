# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure optical and residual checks on fresh angular pairs."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from balance_fields import field_rows, start_point
from balance_solve import METHODS, coefficients
from tail_validate import measure_grid


def validate(tag: str, folder: Path, cache: Path, fit: Path, output: Path) -> None:
    """Measure the frozen solutions after checking all sample identities."""
    start = perf_counter()
    base, c, trial = start_point(tag, folder, 727)
    with np.load(fit) as d:
        for key in ("tag", "seed", "z", "threshold", "energy"):
            np.testing.assert_equal(d[key], base[key])
        np.testing.assert_equal(d["methods"], METHODS)
        np.testing.assert_equal(len(set(np.r_[d["digests"], base["digests"]])), 16)
        updates, multipliers = coefficients(dict(d))
        np.testing.assert_allclose(multipliers, d["multipliers"], rtol=1e-5, atol=1e-9)
        groups = field_rows(
            tag, folder, cache, base, trial, int(d["degree"]), d["directions"]
        )
    measure_grid(base, c, updates, groups, METHODS, start, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "fit", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(args.tag, args.folder, args.cache, args.fit, args.output)
