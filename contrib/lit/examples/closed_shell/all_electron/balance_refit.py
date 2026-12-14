# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refit shared directions on different draws before the independent validation."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import numpy as np
from audit import DATA
from balance_fields import field_rows, start_point
from balance_solve import METHODS, coefficients, reduced, statistics
from partition_solve import unpack


def refit(tag: str, folder: Path, cache: Path, fit: Path, output: Path) -> None:
    """Use stream 673 for amplitudes with directions from 701."""
    start = perf_counter()
    base, c, trial = start_point(tag, folder, 673)
    with np.load(fit) as d:
        for key in ("tag", "seed", "z", "threshold", "energy"):
            np.testing.assert_equal(d[key], base[key])
        np.testing.assert_equal(d["methods"], METHODS)
        np.testing.assert_equal(len(set(np.r_[base["digests"], d["digests"]])), 16)
        selection = dict(d)
    directions = selection["directions"]
    groups = field_rows(
        tag, folder, cache, base, trial, int(selection["degree"]), directions
    )
    gram = None
    for i, (rows, _, _) in enumerate(groups):
        moment = rows.T @ rows / 2
        gram = moment if gram is None else gram + moment
        gram.block_until_ready()
        print(tag, i, perf_counter() - start, flush=True)
    assert gram is not None
    g = unpack(np.asarray(gram))
    g /= g[0, 1, 1]
    model = reduced(c, base["z"], g, np.eye(directions.shape[1]))
    with np.load(DATA / f"{tag}_tail.npz") as tail:
        np.testing.assert_allclose(
            np.stack((model["norm"], model["baseline"])),
            tail["metrics"][-1],
            rtol=2e-6,
            atol=1e-7,
        )
    previous, lam = coefficients(selection)
    model.update(same=previous[-1], same_multiplier=lam[-1])
    updates, multipliers = coefficients(model)
    metrics = np.stack([statistics(model, a) for a in updates])
    above = base["z"].real >= base["threshold"]
    print(
        tag,
        "above",
        100 * (1 - metrics[:, 1, above] / model["baseline"][above]).mean(1),
        flush=True,
    )
    for key in (
        "tag",
        "seed",
        "energy",
        "threshold",
        "methods",
        "degree",
        "directions",
        "radial",
        "ridge",
    ):
        model[key] = selection[key]
    np.savez_compressed(
        output,
        allow_pickle=False,
        **model,
        digests=base["digests"],
        selection_digests=selection["digests"],
        metrics=metrics,
        multipliers=multipliers,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "fit", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        refit(args.tag, args.folder, args.cache, args.fit, args.output)
