# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent grid, exterior and stability checks for a new residual ion."""

import argparse
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from match_validate import direct_check, evaluate
from partition_solve import paired
from tail_fields import Model, blocks, channels, parent
from tail_solve import METHODS, increments

REGIONS = ("inner", "middle", "outer")


def validate(tag: str, folder: Path, cache: Path, source: Path, output: Path) -> None:
    """Measure each frozen iterate on previously unused neutral draws."""
    start = perf_counter()
    base, c = parent(tag, folder)
    np.testing.assert_equal(base["stream"], 701)
    with np.load(source / f"{tag}_tail.npz") as fit:
        for key in ("seed", "tag", "z", "threshold"):
            np.testing.assert_equal(fit[key], base[key])
        np.testing.assert_equal(fit["methods"], METHODS)
        np.testing.assert_equal(len(set(np.r_[base["digests"], fit["digests"]])), 16)
        updates = increments(dict(fit))
        trial = fit["directions"]
    batch, labels = channels(tag, folder, source)
    np.testing.assert_equal(len(labels), len(trial))
    groups = blocks(tag, folder, cache, base, batch, trial)
    measure_grid(base, c, updates, groups, METHODS, start, output)


def measure_grid(
    base: Model,
    c: np.ndarray,
    updates: list[np.ndarray],
    groups: Iterator[tuple[jax.Array, jax.Array, np.ndarray]],
    methods: tuple[str, ...],
    start: float,
    output: Path,
) -> None:
    """Measure full, regional and cross-frequency errors on angular pairs."""
    tag = str(base["tag"])
    z = jnp.asarray(base["z"])
    high = base["z"].real >= base["threshold"]
    low = np.argmin(abs(base["z"].real[:, None] - base["energy"]), axis=0)
    solutions = [jnp.asarray(np.vstack((c, a))) for a in updates]
    histories = []
    masses = []
    changes = []
    regions = []
    checks = []
    for i, (rows, angular, far) in enumerate(groups):
        full = paired(rows, angular)
        masses.append(np.asarray(full[:, :2, :2].diagonal(axis1=1, axis2=2)))
        obs, err = zip(
            *(evaluate(g, y, z) for g in full for y in solutions), strict=True
        )
        result = np.stack(obs).reshape(2, len(methods), 4, -1)
        histories.append(result)
        checks.append(np.stack(err[-len(methods) :]))
        if i == 0:
            direct_check(rows, angular, solutions, z, result)
        # Evaluate displacements directly to avoid subtracting nearly equal norms.
        s = full[1, len(c) : len(solutions[0]), len(c) : len(solutions[0])]
        delta = jnp.asarray(updates[-1])
        changes.append(np.asarray((delta.conj() * (s @ delta)).sum(0).real))
        areas = []
        for mask in (far <= 10, (far > 10) & (far <= 50), far > 50):
            masked = rows * jnp.asarray(mask)[:, None]
            products = paired(masked, angular)
            values = np.stack(
                [evaluate(g, y, z)[0][:2] for g in products for y in solutions]
            )
            areas.append(values.reshape(2, len(methods), 2, -1))
        regional = np.stack(areas)
        np.testing.assert_allclose(
            regional.sum(0), result[:, :, :2], rtol=3e-6, atol=1e-6
        )
        regions.append(
            np.concatenate(
                (
                    regional[..., low],
                    regional[..., high].mean(-1, keepdims=True),
                    regional.mean(-1, keepdims=True),
                ),
                axis=-1,
            )
        )
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=base["seed"],
        z=base["z"],
        threshold=base["threshold"],
        digests=base["digests"],
        methods=methods,
        history=histories,
        mass=masses,
        low=low,
        delta=changes,
        regions=REGIONS,
        splits=regions,
        closure=checks,
        cache_s=base["seconds"],
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "source", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(args.tag, args.folder, args.cache, args.source, args.output)
