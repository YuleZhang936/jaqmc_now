# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check how far unrestricted residual minimization can move the intensity."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from match_validate import direct_check
from partition_solve import paired
from scatter_validate import observations
from scipy import linalg
from solve_ions import measure
from tail_fields import Model, blocks, channels, parent
from tail_solve import BLOCKS, PENALTY, screen

VARIANTS = ("parent", "joint", "unpenalized64", "constrained", "free")


def relax(
    data: Model, model: Model, chosen: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return corrections and metrics for progressively less constrained fits."""
    c = data["c"][:, chosen]
    z = data["z"][chosen]
    grams = data["grams"]
    n = len(c)
    allowed = (data["z"].real >= data["threshold"]) & (
        np.arange(len(data["z"])) % 2 == 0
    )
    basis = screen(grams[:, n:, n:], data["z"].real[allowed].mean())
    np.testing.assert_equal(basis.shape[1], model["ranks"][BLOCKS.index("joint")])
    full = linalg.block_diag(np.eye(n), basis)
    g = full.T @ grams @ full
    problem = ReducedDefect.from_grams(c, g, z)
    a = g[0, 0, n:]
    free = np.empty_like(problem.rhs)
    constrained = np.empty_like(free)
    for i in range(len(z)):
        normal = problem.normal(z[i : i + 1], np.arange(len(a)), 0)[0]
        rhs = np.column_stack((problem.rhs[:, i], a))
        u, v = linalg.solve(normal, rhs, assume_a="pos").T
        free[:, i] = u
        constrained[:, i] = u - v * ((a @ u) / (a @ v))
    np.testing.assert_allclose(a @ constrained, 0, atol=1e-7)
    reduced = ReducedDefect(model["grams"], model["rhs"], model["baseline"])
    cols = np.flatnonzero(model["labels"] == BLOCKS.index("joint"))
    joint = model["directions"][:, cols]
    updates = np.stack(
        (
            np.zeros_like(basis @ free),
            joint @ reduced.solve(data["z"], chosen, cols, PENALTY),
            joint @ reduced.solve(data["z"], chosen, cols, 0),
            basis @ constrained,
            basis @ free,
        )
    )
    fit = np.stack([measure(grams, np.vstack((c, u)), z) for u in updates])
    np.testing.assert_allclose(
        fit[:2], model["metrics"][[0, 2]][:, :, chosen], rtol=2e-6
    )
    np.testing.assert_(np.all(np.diff(fit[:, 1], axis=0) <= 1e-7 * fit[0, 1]))
    return updates[1:], fit


def check(tag: str, folder: Path, cache: Path, source: Path, output: Path) -> None:
    """Validate all fits at two bound shifts and thirteen continuum shifts."""
    start = perf_counter()
    base, c = parent(tag, folder)
    np.testing.assert_equal(base["stream"], 701)
    with (
        np.load(source / f"{tag}_train.npz") as raw,
        np.load(source / f"{tag}_tail.npz") as fit,
        np.load(source / f"{tag}_tail_test.npz") as held,
    ):
        for key in ("tag", "seed", "z", "threshold"):
            for archive in (raw, fit, held):
                np.testing.assert_equal(archive[key], base[key])
        np.testing.assert_equal(raw["digests"], fit["digests"])
        np.testing.assert_equal(held["digests"], base["digests"])
        np.testing.assert_equal(len(set(np.r_[base["digests"], raw["digests"]])), 16)
        np.testing.assert_allclose(raw["c"], c, atol=1e-7)
        high = np.flatnonzero(raw["z"].real >= raw["threshold"])
        chosen = np.r_[held["low"], high[np.linspace(0, len(high) - 1, 13, dtype=int)]]
        delta, metrics = relax(dict(raw), dict(fit), chosen)
        expected = held["history"][:, :, [0, 2]][..., chosen]
    # Only the real and imaginary corrections at the probes are needed.
    columns = np.hstack(tuple(delta))
    projection = np.column_stack((columns.real, columns.imag))
    identity = np.eye(columns.shape[1])
    transform = np.vstack((identity, 1j * identity))
    small = np.hsplit(transform, len(delta))
    small.insert(0, np.zeros_like(small[0]))
    solutions = [jnp.asarray(np.vstack((c[:, chosen], a))) for a in small]
    z = jnp.asarray(base["z"][chosen])
    batch, _ = channels(tag, folder, source)
    results = []
    evaluate = jax.jit(observations)
    for i, (rows, angular, _) in enumerate(
        blocks(tag, folder, cache, base, batch, projection)
    ):
        grams = paired(rows, angular)
        values = []
        for gram in grams:
            n = len(solutions[0])
            g = jnp.stack((gram[:n, :n], gram[:n, n:], gram[n:, n:]))
            values.append(np.stack([evaluate(g, y, z) for y in solutions]))
        history = np.stack(values)
        np.testing.assert_allclose(history[:, :2], expected[i], rtol=2e-6, atol=1e-6)
        if i == 0:
            direct_check(rows, angular, solutions, z, history)
        results.append(history)
    np.savez_compressed(
        output,
        tag=tag,
        seed=base["seed"],
        digests=base["digests"],
        chosen=chosen,
        methods=VARIANTS,
        fit=metrics,
        delta=delta,
        history=results,
        seconds=perf_counter() - start,
    )
    print(tag, "relaxed", perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "source", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        check(args.tag, args.folder, args.cache, args.source, args.output)
