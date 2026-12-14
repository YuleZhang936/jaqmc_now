# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare radial corrections to an isolated ionic change and a joint fit."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.defect import refine_defect
from scipy import linalg
from solve_ions import measure
from tail_fields import Model

WIDTH = 16
ROUNDS = 4
PENALTY = 0.25
BLOCKS = ("radial", "ion", "joint")
METHODS = ("parent", "radial", "joint", "ion16", "ion32", "ion48", "ion")


def increments(model: Model) -> list[np.ndarray]:
    """Return the three final corrections and all intermediate ionic increments."""
    z = model["z"]
    labels = model["labels"]
    problem = ReducedDefect(model["grams"], model["rhs"], model["baseline"])
    result = [np.zeros(problem.rhs.shape, dtype=complex)]
    for method in METHODS[1:]:
        block = "ion" if method.startswith("ion") else method
        indices = np.flatnonzero(labels == BLOCKS.index(block))
        size = method.removeprefix(block)
        if size:
            indices = indices[: int(size)]
        a = problem.solve(z, np.arange(len(z)), indices, PENALTY)
        aligned = np.zeros_like(result[0])
        aligned[indices] = a
        result.append(aligned)
    return result


def screen(grams: np.ndarray, center: float) -> np.ndarray:
    """Return independent columns normalized in the midpoint action metric."""
    s, t, k = grams
    metric = k - center * (t + t.T) + (center**2 + PENALTY**2) * s
    scale = np.sqrt(metric.diagonal())
    scale[scale == 0] = 1
    eig, vec = linalg.eigh(metric / scale / scale[:, None])
    keep = eig > 1e-8 * eig[-1]
    return vec[:, keep] / scale[:, None] / np.sqrt(eig[keep])


def propose(
    g: np.ndarray, c: np.ndarray, z: np.ndarray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return a cumulative correction block after an action rank screen."""
    n = len(c)
    basis = screen(g[:, n:, n:], z.real[grid].mean())
    trial = np.pad(basis, ((n, 0), (0, 0)))
    initial = np.pad(c, ((0, len(basis)), (0, 0)))
    steps = list(
        refine_defect(
            initial,
            trial,
            g[0],
            g[1],
            g[2],
            z,
            grid,
            penalty=PENALTY,
            rounds=ROUNDS,
            width=WIDTH,
        )
    )
    last = steps[-1]
    np.testing.assert_equal(last.directions.shape[1], WIDTH * ROUNDS)
    return (
        last.directions[n:],
        last.amplitudes,
        np.concatenate([step.indices for step in steps]),
        np.stack([step.gain_bound for step in steps]),
        basis.shape[1],
    )


def solve(tag: str, path: Path, output: Path) -> None:
    """Fit all candidate spaces on the pooled ordinary parent measurements."""
    start = perf_counter()
    with np.load(path) as d, np.load(DATA / f"{tag}_drive_read_test.npz") as old:
        for key in ("tag", "seed", "z", "digests"):
            np.testing.assert_equal(d[key], old[key])
        np.testing.assert_equal(d["tag"], tag)
        info = {k: d[k] for k in ("tag", "seed", "z", "digests", "threshold")}
        fit, c, z, labels = d["grams"], d["c"], d["z"], d["labels"]
        seconds = d["seconds"]
        previous = old["history"][:, 0, list(old["methods"]).index("trained"), :2].mean(
            0
        )
        previous /= old["mass"][:, 0, 1].mean()
    n = len(c)
    baseline = measure(fit[:, :n, :n], c, z)
    np.testing.assert_allclose(baseline, previous, rtol=1e-6, atol=1e-7)
    high = z.real >= info["threshold"]
    grid = np.flatnonzero(high & (np.arange(len(z)) % 2 == 0))
    candidates = []
    pivots = []
    bounds = []
    ranks = []
    expected = []
    for j, label in enumerate(BLOCKS):
        idx = np.flatnonzero(labels == j if j < 2 else labels >= 0)
        use = np.r_[0:n, n + idx]
        block, amp, p, b, rank = propose(fit[:, use[:, None], use], c, z, grid)
        raw = np.zeros((len(labels), block.shape[1]))
        raw[idx] = block
        candidates.append(raw)
        pivots.append(p)
        bounds.append(b)
        ranks.append(rank)
        expected.append(amp)
        print(tag, label, rank, perf_counter() - start, flush=True)
    directions = np.column_stack(candidates)
    np.testing.assert_allclose(fit[0, 0, n:] @ directions, 0, atol=1e-7)
    basis = linalg.block_diag(np.eye(n), directions)
    g = basis.T @ fit @ basis
    problem = ReducedDefect.from_grams(c, g, z)
    info.update(
        grams=problem.grams,
        rhs=problem.rhs,
        baseline=problem.baseline,
        labels=np.repeat(np.arange(len(BLOCKS)), WIDTH * ROUNDS),
    )
    changes = increments(info)
    for j, (label, a) in enumerate(zip(BLOCKS, expected, strict=True)):
        np.testing.assert_allclose(
            changes[METHODS.index(label)][info["labels"] == j], a, atol=1e-6, rtol=1e-5
        )
    metrics = np.stack([measure(g, np.vstack((c, delta)), z) for delta in changes])
    print(
        tag,
        "above",
        100 * (1 - metrics[:, 1] / baseline[1])[:, high].mean(1),
        flush=True,
    )
    np.savez_compressed(
        output,
        **info,
        methods=METHODS,
        ranks=ranks,
        directions=directions,
        pivots=pivots,
        bounds=bounds,
        metrics=metrics,
        measurement_seconds=seconds,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.tag, args.input, args.output)
