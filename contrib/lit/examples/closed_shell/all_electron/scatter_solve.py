# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare learned ionic increments with open-channel and constrained fits."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect, constrained_response
from jaqmc_contrib_lit.defect import refine_defect
from scatter_grams import frozen
from scipy import linalg
from solve_ions import measure

BLOCKS = ("old", "change", "combined", "all")
METHODS = (
    "parent",
    "old",
    "change",
    "combined",
    "damped",
    "free",
    "orthogonal",
    "split",
)
PENALTY = 0.05


def coefficients(model: dict[str, Any]) -> np.ndarray:
    """Return the nested corrections, including two response constraints."""
    z = model["z"]
    grid = np.arange(len(z))
    fit = ReducedDefect(*[model[key] for key in ("grams", "rhs", "baseline")])
    updates = np.zeros((len(METHODS), len(fit.rhs), len(z)), complex)
    for i, key in enumerate(METHODS[1:], 1):
        group = BLOCKS.index(key) if key in BLOCKS else BLOCKS.index("all")
        cols = np.flatnonzero(model["labels"] == group)
        if key in ("orthogonal", "split"):
            cross = model["overlaps"]
            if key == "orthogonal":
                cross = cross.mean(0, keepdims=True)
            a = constrained_response(fit, z, cols, PENALTY, cross)
            np.testing.assert_allclose((cross[:, cols].conj() * a).sum(1), 0, atol=1e-7)
        else:
            a = fit.solve(z, grid, cols, 0.5 if key == "damped" else PENALTY)
        updates[i, cols] = a
    return updates


def select(
    z: np.ndarray, threshold: float, metrics: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return worst-pool gains and model index using only tuning even indices."""
    norm, defect = metrics[:, :, 0], metrics[:, :, 1]
    gain = 1 - (defect / defect[:, :1]) * np.maximum(1, norm[:, :1] / norm)
    even = np.arange(len(z)) % 2 == 0
    above = even & (z.real >= threshold)
    scores = np.stack((gain[:, :, even].mean(2), gain[:, :, above].mean(2)), axis=2)
    # Require a positive mean gain on both bands of both tuning groups.
    worst = scores[1:].min(axis=(0, 2))
    return scores, int(worst.argmax())


def solve(tag: str, folder: Path, output: Path) -> None:
    """Fit shared increments and select a penalty and constraint on separate data."""
    start = perf_counter()
    z, c, _, _, seed, zero = frozen(tag)
    n = len(c)
    with (
        np.load(DATA / f"{tag}.npz") as d,
        np.load(DATA / f"{tag}_resonant.npz") as parent,
        np.load(DATA / f"{tag}_resonant_test.npz") as held,
    ):
        threshold = float(d["ion_threshold"])
        expected = np.vstack((held["digests"], parent["digests"][1]))
    samples = []
    digests = []
    for stream in (541, 521):
        for pool in range(2):
            with np.load(folder / f"{stream}_{pool}.npz") as d:
                for key, value in (
                    ("seed", seed),
                    ("zero", zero),
                    ("tag", tag),
                    ("z", z),
                    ("base", n),
                ):
                    np.testing.assert_equal(d[key], value)
                digests.extend(d["digests"])
                grams = d["moments"]
                samples.append(grams / grams[0, 1, 1])
                widths = d["widths"]
                seconds = float(d["seconds"])
                ion = d["choice"]
    np.testing.assert_equal(digests, expected.ravel())
    fit = (samples[0] + samples[1]) / 2
    names = np.repeat(np.arange(len(widths)) % 3, widths)
    initial = np.pad(c, ((0, len(names)), (0, 0)))
    selection = np.flatnonzero((np.arange(len(z)) % 2 == 0) & (z.real >= threshold))
    center = z[selection].real.mean()
    proposals = []
    pivots: list[int] = []
    labels = []
    reference = []
    bounds = []
    ranks = []
    for j, key in enumerate(BLOCKS):
        index = np.flatnonzero(
            names == j if j < 2 else (names < 2 if j == 2 else names >= 0)
        )
        idx = np.r_[0:n, n + index]
        g = fit[:, idx][:, :, idx]
        s, t, k = g[:, n:, n:]
        gram = k - center * (t + t.T) + (center**2 + PENALTY**2) * s
        scale = np.sqrt(gram.diagonal())
        scale[scale == 0] = 1
        eig, rot = linalg.eigh(gram / scale[:, None] / scale)
        keep = eig > 1e-8 * eig[-1]
        trial = np.pad(
            (rot[:, keep] / scale[:, None]) / np.sqrt(eig[keep]), ((n, 0), (0, 0))
        )
        history = list(
            refine_defect(
                initial[idx],
                trial,
                g[0],
                g[1],
                g[2],
                z,
                selection,
                penalty=PENALTY,
                rounds=3,
                width=12,
            )
        )
        bounds.append(np.stack([item.gain_bound for item in history]))
        ranks.append(int(keep.sum()))
        last = history[-1]
        width = last.directions.shape[1]
        block = np.zeros((len(names), width))
        block[index] = last.directions[n:]
        proposals.append(block)
        labels.extend([j] * width)
        pivots.extend(np.concatenate([item.indices for item in history]))
        reference.append(last.amplitudes)
        print(tag, key, len(index), width, perf_counter() - start, flush=True)
    directions = np.column_stack(proposals)
    np.testing.assert_allclose(fit[0, 0, n:] @ directions, 0, atol=1e-7)
    basis = linalg.block_diag(np.eye(n), directions)
    reduced = basis.T @ fit @ basis
    quad = ReducedDefect.from_grams(c, reduced, z)
    model: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        zero=zero,
        z=z,
        threshold=threshold,
        labels=np.array(labels),
        digests=digests,
        methods=METHODS,
        ion=ion,
        pivots=pivots,
        directions=directions,
        base=n,
        grams=quad.grams,
        rhs=quad.rhs,
        baseline=quad.baseline,
        overlaps=np.stack([directions.T @ s[0, n:, :n] @ c for s in samples[:2]]),
        measurement_seconds=seconds,
        bounds=np.stack(bounds),
        ranks=ranks,
    )
    changes = coefficients(model)
    for i, a in enumerate(reference):
        name = BLOCKS[i] if i < 3 else "free"
        np.testing.assert_allclose(
            changes[METHODS.index(name), model["labels"] == i], a, atol=1e-6, rtol=1e-5
        )
    results = []
    pools = (reduced, *(basis.T @ a @ basis for a in samples[2:]))
    for g in pools:
        results.append(
            np.stack([measure(g, np.vstack((c, delta)), z) for delta in changes])
        )
    metrics = np.stack(results)
    trace = []
    for j in range(len(BLOCKS)):
        indices = np.flatnonzero(model["labels"] == j)
        steps = []
        for count in range(12, len(indices) + 1, 12):
            cols = indices[:count]
            a = quad.solve(z, np.arange(len(z)), cols, PENALTY)
            sub = np.r_[0:n, n + cols]
            steps.append(
                [measure(g[:, sub][:, :, sub], np.vstack((c, a)), z)[1] for g in pools]
            )
        trace.append(steps)
    scores, choice = select(z, threshold, metrics)
    print(tag, METHODS[choice], scores, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        **model,
        metrics=metrics,
        trace=np.array(trace),
        scores=scores,
        choice=choice,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.tag, args.input, args.output)
