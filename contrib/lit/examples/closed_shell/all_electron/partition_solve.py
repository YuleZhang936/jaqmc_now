# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Enrich an existing NQS response by held-out reduction of its full defect."""

import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import (
    ReducedDefect,
    propose_block,
    response_checks,
    select_channels,
)
from jaqmc_contrib_lit.radial_channels import channel_waves
from mode_moments import RADII
from partition_fields import previous
from scipy import linalg
from solve_ions import measure

PENALTY = 0.5
WIDTH = 8
ROUNDS = 6

type Sample = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]


def channels(
    molecular: bool,
    radius: float,
) -> tuple[
    list[str],
    np.ndarray,
    Callable[[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
]:
    """Return group names, their raw widths and the batched radial evaluator."""
    grid = [
        (0.0, 12.0, 18),
        (6.0, 52.0, 24),
        (22.0, 185.0, 44),
        (86.0, 1.5 * radius, 128),
    ]
    maximum = 5 if molecular else 1
    degree = maximum + 1 if molecular else 1
    names = []
    widths = []
    for j, (_, _, count) in enumerate(grid):
        for label in ("open", "scalar1", "scalar2", "polar"):
            names.append(f"{j}_{label}")
            widths.append((4 if label == "polar" else degree) * count)

    def evaluate(
        r: jax.Array, q: jax.Array, b: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        values = []
        actions = []
        for gate, cutoff, count in grid:
            v, w = channel_waves(
                r,
                q,
                b,
                jnp.arange(1, count + 1) * jnp.pi / cutoff,
                gate=gate,
                cutoff=cutoff,
                maximum=maximum,
                scalars=3,
            )
            values.append(v.ravel())
            actions.append(w.ravel())
        return jnp.concatenate(values), jnp.concatenate(actions)

    return names, np.array(widths), jax.jit(jax.vmap(evaluate))


def load(pairs: Path, cache: Path, stream: int, i: int, expected: str) -> Sample:
    """Return matched signed fields, actions, coordinates and angular weights."""
    with (
        np.load(pairs / f"{i}.npz") as d,
        np.load(cache / f"{stream}_{i}.npz") as extra,
    ):
        np.testing.assert_equal(d["stream"], stream)
        np.testing.assert_equal(d["index"], i)
        np.testing.assert_equal(d["digest"], expected)
        np.testing.assert_equal(extra["digest"], expected)
        center = np.average(d["atoms"], axis=0, weights=d["charges"])
        r = d["x"] - center
        v, w = d["v"], d["w"]
        order = np.r_[1, 0, 2 : v.shape[1]]
        return (
            r,
            extra["q"],
            extra["b"],
            np.column_stack((v[:, order], extra["v"])),
            np.column_stack((w[:, order], extra["w"])),
            d["angular"],
        )


def unpack(gram: np.ndarray) -> np.ndarray:
    """Return the three one-sided moments from a joint Gram."""
    n = len(gram) // 2
    return np.stack((gram[:n, :n], gram[:n, n:], gram[n:, n:]))


@jax.jit
def paired(rows: jax.Array, weights: jax.Array) -> jax.Array:
    """Return ordinary and angularly projected Gram matrices on the same pairs."""
    a, b = jnp.split(rows, 2)
    cross = (a.T * weights) @ b
    return jnp.stack((rows.T @ rows, cross + cross.T)) / 2


@jax.jit
def metrics(grams: jax.Array, c: jax.Array, z: jax.Array) -> jax.Array:
    """Return squared norm, squared defect and optical estimate in each region."""
    s, t, k = grams
    target = (c * z).at[0].add(1)
    norm = (c.conj() * (s @ c)).sum(0).real
    defect = (
        (c.conj() * (k @ c) + target.conj() * (s @ target - 2 * (t @ c))).sum(0).real
    )
    return jnp.stack((norm, defect, (s[0] @ c).imag / z.imag))


@jax.jit(donate_argnums=(0,))
def accumulate(total: jax.Array, rows: jax.Array) -> jax.Array:
    """Return the accumulated unprojected Gram, reusing the input buffer."""
    return total + rows.T @ rows


type Rows = Callable[[Sample, np.ndarray | None], jax.Array]


def fit_blocks(
    tag: str,
    rows: Rows,
    dev: Path,
    cache: Path,
    c: np.ndarray,
    z: np.ndarray,
    hashes: np.ndarray,
    base: np.ndarray,
    names: list[str],
    widths: np.ndarray,
    start: float,
) -> tuple[list[ReducedDefect], np.ndarray, list[str], list[int], list[int]]:
    """Return fitted and tuning quadratics, directions, labels and pivot grid."""
    n = len(c)
    even = np.arange(0, len(z), 2)
    # The first four unprojected Grams are positive semidefinite. Angular
    # cross-products can be indefinite, so use them only for selection and tests.
    raw = None
    for i in range(4):
        sample = load(dev, cache, 467, i, hashes[i])
        # Accumulate small row batches. A single LiH group would have
        # 65,536 x 10,182 doubled columns before the dense product.
        size = 2 * (n + int(widths.sum()))
        total = jnp.zeros((size, size), dtype=jnp.float64)
        r, q, b, v, w, weights = sample
        for j in range(0, len(v), 4096):
            sl = slice(j, j + 4096)
            a = rows((r[sl], q[sl], b[sl], v[sl], w[sl], weights), None)
            total = accumulate(total, a).block_until_ready()
        gram = np.asarray(total / 2)
        del total, a
        g = unpack(gram)
        del gram
        np.testing.assert_allclose(
            measure(g[:, :n, :n], c, z), base[i, 0], rtol=2e-6, atol=1e-6
        )
        if raw is None:
            raw = g
        else:
            raw += g
        del g
        print(tag, "fit", i, perf_counter() - start, flush=True)
    assert raw is not None
    raw /= 4
    proposals = []
    pivots: list[int] = []
    labels = []
    offset = n
    eligible: list[str] = []
    for name, size in zip(names, widths, strict=True):
        idx = np.r_[:n, offset : offset + size]
        block, indices = propose_block(
            c,
            raw[:, idx[:, None], idx],
            z,
            even,
            penalty=PENALTY,
            width=WIDTH,
        )
        offset += size
        proposals.append(block)
        pivots.extend(indices)
        if len(indices):
            labels.extend([len(eligible)] * len(indices))
            eligible.append(name)
    directions = linalg.block_diag(*proposals)
    np.testing.assert_equal(offset, len(raw[0]))
    np.testing.assert_allclose(raw[0, 0, n:] @ directions, 0, atol=1e-7)
    transform = linalg.block_diag(np.eye(n), directions)
    train = transform.T @ raw @ transform
    del raw
    reduced = [ReducedDefect.from_grams(c, train, z)]
    tuning = []
    for i in range(4, 8):
        sample = load(dev, cache, 467, i, hashes[i])
        a = rows(sample, directions)
        g = np.stack(
            [unpack(x) for x in np.asarray(paired(a, jnp.asarray(sample[-1])))]
        )
        for p in (0, 1):
            np.testing.assert_allclose(
                measure(g[p, :, :n, :n], c, z), base[i, p], rtol=2e-6, atol=1e-6
            )
        tuning.append(g)
    reduced.extend(ReducedDefect.from_grams(c, g, z) for g in np.mean(tuning, axis=0))
    del tuning
    print(tag, "tuned inputs", perf_counter() - start, flush=True)
    return reduced, directions, eligible, labels, pivots


def validate(
    tag: str,
    rows: Rows,
    test: Path,
    cache: Path,
    fresh: list[str],
    directions: np.ndarray,
    solutions: list[np.ndarray],
    z: np.ndarray,
    start: float,
) -> dict[str, Any]:
    """Return independent spectra, spatial moments and consistency checks."""
    lag = round(z[0].imag / (z[1].real - z[0].real))
    np.testing.assert_allclose(z[lag:] - z[:-lag], z[:-lag].imag)
    check = np.empty((8, 2, 2, 2, len(z) - lag), dtype=complex)
    stationary = np.empty((8, 2, 2, len(z)))
    regions = np.empty((8, 2, 2, len(RADII) + 1, 3, len(z)))
    mass = np.empty((8, 2))
    ground = np.empty(8)
    history = np.empty((8, len(solutions), 2, 3, len(z)))
    for i in range(8):
        sample = load(test, cache, 521, i, fresh[i])
        x, weights = sample[0], sample[-1]
        a = rows(sample, directions)
        bins = np.searchsorted(RADII, np.linalg.norm(x[: len(weights)], axis=2).max(1))
        parts = []
        for j in range(len(RADII) + 1):
            keep = jnp.asarray(np.tile(bins == j, 2))
            both = paired(a * keep[:, None], jnp.asarray(weights))
            parts.append(np.stack([unpack(g) for g in np.asarray(both)]))
        for p in (0, 1):
            total = np.sum(parts, axis=0)[p]
            mass[i, p] = total[0, 0, 0]
            if p == 0:
                ground[i] = total[0, 1, 1]
            for h, solution in enumerate(solutions):
                history[i, h, p] = np.asarray(metrics(total, solution, z))
            for h, solution in enumerate((solutions[0], solutions[-1])):
                stationary[i, h, p], check[i, h, p, 0], check[i, h, p, 1] = (
                    response_checks(total, solution, z, lag)
                )
                for j, part in enumerate(parts):
                    regions[i, h, p, j] = np.asarray(metrics(part[p], solution, z))
        print(tag, "test", i, perf_counter() - start, flush=True)
    np.testing.assert_allclose(
        regions.sum(3), history[:, [0, -1]], rtol=1e-6, atol=1e-6
    )
    return dict(
        regions=regions,
        history=history,
        mass=mass,
        ground=ground,
        lag=lag,
        check=check,
        stationary=stationary,
    )


def solve(tag: str, dev: Path, test: Path, cache: Path, output: Path) -> None:
    """Fit on four scrambles, choose groups on four, then test eight new pairs."""
    start = perf_counter()
    z, c, _, _, seed, zero = previous(tag)
    n = len(c)
    even = np.arange(0, len(z), 2)
    with np.load(DATA / f"{tag}.npz") as data, np.load(dev / "0.npz") as sample:
        names, widths, evaluate = channels(
            len(sample["atoms"]) > 1, float(data["ion_radius"])
        )
    with np.load(DATA / f"{tag}_combined.npz") as old:
        hashes = old["digests"]
        base = old["regions"].sum(2)
    fresh = []
    for i in range(8):
        with np.load(test / f"{i}.npz") as data:
            fresh.append(str(data["digest"]))
    np.testing.assert_equal(len(set([*hashes, *fresh])), 16)

    @jax.jit
    def combine(u: jax.Array, a: jax.Array, v: jax.Array, w: jax.Array) -> jax.Array:
        return jnp.column_stack((v, u, w, a))

    def rows(sample: Sample, directions: np.ndarray | None) -> jax.Array:
        r, q, b, v, w, _ = sample
        blocks = []
        step = 4096
        d = None if directions is None else jnp.asarray(directions)
        for j in range(0, len(v), step):
            sl = slice(j, j + step)
            u, a = evaluate(jnp.asarray(r[sl]), jnp.asarray(q[sl]), jnp.asarray(b[sl]))
            if d is not None:
                u, a = u @ d, a @ d
            blocks.append(combine(u, a, jnp.asarray(v[sl]), jnp.asarray(w[sl])))
        return jnp.vstack(blocks)

    reduced, directions, eligible, labels, pivots = fit_blocks(
        tag,
        rows,
        dev,
        cache,
        c,
        z,
        hashes,
        base,
        names,
        widths,
        start,
    )
    label_array = np.asarray(labels, dtype=int)
    steps = list(
        select_channels(
            reduced[0],
            reduced[1:],
            z,
            even,
            label_array,
            penalty=PENALTY,
            rounds=ROUNDS,
        )
    )
    for step in steps:
        print(tag, eligible[step.group], step.gains[step.group], flush=True)
    cols = steps[-1].columns if steps else np.empty(0, int)
    solutions = [np.pad(c, ((0, len(cols)), (0, 0)))]
    for step in steps:
        ans = solutions[0].copy()
        ans[n : n + len(step.columns)] = step.amplitudes
        solutions.append(ans)
    report: dict[str, Any] = dict(
        tag=tag,
        z=z,
        seed=seed,
        zero=zero,
        dev=hashes,
        digests=fresh,
        names=names,
        widths=widths,
        eligible=eligible,
        labels=label_array,
        directions=directions,
        pivots=np.array(pivots, dtype=int),
        chosen=np.array([step.group for step in steps], dtype=int),
        gains=np.asarray([step.gains for step in steps]),
        amplitudes=solutions[-1][n:],
        penalty=PENALTY,
        rounds=ROUNDS,
        width=WIDTH,
        grams=np.stack([item.grams for item in reduced]),
        rhs=np.stack([item.rhs for item in reduced]),
        baseline=np.stack([item.baseline for item in reduced]),
    )
    report["fit_seconds"] = perf_counter() - start
    held = validate(
        tag, rows, test, cache, fresh, directions[:, cols], solutions, z, start
    )
    with np.load(cache / "521_7.npz") as d:
        report["field_seconds"] = float(d["seconds"])
    with np.load(test / "7.npz") as d:
        report["pair_seconds"] = float(d["seconds"])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **held,
        seconds=perf_counter() - start,
        **report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for name in ("dev", "test", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        solve(args.tag, args.dev, args.test, args.cache, args.output)
