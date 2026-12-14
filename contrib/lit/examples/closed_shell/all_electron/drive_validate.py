# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check each low-spectrum update and locate the residual on fresh angular pairs."""

import argparse
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from drive_grams import evaluator
from drive_solve import METHODS, PENALTY, ROUNDS, WIDTH, Model, realize
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from match_validate import direct_check, evaluate
from partition_solve import paired
from solve_ions import measure

REGIONS = ("contact", "other_inner", "middle", "outer")


def reconstruct(
    tag: str, model: Model, c: np.ndarray
) -> tuple[list[np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Return combined coefficients for all alternatives and fitted poles."""
    z = model["z"]
    n = len(c)
    methods: dict[str, np.ndarray] = {}
    poles = {}
    vectors = {}
    for label in ("initial", "trained"):
        gram = model[label + "_grams"]
        sol, modes = realize(tag, c, z, gram)
        for result, reference in zip(sol, model[label + "_metrics"], strict=True):
            np.testing.assert_allclose(
                measure(gram, result, z), reference, atol=1e-7, rtol=1e-7
            )
        for key, a in zip(
            ("prior", "coupled" if label == "trained" else "untrained_joint"),
            modes,
            strict=True,
        ):
            poles[key] = np.stack((a.energy, a.dipoles[:, 0]))
            trial = a.vectors[:, :2]
            zeros = np.zeros_like(trial[n:])
            vectors[key] = (
                np.vstack((trial, zeros))
                if label == "initial"
                else np.vstack((trial[:n], zeros, trial[n:]))
            )
        # All solutions use the parent followed by the initial and trained blocks.
        block = len(gram[0]) - n
        for name, x in zip(
            (
                "parent",
                label,
                "prior",
                "coupled" if label == "trained" else "untrained_joint",
            ),
            sol,
            strict=True,
        ):
            other = np.zeros_like(x[n:])
            aligned = (
                np.vstack((x, other))
                if label == "initial"
                else np.vstack((x[:n], other, x[n:]))
            )
            if name in methods:
                np.testing.assert_allclose(aligned, methods[name], atol=1e-7)
            methods[name] = aligned
        np.testing.assert_equal(block, model[label + "_directions"].shape[1])
    original = np.eye(len(methods["parent"]), 4)[:, 2:]
    low = np.column_stack((original, *(vectors[key] for key in METHODS[3:])))
    return [methods[name] for name in METHODS], poles, low


def nested(model: Model, c: np.ndarray, solutions: list[np.ndarray]) -> list[jax.Array]:
    """Return intermediate direct fits without using any validation fields."""
    z = model["z"]
    path = []
    for i, key in enumerate(("initial", "trained")):
        problem = ReducedDefect.from_grams(c, model[key + "_grams"], z)
        size = len(problem.rhs)
        np.testing.assert_equal(size, WIDTH * ROUNDS + 1)
        for j in range(1, ROUNDS + 1):
            cols = np.r_[0 : j * WIDTH, size - 1]
            value = solutions[0].copy()
            value[len(c) + i * size + cols] = problem.solve(
                z, np.arange(len(z)), cols, PENALTY
            )
            if j < ROUNDS:
                path.append(jnp.asarray(value))
            else:
                np.testing.assert_allclose(value, solutions[i + 1], atol=1e-7)
    return path


def regions(x: np.ndarray, atoms: np.ndarray, charges: np.ndarray) -> np.ndarray:
    """Return a disjoint radial partition with near-contact rows separated."""
    center = np.average(atoms, axis=0, weights=charges)
    far = np.linalg.norm(x - center, axis=2).max(1)
    i, j = np.triu_indices(x.shape[1], 1)
    pair = np.linalg.norm(x[:, i] - x[:, j], axis=-1).min(1)
    near = np.linalg.norm(x[:, :, None] - atoms, axis=-1).min((1, 2))
    return np.select(
        (far > 50, far > 10, (pair < 0.1) | (near < 0.05)), (3, 2, 0), default=1
    )


def blocks(
    folder: Path, model: Model, digests: np.ndarray, stream: int
) -> Iterator[tuple[jax.Array, jax.Array, np.ndarray]]:
    """Yield the compressed fields, angular weights and regions on each sample."""
    layers = [
        (
            evaluator(folder, model[key + "_weights"]),
            jnp.asarray(model[key + "_directions"]),
        )
        for key in ("initial", "trained")
    ]
    for i, digest in enumerate(digests):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(digest, d["digest"])
            np.testing.assert_equal(d["stream"], stream)
            x = d["x"]
            area = regions(x, d["atoms"], d["charges"])
            v, w = [jnp.asarray(d["v"])], [jnp.asarray(d["w"])]
            angular = jnp.asarray(d["angular"])
            weight = jnp.asarray(d["weight"][:, None])
        for batch, trial in layers:
            values = []
            actions = []
            for j in range(0, len(x), 1024):
                u, h = batch(jnp.asarray(x[j : j + 1024]))
                values.append(u @ trial)
                actions.append(h @ trial)
            v.append(weight * jnp.concatenate(values))
            w.append(weight * jnp.concatenate(actions))
        rows = jnp.column_stack((*v, *w))
        yield rows, angular, area


def validate(
    tag: str, folder: Path, fit: Path, output: Path, readout: Path | None = None
) -> None:
    """Measure the complete solution with no exterior approximation on the test rows."""
    start = perf_counter()
    with (
        np.load(fit) as archive,
        np.load(folder / "parent.npz") as data,
        np.load(DATA / f"{tag}_match.npz") as old,
        np.load(DATA / f"{tag}_scatter_test.npz") as prior,
    ):
        model = dict(archive)
        if readout:
            with np.load(readout) as refit:
                np.testing.assert_equal(refit["tag"], tag)
                np.testing.assert_equal(refit["readout_digests"], prior["digests"])
                model.update(dict(refit))
        for key in ("tag", "seed", "z", "energy", "dipole", "threshold"):
            np.testing.assert_equal(model[key], data[key])
        np.testing.assert_equal(data["tag"], tag)
        np.testing.assert_equal(data["stream"], 673)
        np.testing.assert_equal(model["methods"], METHODS)
        digests = data["digests"]
        np.testing.assert_equal(
            len(
                set(np.r_[digests, model["digests"], old["digests"], prior["digests"]])
            ),
            40,
        )
        z = jnp.asarray(data["z"])
        above = data["z"].real >= data["threshold"]
        low = np.argmin(abs(data["z"].real[:, None] - data["energy"]), axis=0)
        seed = data["seed"]
        coeff, poles, low_modes = reconstruct(tag, model, data["c"])
        path = nested(model, data["c"], coeff)
        cache_s = float(data["seconds"])
    solutions = [jnp.asarray(a) for a in coeff]
    histories = []
    intermediate = []
    errors = []
    splits = []
    masses = []
    moments = []
    for i, (rows, angular, area) in enumerate(blocks(folder, model, digests, 673)):
        products = paired(rows, angular)
        u, h = (item @ low_modes for item in jnp.hsplit(rows, 2))
        moments.append(
            np.stack(((u * u).sum(0), (u * h).sum(0), (h * h).sum(0), rows[:, 0] @ u))
            / 2
        )
        masses.append(np.asarray(products[:, :2, :2].diagonal(axis1=1, axis2=2)))
        obs, err = zip(
            *(evaluate(g, c, z) for g in products for c in solutions), strict=True
        )
        group = np.stack(obs).reshape(2, len(METHODS), 4, -1)
        if i == 0:
            direct_check(rows, angular, solutions, z, group)
        histories.append(group)
        intermediate.append(
            np.stack([evaluate(g, c, z)[0][1] for g in products for c in path]).reshape(
                2, 2, ROUNDS - 1, len(z)
            )
        )
        errors.append(np.stack(err[len(METHODS) :]))
        totals = []
        for region in range(len(REGIONS)):
            masked = rows * jnp.asarray(area == region)[:, None]
            gram = masked.T @ masked / 2
            totals.append(np.stack([evaluate(gram, c, z)[0][1] for c in solutions]))
        sq = np.stack(totals)
        np.testing.assert_allclose(sq.sum(0), group[0, :, 1], rtol=1e-6, atol=1e-6)
        splits.append(
            np.concatenate(
                (
                    sq[:, :, low],
                    sq[:, :, above].mean(2, keepdims=True),
                    sq.mean(2, keepdims=True),
                ),
                axis=2,
            )
        )
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        z=np.asarray(z),
        digests=digests,
        methods=METHODS,
        history=histories,
        intermediate=intermediate,
        closure=errors,
        mass=masses,
        regions=REGIONS,
        splits=splits,
        moments=moments,
        cache_s=cache_s,
        low=low,
        prior=poles["prior"],
        coupled=poles["coupled"],
        untrained_joint=poles["untrained_joint"],
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("input", "fit", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--readout", type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(args.tag, args.input, args.fit, args.output, args.readout)
