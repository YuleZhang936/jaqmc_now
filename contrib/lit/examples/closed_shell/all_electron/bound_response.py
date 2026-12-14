# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test whether a fixed norm and dipole allow bound-state residual corrections."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from balance_fields import field_rows, start_point
from balance_solve import PENALTY, ROUNDS, WIDTH, amplitudes, statistics
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.optical import optical_correction
from match_validate import direct_check, evaluate
from partition_solve import paired
from scipy import linalg
from tail_fields import Model

METHODS = ("parent", "balanced", "dipole", "fixed13", "fixed25", "fixed37", "fixed49")


def below(fit: Model) -> Model:
    """Return the joint basis and all frequencies below the computed threshold."""
    n = 1 + ROUNDS * WIDTH
    band = fit["z"].real < fit["threshold"]
    model = {key: fit[key][band] for key in ("z", "norm", "baseline", "optical")}
    model["grams"] = fit["grams"][:, -n:, -n:]
    model["source"] = fit["source"][-n:]
    model["directions"] = fit["directions"][:, -n:]
    for key in ("cross", "rhs"):
        model[key] = fit[key][-n:, band]
    return model


def constrained(model: Model) -> list[np.ndarray]:
    """Return updates preserving the source by a null space and norm by a sphere."""
    z, rhs = model["z"], model["rhs"]
    balanced, _ = amplitudes(model, len(rhs), PENALTY, "paired")
    updates = [np.zeros_like(rhs), balanced]
    for name in METHODS[2:]:
        n = len(rhs) if name == "dipole" else int(name.removeprefix("fixed"))
        v = linalg.null_space(model["source"][None, :n])
        cols = np.arange(v.shape[1])
        q = np.pad(v, ((0, len(rhs) - n), (0, 0)))
        problem = ReducedDefect(q.T @ model["grams"] @ q, q.T @ rhs, model["baseline"])
        if name == "dipole":
            a = problem.solve(z, np.arange(len(z)), cols, PENALTY)
        else:
            a, lam = optical_correction(
                problem,
                z,
                q.T @ model["cross"],
                np.zeros(len(cols)),
                np.zeros(len(z)),
                penalty=PENALTY,
            )
            h = problem.normal(z, cols, PENALTY)
            grad = (h @ a.T[..., None])[..., 0].T - problem.rhs
            grad += lam * (problem.grams[0] @ a + q.T @ model["cross"])
            np.testing.assert_allclose(
                np.linalg.norm(grad, axis=0)
                / np.maximum(np.linalg.norm(problem.rhs, axis=0), 1),
                0,
                atol=1e-6,
            )
        u = q @ a
        norm, sq, _ = statistics(model, u)
        np.testing.assert_allclose(model["source"] @ u, 0, atol=1e-8)
        if name != "dipole":
            np.testing.assert_allclose(norm, model["norm"], rtol=1e-7)
        np.testing.assert_(np.all(sq <= model["baseline"] * (1 + 1e-6)))
        updates.append(u)
    return updates


def validate(tag: str, folder: Path, cache: Path, fit: Path, output: Path) -> None:
    """Evaluate the same bound grid and first two lines on angular pairs."""
    start = perf_counter()
    base, c, trial = start_point(tag, folder, 727)
    with np.load(fit) as d:
        for key in ("tag", "seed", "z", "threshold", "energy"):
            np.testing.assert_equal(d[key], base[key])
        hashes = np.r_[d["digests"], d["selection_digests"], base["digests"]]
        np.testing.assert_equal(len(set(hashes)), 24)
        model = below(dict(d))
        groups = field_rows(
            tag, folder, cache, base, trial, int(d["degree"]), model["directions"]
        )
    updates = constrained(model)
    z = jnp.asarray(model["z"])
    solutions = [jnp.asarray(np.vstack((c[:, : len(z)], u))) for u in updates]
    masses, histories = [], []
    for i, (rows, angular, _) in enumerate(groups):
        full = paired(rows, angular)
        masses.append(np.asarray(full[:, :2, :2].diagonal(axis1=1, axis2=2)))
        result = np.stack(
            [evaluate(g, y, z)[0] for g in full for y in solutions]
        ).reshape(2, len(METHODS), 4, -1)
        histories.append(result)
        if i == 0:
            direct_check(rows, angular, solutions, z, result)
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=base["seed"],
        z=model["z"],
        digests=base["digests"],
        methods=METHODS,
        mass=masses,
        history=histories,
        metrics=np.stack([statistics(model, u) for u in updates]),
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "fit", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(args.tag, args.folder, args.cache, args.fit, args.output)
