# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare restoring a missing dipole moment with fitting the driven equation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from match_solve import PENALTY, Model, correction_system, parent, pools, replay, split
from scipy import linalg

METHODS = ("refined", "pole", "source", "inverse")


def responses(model: Model, extension: Model) -> list[np.ndarray]:
    """Return the old fit and three changes from the archived small systems."""
    for key in ("tag", "seed", "digests", "z"):
        np.testing.assert_equal(extension[key], model[key])
    z = model["z"]
    initial, refined = replay(model)
    trial = np.column_stack((model["directions"], extension["extra"]))
    problem = ReducedDefect(extension["grams"], extension["rhs"], model["baseline"])
    n = model["directions"].shape[1]
    grid = np.arange(len(z))
    old = np.arange(n)
    np.testing.assert_allclose(problem.grams[:, :n, :n], model["grams"], atol=1e-8)
    np.testing.assert_allclose(problem.rhs[:n], model["rhs"], atol=1e-7)
    pole = trial[:, n, None] / (extension["energy"] - z)
    result = [refined, refined + pole]
    for i in (n, n + 1):
        cols = np.r_[old, i]
        coeff = problem.solve(z, grid, cols, PENALTY)
        result.append(initial + trial[:, cols] @ coeff)
        delta = coeff.T[..., None]
        lhs = problem.normal(z, cols, PENALTY) @ delta
        np.testing.assert_allclose(lhs[..., 0].T, problem.rhs[cols], atol=1e-8)
    return result


def fit(tag: str, folder: Path, output: Path) -> None:
    """Construct the unresolved source and its regularized inverse-action direction."""
    start = perf_counter()
    with np.load(DATA / f"{tag}_match.npz") as data:
        model = dict(data)
    _, _, locked, _ = parent(tag)
    z = model["z"]
    grids, _ = pools(folder, model)
    fit_grams = grids[0]
    s, t, k = fit_grams
    center = z.real[z.real >= model["threshold"]].mean()
    basis, sigma = split(fit_grams, locked, center)
    keep = sigma < 0.55
    np.testing.assert_equal(keep.sum(), len(model["energy"]))
    q = basis[:, keep] * np.hypot(sigma[keep], 0.1)
    unit = np.eye(len(s), 2)
    low = np.column_stack((unit[:, 1], locked, q))
    gram = low.T @ s @ low
    g = unit[:, 0] - low @ linalg.solve(gram, low.T @ s[0], assume_a="pos")
    mass = g @ s @ g
    energy = g @ t @ g / mass
    variance = g @ k @ g / mass - energy**2
    np.testing.assert_allclose(low.T @ s @ g, 0, atol=1e-7)
    np.testing.assert_allclose(s[0] @ g, mass, atol=1e-8)
    # The Riesz representative of source overlap in the screened high space
    # is orthogonal to every constrained correction in the central metric.
    high = basis[:, ~keep]
    c = (z.real[0] + z.real[-1]) / 2
    metric = k - c * (t + t.T) + (c**2 + PENALTY**2) * s
    high_metric = high.T @ metric @ high
    b = high @ linalg.solve(high_metric, high.T @ s[0], assume_a="pos")
    b /= np.sqrt(b @ metric @ b)
    np.testing.assert_allclose(model["directions"].T @ metric @ b, 0, atol=2e-6)
    np.testing.assert_allclose(low.T @ s @ b, 0, atol=1e-7)
    extra = np.column_stack((g, b))
    trial = np.column_stack((model["directions"], extra))
    initial, _ = replay(model)
    grams, rhs = correction_system(fit_grams, initial, trial, z)
    info = {key: model[key] for key in ("tag", "seed", "digests", "z")}
    info.update(
        extra=extra,
        mass=mass,
        energy=energy,
        variance=variance,
        grams=grams,
        rhs=rhs,
        methods=METHODS,
    )
    responses(model, info)
    print(tag, mass, energy, np.sqrt(variance), 2 * mass * energy, flush=True)
    np.savez_compressed(output, **info, seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(args.tag, args.input, args.output)
