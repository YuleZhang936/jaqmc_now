# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refine bound poles and optimize the remaining driven response on separate draws."""

import argparse
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from balance_solve import ROUNDS, WIDTH, grow, reduced
from bound_response import constrained
from drive_grams import evaluator
from drive_solve import low_model
from jaqmc_contrib_lit.mode_fit import relax_modes, restore_metric
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.pole_response import extract_modes, replace_modes
from match_validate import direct_check, evaluate
from partition_solve import paired, unpack
from pole_train import FIT, PENALTY, TEST, groups, inputs
from solve_ions import measure
from tail_fields import Model

READOUT = 673
METHODS = (
    "fixed49",
    "extracted",
    "shape",
    "updated",
    "background",
    "joint",
    "normalized",
    "normalized_update",
    "normalized_joint",
)
COUNT = 1 + ROUNDS * WIDTH


def augmented(
    tag: str,
    folder: Path,
    cache: Path,
    base: Model,
    weights: np.ndarray,
    directions: np.ndarray | None,
) -> Iterator[tuple[jax.Array, jax.Array]]:
    """Yield layer derivatives alongside the original response."""
    batch = evaluator(folder, weights)
    projection = None if directions is None else jnp.asarray(directions)
    for i, (rows, angular, _) in enumerate(groups(tag, folder, cache, base)):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(d["digest"], base["digests"][i])
            x, weight = d["x"], d["weight"]
        parts = []
        for j in range(0, len(x), 1024):
            sl = slice(j, j + 1024)
            a, b = batch(jnp.asarray(x[sl]))
            if projection is not None:
                a, b = a @ projection, b @ projection
            v, w = jnp.hsplit(rows[sl], 2)
            u = weight[sl, None]
            parts.append(jnp.column_stack((v, u * a, w, u * b)))
        yield jnp.vstack(parts), angular


def extend(poles: Ritz, n: int) -> Ritz:
    """Return a mode block in the enlarged field coordinates."""
    return Ritz(
        poles.energy,
        np.pad(poles.vectors, ((0, n - len(poles.vectors)), (0, 0))),
        poles.dipoles,
    )


def select(
    c: np.ndarray, z: np.ndarray, poles: Ritz, g: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return a relaxed direction per pole and four rounds of response directions."""
    n = len(c)
    modes = extend(poles, len(g[0]))
    eye = np.eye(len(g[0]))
    moved = relax_modes(modes, eye[:, n:], eye[:, 1:2], *g, penalty=PENALTY)
    trial, pivots = grow(c, z, g, np.arange(0, len(z), 2), None)
    return np.column_stack((moved.model.vectors[n:], trial)), pivots


def shift(
    bare: Ritz,
    replacement: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    *,
    match_cross: bool,
) -> Ritz:
    """Return updated modes with the reference action in the energy estimate.

    The second cross term uses self-adjointness in the integral. Applying
    the Hamiltonian to the reference in both cross terms reduces noise
    when the change is small.
    """
    mass = (bare.vectors * (s @ bare.vectors)).sum(0)
    if match_cross:
        vectors = restore_metric(
            bare, replacement, s, t, replacement[:, :0]
        ).model.vectors
    else:
        norms = (replacement * (s @ replacement)).sum(0)
        vectors = replacement * np.sqrt(mass / norms)
    delta = vectors - bare.vectors
    dipoles = bare.dipoles + (delta.T @ s[:, :1]) / np.sqrt(mass[:, None])
    de = (delta * (t @ (bare.vectors + vectors))).sum(0) / mass
    return Ritz(bare.energy + de, vectors, dipoles)


def solve(
    c: np.ndarray, z: np.ndarray, original: Ritz, poles: Ritz, g: np.ndarray
) -> tuple[list[np.ndarray], list[Ritz]]:
    """Return pole updates and solutions with a corrected background."""
    n = len(g[0])
    ref = np.pad(c, ((0, n - len(c)), (0, 0)))
    bare, old = extend(original, n), extend(poles, n)
    eye = np.eye(n)
    new = relax_modes(old, eye[:, len(c) :], eye[:, 1:2], *g, penalty=PENALTY).model
    read = shift(bare, old.vectors, *g[:2], match_cross=True)
    update = shift(bare, new.vectors, *g[:2], match_cross=True)
    shape = Ritz(old.energy, update.vectors, old.dipoles)
    outputs = [ref] + [replace_modes(ref, z, old, m) for m in (read, shape, update)]
    # The last directions may already contribute to the updated poles.
    # A second copy here represents only the additive driven correction.
    idx = np.r_[:n, n - COUNT : n]
    grams = g[:, idx][:, :, idx]

    def background(parent: np.ndarray) -> np.ndarray:
        fit = reduced(parent, z, grams, np.eye(COUNT))
        change = constrained(fit)[-1]
        result = parent.copy()
        result[-COUNT:] += change
        return result

    outputs.extend([background(ref), background(outputs[3])])
    normalized = shift(bare, old.vectors, *g[:2], match_cross=False)
    final = shift(bare, new.vectors, *g[:2], match_cross=False)
    outputs.extend(replace_modes(ref, z, old, m) for m in (normalized, final))
    outputs.append(background(outputs[-1]))
    return outputs, [bare, old, read, update, normalized, final]


def moments(
    tag: str,
    folder: Path,
    cache: Path,
    base: Model,
    weights: np.ndarray,
    directions: np.ndarray | None,
) -> np.ndarray:
    """Return ordinary moments for direction selection or coefficient fitting."""
    total = None
    for rows, _ in augmented(tag, folder, cache, base, weights, directions):
        moment = rows.T @ rows
        total = moment if total is None else total + moment
        total.block_until_ready()
    assert total is not None
    g = unpack(np.asarray(total))
    return g / g[0, 1, 1]


def model(tag: str, c: np.ndarray, z: np.ndarray) -> tuple[Ritz, Ritz]:
    """Return the parent and extracted poles from stored response coefficients."""
    parent = low_model(tag, len(c))
    indices, poles = extract_modes(parent, c, z)
    return Ritz(poles.energy, parent.vectors[:, indices], poles.dipoles), poles


def split_residual(
    gram: np.ndarray, c: np.ndarray, z: np.ndarray, poles: Ritz
) -> np.ndarray:
    """Return squared total, pole, remainder and interference near each pole."""
    at = abs(z.real[:, None] - poles.energy).argmin(0)
    y = c[:, at]
    target = z[at] * y
    target[0] += 1
    total = np.vstack((-target, y))
    part = poles.vectors * (poles.dipoles[:, 0] / (poles.energy - z[at]))
    pole = np.vstack((-part * poles.energy, part))
    rest = total - pole
    data = np.column_stack((total, pole, rest))
    actions = gram @ data
    square = np.real((data.conj() * actions).sum(0)).reshape(3, -1)
    cross = 2 * (rest.conj() * np.split(actions, 3, axis=1)[1]).sum(0).real
    return np.vstack((square, cross))


def validate(
    tag: str, folder: Path, cache: Path, base: Model, fit: Model, output: Path
) -> None:
    """Measure the entire subthreshold grid and mode observables on new pairs."""
    start = perf_counter()
    z, c = fit["z"], fit["c"]
    original, poles = model(tag, c, z)
    solutions, modes = solve(c, z, original, poles, fit["grams"])
    coeff = [jnp.asarray(a) for a in solutions]
    # Retain enough cross moments to remeasure every paired mode difference.
    nearest = np.abs(z.real[:, None] - original.energy).argmin(0)
    scale = (original.dipoles[:, 0] / (original.energy - z[nearest])).imag
    raw = solutions[0][:, nearest].imag / scale
    basis = np.column_stack(
        (np.eye(len(coeff[0]), 2), *(m.vectors for m in modes), raw)
    )
    moments_by_group, histories, splits = [], [], []
    rows_iter = augmented(tag, folder, cache, base, fit["trained"], fit["directions"])
    for i, (rows, angular) in enumerate(rows_iter):
        full = paired(rows, angular)
        result = np.stack(
            [evaluate(g, y, jnp.asarray(z))[0] for g in full for y in coeff]
        ).reshape(2, len(coeff), 4, -1)
        if i == 0:
            direct_check(rows, angular, coeff, jnp.asarray(z), result)
        histories.append(result)
        splits.append(
            [
                split_residual(np.asarray(full[1]), solutions[j], z, m)
                for j, m in ((0, modes[1]), (5, modes[3]), (-1, modes[-1]))
            ]
        )
        moments_by_group.append(
            [basis.T @ unpack(np.asarray(gram)) @ basis for gram in full]
        )
        print(tag, "validation", i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=base["seed"],
        z=z,
        methods=METHODS,
        digests=base["digests"],
        history=histories,
        moments=moments_by_group,
        splits=splits,
        seconds=perf_counter() - start,
    )


def run(tag: str, root: Path, out: Path, stage: str) -> None:
    """Run one step on the corresponding configuration stream."""
    start = perf_counter()
    stream = {"select": FIT, "fit": READOUT, "test": TEST}[stage]
    folder, cache = root / "test" / tag, root / "fields" / tag
    base, c, original, poles = inputs(tag, folder, stream)
    previous = {"select": "train", "fit": "select", "test": "fit"}[stage]
    with np.load(out / f"{tag}_pole_{previous}.npz") as d:
        prior = dict(d)
    for key in ("tag", "seed", "indices"):
        np.testing.assert_equal(prior[key], base[key])
    hashes = np.r_[prior["digests"], base["digests"]]
    np.testing.assert_equal(len(set(hashes)), len(hashes))
    output = out / f"{tag}_pole_{stage}.npz"
    if stage == "test":
        np.testing.assert_equal(base["z"], prior["z"])
        np.testing.assert_allclose(c, prior["c"], atol=1e-10)
        validate(tag, folder, cache, base, prior, output)
        return
    g = moments(tag, folder, cache, base, prior["trained"], prior.get("directions"))
    print(tag, stage, g.shape, perf_counter() - start, flush=True)
    if stage == "select":
        directions, pivots = select(c, base["z"], poles, g)
        np.savez_compressed(
            output,
            tag=tag,
            seed=base["seed"],
            indices=base["indices"],
            digests=hashes,
            trained=prior["trained"],
            directions=directions,
            pivots=pivots,
            selection_s=perf_counter() - start,
        )
    else:
        solutions, modes = solve(c, base["z"], original, poles, g)
        metrics = np.stack([measure(g, y, base["z"]) for y in solutions])
        print(
            tag,
            "shifts",
            1000 * (modes[-1].energy - modes[0].energy),
            "gains",
            1 - (metrics[:, 1] / metrics[0, 1]).mean(1),
            flush=True,
        )
        prior.update(
            digests=hashes,
            z=base["z"],
            c=c,
            grams=g,
            metrics=metrics,
            fit_s=perf_counter() - start,
        )
        np.savez_compressed(output, **prior)
    print(tag, stage, "done", perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("stage", choices=("select", "fit", "test"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        run(args.tag, args.root, args.out, args.stage)
