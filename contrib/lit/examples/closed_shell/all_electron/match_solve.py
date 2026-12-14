# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refit the neutral background and the open ion in one real spectral problem."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.channel_matching import match_exterior, weighted_projection
from jaqmc_contrib_lit.defect import refine_defect
from scatter_grams import frozen
from scatter_solve import coefficients
from scipy import linalg
from solve_ions import measure

METHODS = ("parent", "average", "weighted", "narrow", "matched", "refined")
WIDTH = 8
PENALTY = 0.5
type Model = dict[str, Any]


def parent(tag: str) -> tuple[Model, np.ndarray, np.ndarray, np.ndarray]:
    """Return the previous solution and its two full embedded pole vectors."""
    z, c, *_, seed, zero = frozen(tag)
    with (
        np.load(DATA / f"{tag}_scatter.npz") as old,
        np.load(DATA / f"{tag}_resonant.npz") as prior,
    ):
        for key, value in (("tag", tag), ("seed", seed), ("z", z), ("zero", zero)):
            np.testing.assert_equal(old[key], value)
        delta = coefficients(dict(old))[int(old["choice"])]
        initial = np.vstack((c, old["directions"] @ delta))
        energy = prior["energy"][0]
        dipole = prior["dipoles"][0]
        # The pole columns include coefficients in the older neural basis.
        start, end = prior["transport_block"]
        idx = np.r_[4:6, start:end]
        offset = len(c) - len(idx)
        u = np.zeros((len(initial), 2))
        u[:offset] = prior["vectors"][:offset, idx[:2]]
        u[offset : offset + 2] = np.eye(2)
        a = dipole[:, None] / (energy[:, None] - z)
        np.testing.assert_allclose(c[offset : offset + 2], a)
        np.testing.assert_allclose(prior["energy"][3], energy)
        np.testing.assert_allclose(prior["dipoles"][3], dipole)
        model = dict(
            tag=tag,
            z=z,
            seed=seed,
            zero=zero,
            base=len(c),
            threshold=old["threshold"],
            digests=old["digests"],
            ion=old["ion"],
            methods=METHODS,
            pole_energy=energy,
            pole_dipole=dipole,
        )
    return model, initial, u, a


def pools(folder: Path, model: Model) -> tuple[list[np.ndarray], float]:
    """Return independent sampled Grams and the fit mass conversion factor."""
    values = []
    scales = []
    hashes = []
    for stream in (541, 521):
        for j in range(2):
            with np.load(folder / f"{stream}_{j}.npz") as group:
                for key in ("tag", "seed", "z", "zero", "base"):
                    np.testing.assert_equal(group[key], model[key])
                np.testing.assert_equal(group["choice"], model["ion"])
                hashes.extend(group["digests"])
                g = group["moments"]
                scales.append(1 / g[0, 1, 1])
                values.append(g * scales[-1])
    np.testing.assert_equal(hashes, model["digests"])
    return [(values[0] + values[1]) / 2, *values[2:]], float(np.mean(scales[:2]))


def split(
    grams: np.ndarray, locked: np.ndarray, center: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return action-normalized columns and their folded energy scales."""
    s, t, k = grams
    metric = k - center * (t + t.T) + (center**2 + 0.1**2) * s
    scale = np.sqrt(metric.diagonal())
    scale[scale == 0] = 1
    e, r = linalg.eigh(metric / scale / scale[:, None])
    keep = e > 1e-8 * e[-1]
    q = (r[:, keep] / scale[:, None]) / np.sqrt(e[keep])
    constrained = np.column_stack((np.eye(len(s))[:, 1], locked))
    q = q @ linalg.null_space(constrained.T @ s @ q)
    mass = q.T @ s @ q
    values, rotation = linalg.eigh((mass + mass.T) / 2)
    selected = values > 0
    sigma = np.sqrt(np.maximum(1 / values[selected] - 0.1**2, 0))
    basis = q @ rotation[:, selected]
    return basis, sigma


def project(
    grams: np.ndarray, q: np.ndarray, channel: np.ndarray, *, average: bool = False
) -> Model:
    """Return one frequency-independent background Hamiltonian and its poles."""
    s, t, k = grams
    raw = q.T @ t @ q
    leakage = q.T @ k @ q - raw.T @ raw
    if channel.size:
        mass, h, count = match_exterior(grams, q, channel, 0.1)
    else:
        mass, h, count = q.T @ s @ q, raw, 0
    chol = linalg.cholesky(mass, lower=True)
    x = linalg.solve_triangular(chol, np.eye(len(chol)), lower=True)
    weak = x @ h @ x.T
    effective = (
        (weak + weak.T) / 2 if average else weighted_projection(weak, x @ leakage @ x.T)
    )
    e, v = linalg.eigh(effective)
    vec = q @ (x.T @ v)
    f = vec.T @ s[0]
    return dict(energy=e, vectors=vec, dipole=f, exterior=count)


def compress(data: Model, z: np.ndarray) -> Model:
    """Return a weighted response compression with a checked uniform error."""
    energy = data["energy"]
    a = data["dipole"][:, None] / (energy[:, None] - z)
    w = np.hypot(1, energy)
    scaled = w[:, None] * a
    b = scaled / linalg.norm(scaled, axis=0)
    u, sv, _ = linalg.svd(np.column_stack((b.real, b.imag)), full_matrices=False)
    r = u[:, sv > sv[0] * 1e-11]
    error = linalg.norm(b - r @ (r.T @ b), axis=0).max()
    np.testing.assert_(error < 1e-8)
    return dict(
        energy=energy,
        dipole=data["dipole"],
        exterior=data["exterior"],
        rotation=r,
        fields=data["vectors"] @ (r / w[:, None]),
        error=error,
    )


def correction_system(
    fit: np.ndarray, initial: np.ndarray, directions: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reduced Grams and negative residual gradients at each shift."""
    target = initial * z
    target[0] += 1
    s, h, k = fit
    rhs = z.conj() * (directions.T @ h @ initial - directions.T @ s @ target) - (
        directions.T @ k @ initial - directions.T @ h.T @ target
    )
    return directions.T @ fit @ directions, rhs


def replay(data: Model) -> tuple[np.ndarray, np.ndarray]:
    """Return the matched and refined complex amplitudes using the archived systems."""
    model, _, u, a = parent(str(data["tag"]))
    z = model["z"]
    np.testing.assert_equal(data["z"], z)
    b = data["dipole"][:, None] / (data["energy"][:, None] - z)
    r = data["rotation"]
    coeff = r.T @ (np.hypot(1, data["energy"])[:, None] * b)
    matched = u @ a + data["fields"] @ coeff
    defect = ReducedDefect(data["grams"], data["rhs"], data["baseline"])
    delta = defect.solve(z, np.arange(len(z)), np.arange(len(defect.rhs)), PENALTY)
    return matched, matched + data["directions"] @ delta


def solve(tag: str, folder: Path, profile: Path, output: Path, cache: Path) -> None:
    """Compare the original sampled response, weak refits and radial matching."""
    start = perf_counter()
    model, initial, u, a = parent(tag)
    z = model["z"]
    grids, scale = pools(folder, model)
    with np.load(profile) as ion:
        np.testing.assert_equal(ion["tag"], tag)
        np.testing.assert_equal(ion["seed"], model["seed"])
        channel = ion["channel"] * scale
        model["ion_threshold"] = float(ion["energy"])
    fit = grids[0]
    fixed = u @ a
    above = z.real >= model["threshold"]
    basis, sigma = split(fit, u, z[above].real.mean())
    model["sigma"] = sigma
    print(tag, len(sigma), perf_counter() - start, flush=True)
    solutions = [initial]
    for name in METHODS[1:-1]:
        live = sigma < (0.35 if name == "narrow" else 0.55)
        q = basis[:, live] * np.hypot(sigma[live], 0.1)
        direct = channel if name in ("matched", "narrow") else np.empty(0)
        result = project(fit, q, direct, average=name == "average")
        amp = result["dipole"][:, None] / (result["energy"][:, None] - z)
        solutions.append(fixed + result["vectors"] @ amp)
        print(
            tag, name, len(amp), result["exterior"], perf_counter() - start, flush=True
        )
    model.update(compress(result, z))
    matched = solutions[-1]
    # The remaining action modes are orthogonal to the whole low subspace.
    steps = list(
        refine_defect(
            matched,
            basis[:, ~live],
            fit[0],
            fit[1],
            fit[2],
            z,
            np.arange(0, len(z), 2),
            penalty=PENALTY,
            rounds=3,
            width=WIDTH,
        )
    )
    last = steps[-1]
    directions = last.directions
    np.testing.assert_allclose(fit[0, :2] @ directions, 0, atol=1e-7)
    np.testing.assert_allclose(q.T @ fit[0] @ directions, 0, atol=1e-6)
    solutions.append(matched + directions @ last.amplitudes)
    grams, rhs = correction_system(fit, matched, directions, z)
    model.update(
        directions=directions,
        grams=grams,
        rhs=rhs,
        baseline=measure(fit, matched, z)[1],
        pivots=np.concatenate([step.indices for step in steps]),
        bounds=np.stack([step.gain_bound for step in steps]),
    )
    for actual, expected in zip(replay(model), solutions[-2:], strict=True):
        error = actual - expected
        err_sq = (error.conj() * (fit[0] @ error)).sum(0).real
        np.testing.assert_(np.max(np.abs(err_sq)) < 1e-8)
    cache.mkdir(parents=True, exist_ok=True)
    for name, sol in zip(METHODS[1:-2], solutions[1:-2], strict=True):
        np.save(cache / f"{name}.npy", sol)
    metrics = []
    for g in grids:
        metrics.append(np.stack([measure(g, c, z) for c in solutions]))
    model["metrics"] = np.stack(metrics)
    print(
        tag,
        "above gain",
        100
        * (
            1
            - model["metrics"][:, :, 1][:, :, above]
            / model["metrics"][:, :1, 1][:, :, above]
        ).mean(2),
        perf_counter() - start,
        flush=True,
    )
    np.savez_compressed(output, **model, seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for arg in ("input", "profile", "output", "cache"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    solve(args.tag, args.input, args.profile, args.output, args.cache)
