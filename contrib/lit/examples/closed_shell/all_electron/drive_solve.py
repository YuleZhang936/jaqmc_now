# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Select driven pair directions, then feed shape changes back into all modes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.defect import refine_defect
from jaqmc_contrib_lit.mode_fit import couple_modes
from jaqmc_contrib_lit.orbital import Ritz
from match_solve import Model, correction_system
from scipy import linalg
from solve_ions import measure

PENALTY = 0.25
WIDTH = 8
ROUNDS = 3
METHODS = ("parent", "initial", "trained", "prior", "untrained_joint", "coupled")


def low_model(tag: str, n: int) -> Ritz:
    """Return the Hermitian realization of the archived compressed response."""
    with np.load(DATA / f"{tag}_match.npz") as d:
        e = d["energy"]
        r = d["rotation"] / np.hypot(1, e)[:, None]
        energies, vec = linalg.eigh(r.T @ (e[:, None] * r), r.T @ r)
        q = linalg.block_diag(np.eye(2), vec)
        dipoles = np.r_[d["pole_dipole"], vec.T @ (r.T @ d["dipole"])]
        return Ritz(
            np.r_[d["pole_energy"], energies],
            np.pad(q, ((2, n - 2 - len(q)), (0, 0))),
            dipoles[:, None],
        )


def propose(grams: np.ndarray, c: np.ndarray, z: np.ndarray) -> Model:
    """Return three residual expansions plus the excluded source direction."""
    n = len(c)
    s, t, k = grams
    center = z.real.mean()
    g = (k - center * (t + t.T) + (center**2 + PENALTY**2) * s)[n:, n:]
    scale = np.sqrt(g.diagonal())
    vals, vec = linalg.eigh(g / scale / scale[:, None])
    keep = vals > 1e-8 * vals[-1]
    q = (vec[:, keep] / scale[:, None]) / np.sqrt(vals[keep])
    q = q @ linalg.null_space(s[1:4, n:] @ q)
    trial = np.pad(q, ((n, 0), (0, 0)))
    original = np.pad(c, ((0, len(s) - n), (0, 0)))
    steps = list(
        refine_defect(
            original,
            trial,
            s,
            t,
            k,
            z,
            np.arange(0, len(z), 2),
            penalty=PENALTY,
            rounds=ROUNDS,
            width=WIDTH,
        )
    )
    b = trial @ (s[0] @ trial)
    b /= np.sqrt(b[n:] @ g @ b[n:])
    directions = np.column_stack((steps[-1].directions, b))
    np.testing.assert_allclose(s[1:4] @ directions, 0, atol=1e-7)
    np.testing.assert_allclose(
        directions[n:].T @ g @ directions[n:], np.eye(len(directions.T)), atol=2e-6
    )
    return dict(
        directions=directions[n:],
        pivots=np.stack([p.indices for p in steps]),
        bounds=np.stack([p.gain_bound for p in steps]),
        rank=q.shape[1],
    )


def realize(
    tag: str, c: np.ndarray, z: np.ndarray, grams: np.ndarray
) -> tuple[list[np.ndarray], list[Ritz]]:
    """Return raw parent, added directions alone and the two feedback controls."""
    n = len(c)
    eye = np.eye(len(grams[0]))
    low = low_model(tag, len(eye))
    high = 2 + len(low.energy)
    ref = np.pad(c, ((0, len(eye) - n), (0, 0)))
    bare = low.vectors @ low.amplitudes(z)[:, :, 0].T
    np.testing.assert_allclose(bare[:high], c[:high], atol=2e-7)
    solutions = [ref]
    updates = []
    for feedback, block in (
        (False, eye[:, n:]),
        (True, eye[:, high:n]),
        (True, eye[:, high:]),
    ):
        base = ref
        if feedback:
            shape = couple_modes(low, block, eye[:, 1:2], grams, penalty=PENALTY)
            updates.append(shape)
            base = shape.vectors @ shape.amplitudes(z)[:, :, 0].T
        g, rhs = correction_system(grams, base, block, z)
        fit = ReducedDefect(g, rhs, measure(grams, base, z)[1])
        coeff = fit.solve(z, np.arange(len(z)), np.arange(block.shape[1]), PENALTY)
        solutions.append(base + block @ coeff)
    return solutions, updates


def fit(tag: str, folder: Path, raw: Path, output: Path) -> None:
    """Fit the same nested enrichment with and without nonlinear training."""
    start = perf_counter()
    with np.load(folder / "parent.npz") as data:
        model = dict(data)
    z, c = model["z"], model["c"]
    n = len(c)
    out = {
        key: model[key]
        for key in ("digests", "seed", "tag", "z", "threshold", "energy", "dipole")
    }
    out.update(methods=METHODS, cache_s=model["seconds"])
    for label in ("trained", "initial"):
        with np.load(raw / f"{label}.npz") as d:
            np.testing.assert_equal(d["digests"], model["digests"])
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["width"], n)
            grams = d["grams"]
            out[label + "_weights"] = d["weights"]
            out[label + "_grams_s"] = d["seconds"]
        extra = propose(grams, c, z)
        trial = linalg.block_diag(np.eye(n), extra["directions"])
        small = trial.T @ grams @ trial
        solutions, updates = realize(tag, c, z, small)
        metrics = np.stack([measure(small, sol, z) for sol in solutions])
        out.update({label + "_" + k: v for k, v in extra.items()})
        out[label + "_grams"] = small
        out[label + "_metrics"] = metrics
        poles = np.stack([a.energy[:5] for a in updates])
        print(tag, label, extra["rank"], "energies", poles, flush=True)
        above = z.real >= model["threshold"]
        center = abs(z.real[:, None] - model["energy"]).argmin(0)
        print(
            "gain",
            100 * (1 - metrics[:, 1] / metrics[0, 1])[:, above].mean(1),
            "rho",
            np.sqrt(metrics[:, 1, center] / small[0, 0, 0]),
            "time",
            perf_counter() - start,
            flush=True,
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out, seconds=perf_counter() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("input", "grams", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    fit(args.tag, args.input, args.grams, args.output)
