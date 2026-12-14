# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Select shared compact and outgoing corrections with an optical constraint."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.optical import optical_correction
from scipy import linalg
from solve_ions import measure
from tail_fields import Model

WIDTH = 12
ROUNDS = 4
PENALTY = 0.05
RIDGE = 1e-7
METHODS = (
    "parent",
    "same",
    "original_metric",
    "compact",
    "free",
    "absolute",
    "paired",
    "regularized",
    "round1",
    "round2",
    "round3",
    "balanced",
)


def amplitudes(
    model: Model, count: int, penalty: float, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return a coefficient fit and multipliers in a prefix of a shared basis."""
    z = model["z"]
    columns = np.arange(count)
    problem = ReducedDefect(
        model["grams"][:, :count, :count], model["rhs"][:count], model["baseline"]
    )
    if mode == "free":
        return problem.solve(z, np.arange(len(z)), columns, penalty), np.zeros(len(z))
    offset = (
        model["norm"] - model["optical"] if mode == "absolute" else np.zeros(len(z))
    )
    return optical_correction(
        problem,
        z,
        model["cross"][:count],
        model["source"][:count],
        offset,
        penalty=penalty,
    )


def reduced(
    c: np.ndarray, z: np.ndarray, g: np.ndarray, directions: np.ndarray
) -> Model:
    """Return compressed physical moments and source overlaps for a fixed space."""
    n = len(c)
    vv = g[:, n:, n:] @ directions
    grams = directions.T @ vv
    # Avoid padding the parent with thousands of zeros.
    mixed = directions.T @ g[:, n:, :n]
    s, t, k = mixed
    reverse = directions.T @ g[1, :n, n:].T
    target = z * c
    target[0] += 1
    cross = s @ c
    rhs = z.conj() * (t @ c - s @ target) - (k @ c - reverse @ target)
    norm, baseline = measure(g[:, :n, :n], c, z)
    return dict(
        z=z,
        grams=grams,
        rhs=rhs,
        cross=cross,
        source=s[:, 0],
        norm=norm,
        baseline=baseline,
        optical=(g[0, 0, :n] @ c).imag / z.imag,
    )


def grow(
    c: np.ndarray,
    z: np.ndarray,
    g: np.ndarray,
    grid: np.ndarray,
    extra: np.ndarray | None,
    *,
    ridge: float = RIDGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pivoted residual gradients with one initial dipole direction."""
    n = len(c)
    energy = z.real.mean()
    s, t, k = g[:, n:, n:]
    metric = k - energy * (t + t.T) + (energy**2 + PENALTY**2) * s
    if extra is not None:
        metric[-len(extra) :, -len(extra) :] += extra
    # Exchange-symmetric products vanish in the alternating sum. Scaling
    # their roundoff to unit norm would introduce hardware-dependent fields.
    diag = metric.diagonal()
    active = np.flatnonzero(diag > np.finfo(diag.dtype).eps * diag.max())
    scale = np.sqrt(diag[active])
    metric = metric[np.ix_(active, active)]
    metric /= scale
    metric /= scale[:, None]
    metric.flat[:: len(active) + 1] += ridge
    lower = linalg.cholesky(metric, lower=True, overwrite_a=True)

    def whiten(x: np.ndarray) -> np.ndarray:
        return linalg.solve_triangular(lower, x[active] / scale[:, None], lower=True)

    # Both the dipole and the residual are represented in the same metric.
    q = whiten(g[0, n:, :1])
    q /= linalg.norm(q)
    shifts = z[grid]
    initial = c[:, grid]
    defect = ReducedDefect.from_grams(initial, g, shifts)
    rhs = defect.rhs
    cross = g[0, n:, :n] @ initial - 0.5j * g[0, n:, :1] / shifts.imag
    pivots = []
    gradient = rhs
    for _ in range(ROUNDS):
        v = whiten(gradient / np.sqrt(defect.baseline))
        raw = np.column_stack((v.real, v.imag))
        raw -= q @ (q.T @ raw)
        block, r, idx = linalg.qr(raw, mode="economic", pivoting=True)
        np.testing.assert_(abs(r[WIDTH - 1, WIDTH - 1]) > 1e-12)
        new = block[:, :WIDTH]
        new -= q @ (q.T @ new)
        q = np.column_stack((q, linalg.qr(new, mode="economic")[0]))
        pivots.append(grid[idx[:WIDTH] % len(grid)])
        trial = np.zeros((len(s), q.shape[1]))
        trial[active] = linalg.solve_triangular(lower.T, q) / scale[:, None]
        if len(pivots) == ROUNDS:
            break
        small = reduced(initial, shifts, g, trial)
        amp, lam = amplitudes(small, q.shape[1], PENALTY, "paired")
        a, b, h = defect.grams @ trial
        back = t.T @ trial
        gradient = (
            rhs
            - h @ amp
            + (back @ amp) * shifts
            + (b @ amp) * shifts.conj()
            - (a @ amp) * (abs(shifts) ** 2 + PENALTY**2)
            - lam * (a @ amp + cross)
        )
    return trial, np.stack(pivots)


def coefficients(model: Model) -> tuple[list[np.ndarray], np.ndarray]:
    """Return coefficients and multipliers for each nested expansion."""
    results = []
    multipliers = []
    width = 1 + WIDTH * ROUNDS
    for name in METHODS:
        out = np.zeros_like(model["rhs"])
        lam = np.zeros(len(model["z"]))
        if name == "same" and "same" in model:
            out = model["same"]
            lam = model["same_multiplier"]
        elif name != "parent":
            first = {"compact": 0, "original_metric": width}.get(name, 2 * width)
            count = 1 + WIDTH * int(name[-1]) if name.startswith("round") else width
            columns = slice(first, first + count)
            system = dict(model)
            system["grams"] = model["grams"][:, columns, columns]
            for key in ("cross", "rhs", "source"):
                system[key] = model[key][columns]
            penalty = 0.0 if name in ("free", "absolute", "paired") else PENALTY
            mode = (
                "free"
                if name in ("free", "regularized")
                else "absolute"
                if name == "absolute"
                else "paired"
            )
            out[columns], lam = amplitudes(system, count, penalty, mode)
        results.append(out)
        multipliers.append(lam)
    return results, np.stack(multipliers)


def statistics(model: Model, a: np.ndarray) -> np.ndarray:
    """Return fitted norm, squared residual and optical intensity."""
    s, t, k = model["grams"]
    z = model["z"]

    def inner(b: np.ndarray) -> np.ndarray:
        return (a.conj() * b).sum(0)

    mass = inner(s @ a).real
    norm = model["norm"] + mass + 2 * inner(model["cross"]).real
    sq = (
        model["baseline"]
        + inner(k @ a - 2 * model["rhs"]).real
        + abs(z) ** 2 * mass
        - 2 * (z.conj() * inner(t @ a)).real
    )
    optical = model["optical"] + (model["source"] @ a).imag / z.imag
    return np.stack((norm, sq, optical))


def fit(data: Model) -> Model:
    """Return the shared spaces, fit diagnostics and optical checks."""
    start = perf_counter()
    z, c, g = data["z"], data["c"], data["grams"]
    even = np.arange(0, len(z), 2)
    above = even[z[even].real >= data["threshold"]]
    first = even[abs(z.real[even, None] - data["energy"]).argmin(0)]
    grid = np.unique(
        np.r_[
            even[np.linspace(0, len(even) - 1, 49, dtype=int)],
            above[np.linspace(0, len(above) - 1, 49, dtype=int)],
            first,
        ]
    )
    n = len(c)
    radial = int(data["radial"])
    keep = np.r_[0:n, n + radial : len(g[0])]
    compact, p = grow(c, z, g[:, keep[:, None], keep], grid, data["extra"])
    print(data["tag"], "compact", perf_counter() - start, flush=True)
    control, r = grow(c, z, g, grid, None)
    joint, b = grow(c, z, g, grid, data["extra"])
    print(data["tag"], "joint", perf_counter() - start, flush=True)
    directions = np.column_stack(
        (np.pad(compact, ((radial, 0), (0, 0))), control, joint)
    )
    model = reduced(c, z, g, directions)
    changes, multipliers = coefficients(model)
    metrics = []
    for method, a in zip(METHODS, changes, strict=True):
        norm, sq, optical = statistics(model, a)
        probe = np.r_[first, even[::100]]
        y = np.vstack((c[:, probe], directions @ a[:, probe]))
        np.testing.assert_allclose(
            measure(g, y, z[probe]),
            np.stack((norm[probe], sq[probe])),
            rtol=2e-5,
            atol=1e-7,
        )
        gap = norm - optical
        if method == "absolute":
            np.testing.assert_allclose(gap / norm, 0, atol=1e-7)
        elif method not in ("free", "regularized"):
            np.testing.assert_allclose(
                gap / norm, (model["norm"] - model["optical"]) / norm, atol=1e-7
            )
        metrics.append(np.stack((norm, sq, optical)))
        high = z.real >= data["threshold"]
        print(
            method,
            100 * (1 - sq / model["baseline"])[high].mean(),
            100 * (1 - sq / model["baseline"]).mean(),
            np.sqrt(sq[first] / g[0, 0, 0]),
            100 * np.mean((norm / model["norm"] - 1)[high]),
            100 * linalg.norm(gap[high]) / linalg.norm(norm[high]),
            flush=True,
        )
    model.update(
        {
            key: data[key]
            for key in (
                "tag",
                "seed",
                "degree",
                "threshold",
                "energy",
                "digests",
                "radial",
            )
        }
    )
    model.update(
        directions=directions,
        grid=grid,
        pivots=np.stack((p, r, b)),
        ridge=np.array(RIDGE),
        extra_digests=data["extra_digests"],
        metrics=np.stack(metrics),
        multipliers=multipliers,
        methods=np.array(METHODS),
        seconds=np.array(perf_counter() - start),
        integration_s=data["seconds"],
    )
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.input) as d, np.load(DATA / f"{args.tag}_tail_test.npz") as test:
        for key in ("z", "seed", "tag", "digests"):
            np.testing.assert_equal(d[key], test[key])
        model = fit(dict(d))
        expected = test["history"][:, 0, -1, :3].mean(0) / test["mass"][:, 0, 1].mean()
        np.testing.assert_allclose(model["metrics"][0], expected, rtol=2e-6, atol=1e-6)
    np.savez_compressed(args.output, allow_pickle=False, **model)
