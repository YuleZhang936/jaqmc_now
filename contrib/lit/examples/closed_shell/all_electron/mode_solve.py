# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare neural wavefunctions and full driven corrections on common samples."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from jaqmc_contrib_lit.defect import corrected_moments, refine_defect
from jaqmc_contrib_lit.mode_fit import relax_modes, restore_metric
from jaqmc_contrib_lit.orbital import Ritz
from solve_ions import measure

MODES = ("original", "direct", "snapshots", "hidden")
ROUNDS = ("step_1", "step_2", "step_3")


def solve(span: Path, training: Path, folder: Path, output: Path) -> None:
    """Fit pole changes and shared subspaces on groups 0 to 3 only."""
    start = perf_counter()
    with np.load(span) as d, np.load(training) as network:
        tag, seed, zero, z = str(d["tag"]), int(d["seed"]), float(d["zero"]), d["z"]
        energy, dipole = d["energy"], d["dipole"]
        amplitudes = d["amplitudes"]
        np.testing.assert_equal(network["tag"], tag)
        np.testing.assert_equal(network["seed"], seed)
        np.testing.assert_allclose(network["shift"], energy, rtol=0, atol=1e-9)
        train_digests = network["digests"]
        ns = network["param4"].shape[0] * len(energy)
        width = int(network["width"])
    n = len(amplitudes) + 2
    m = n + ns + 3 * width
    groups = []
    digests = []
    # Put the source first as required by both residual routines.
    index = np.r_[1, 0, 2:m]
    for i in range(12):
        with np.load(folder / f"{i}.npz") as g:
            for key, value in (
                ("tag", tag),
                ("seed", seed),
                ("index", i),
                ("base", n),
                ("zero", zero),
            ):
                np.testing.assert_equal(g[key], value)
            digests.append(str(g["digest"]))
            np.testing.assert_equal(g["moments"].shape, (3, m, m))
            groups.append(g["moments"][:, index][:, :, index])
            field_seconds = float(g["field_seconds"])
            moments_seconds = float(g["seconds"])
    np.testing.assert_equal(
        len(set(digests).union(train_digests)), 12 + len(train_digests)
    )
    fit = np.mean(groups[:4], 0)
    test = np.stack(groups[4:])
    del groups
    matrices = [fit, *test]
    eye = np.eye(m)
    original = Ritz(energy, eye[:, 2:4], dipole[:, None])
    c0 = np.zeros((m, len(z)), dtype=complex)
    c0[2:n] = amplitudes
    a0 = original.amplitudes(z)[:, :, 0].T
    np.testing.assert_allclose(a0, c0[2:4], rtol=1e-10)
    initial = np.stack([measure(g[:, :n, :n], c0[:n], z) for g in matrices])
    mass = test[:, 0, 0, 0]
    report: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        zero=zero,
        z=z,
        digests=digests,
        mass=mass,
        base=n,
        fit_mass=fit[0, 0, 0],
        field_seconds=field_seconds,
        moments_seconds=moments_seconds,
    )

    def record(label: str, c: np.ndarray, results: np.ndarray) -> None:
        peaks = np.argmin(abs(z.real[:, None] - energy), axis=0)
        check = np.unique(np.r_[0 : len(z) : 101, peaks, len(z) - 1])
        for g, expected in zip(matrices, results, strict=True):
            np.testing.assert_allclose(
                measure(g, c[:, check], z[check]), expected[:, check], rtol=2e-7
            )
        np.testing.assert_(np.isfinite(results).all() and (results > 0).all())
        report[label + "_fit"] = results[0]
        report[label + "_groups"] = results[1:]
        report[label + "_optical"] = (test[:, 0, 0] @ c).imag / z.imag
        rho = np.sqrt(results[1:, 1].mean(0) / mass.mean())
        print(
            tag,
            label,
            "held rho",
            rho[peaks],
            "mean",
            rho.mean(),
            "seconds",
            perf_counter() - start,
            flush=True,
        )

    def change(
        c: np.ndarray, base: np.ndarray, d: np.ndarray, a: np.ndarray
    ) -> np.ndarray:
        return np.stack(
            [
                corrected_moments(c, prev, d, a, g, z)
                for prev, g in zip(base, matrices, strict=True)
            ]
        )

    u = original.vectors
    record("original", c0, initial)
    last = eye[:, n + ns - 2 : n + ns]
    direct = restore_metric(original, u + last, fit[0], fit[1], last)
    snapshots = relax_modes(
        original, eye[:, n : n + ns], eye[:, 1:2], *fit, penalty=0.5
    )
    hidden = relax_modes(original, eye[:, n:], eye[:, 1:2], *fit, penalty=0.5)
    for label, model in zip(
        MODES, (original, direct.model, snapshots.model, hidden.model), strict=True
    ):
        v = model.vectors
        report[label + "_vectors"] = v
        report[label + "_energies"] = model.energy
        report[label + "_dipoles"] = model.dipoles[:, 0]
        moments = np.stack(
            [np.concatenate((((g @ v) * v).sum(1), g[0, :1] @ v)) for g in matrices]
        )
        report[label + "_moments"] = moments
        if label != "original":
            d = np.column_stack((v, u))
            a = np.vstack((model.amplitudes(z)[:, :, 0].T, -a0))
            record(label, c0 + d @ a, change(c0, initial, d, a))

    # Keep the previous spectrum as the starting point so that the
    # incremental correction can be attributed to the new neural features.
    report["trial_rank"] = hidden.trial.shape[1]
    select = np.arange(0, len(z), 2)
    steps = refine_defect(
        c0,
        hidden.trial,
        fit[0],
        fit[1],
        fit[2],
        z,
        select,
        penalty=1.0,
        rounds=len(ROUNDS),
        width=8,
    )
    for label, step in zip(ROUNDS, steps, strict=True):
        d, a = step.directions, step.amplitudes
        record(label, c0 + d @ a, change(c0, initial, d, a))
        report[label + "_indices"] = step.indices
        report[label + "_gain"] = step.gain_bound
        report[label + "_movement"] = (a.conj() * ((d.T @ fit[0] @ d) @ a)).sum(0).real
        report[label + "_amplitudes"] = a
        report["directions"] = d
        np.testing.assert_allclose(fit[0, 0] @ d, 0, atol=1e-9)
    report["seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--span", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.span, args.training, args.input, args.output)
