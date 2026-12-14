# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test a correction carried by an outgoing electron and a relaxed cation."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from jaqmc_contrib_lit.defect import corrected_moments, refine_defect, stable_subspace
from scipy import linalg
from solve_ions import measure


def solve(folder: Path, span: Path, models: Path, output: Path) -> None:
    """Compare raw and screened residual corrections at all complex shifts."""
    start = perf_counter()
    with np.load(span) as d, np.load(models) as old:
        tag, seed, zero, z = str(d["tag"]), int(d["seed"]), float(d["zero"]), d["z"]
        amplitudes = d["amplitudes"]
        reference = old["original_groups"]
        initial = np.concatenate((old["original_fit"][None], reference))
        mass = old["mass"]
        hashes = old["digests"]
        np.testing.assert_equal(old["z"], z)
    groups = []
    for i in range(12):
        with np.load(folder / f"{i}.npz") as g:
            for key, value in (
                ("tag", tag),
                ("seed", seed),
                ("zero", zero),
                ("digest", hashes[i]),
                ("stream", 443 if i < 4 else 449),
                ("index", i),
            ):
                np.testing.assert_equal(g[key], value)
            groups.append(g["moments"])
            field_seconds = float(g["seconds"])
    train = np.stack(groups[:4])
    fit = train.mean(0)
    grams = [fit, *groups[4:]]
    n = len(amplitudes) + 1
    width = len(fit[0])
    c = np.zeros((width, len(z)), dtype=complex)
    c[1:n] = amplitudes
    probes = np.unique(
        np.r_[0 : len(z) : 103, abs(c[1]).argmax(), abs(c[2]).argmax(), len(z) - 1]
    )
    for g, e in zip(grams, initial, strict=True):
        np.testing.assert_allclose(
            measure(g, c[:, probes], z[probes]), e[:, probes], rtol=2e-7
        )
    center = z.real.mean()
    s, t, k = train.transpose(1, 0, 2, 3)
    metric = k - center * (t + t.swapaxes(1, 2)) + (1 + center**2) * s
    # Screen near null combinations first. The screen uses the same
    # action norm and penalty as the residual solve at the band center.
    pooled = metric.mean(0)[n:, n:]
    scale = np.sqrt(pooled.diagonal())
    eigen, q = linalg.eigh(pooled / scale[:, None] / scale)
    keep = eigen > 1e-7 * eigen[-1]
    raw = np.pad((q[:, keep] / scale[:, None]) / np.sqrt(eigen[keep]), ((n, 0), (0, 0)))
    stable, deviation = stable_subspace(raw, metric, tolerance=0.5)
    result: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        z=z,
        zero=zero,
        digests=hashes,
        mass=mass,
        base=n,
        deviation=deviation,
        field_seconds=field_seconds,
    )
    for label, trial in (("raw", raw), ("screened", stable)):
        result[label + "_rank"] = trial.shape[1]
        directions = trial[:, :0]
        coeff = np.empty((0, len(z)), dtype=complex)
        history = []
        pivots: list[int] = []
        for step in refine_defect(
            c,
            trial,
            fit[0],
            fit[1],
            fit[2],
            z,
            np.arange(0, len(z), 2),
            penalty=1.0,
            rounds=3,
            width=8,
        ):
            directions, coeff = step.directions, step.amplitudes
            history.append(corrected_moments(c, initial[0], directions, coeff, fit, z))
            pivots.extend(step.indices)
        report = np.stack(
            [
                corrected_moments(c, base, directions, coeff, g, z)
                for g, base in zip(grams, initial, strict=True)
            ]
        )
        solution = c[:, probes] + directions @ coeff[:, probes]
        np.testing.assert_allclose(fit[0, 0] @ directions, 0, atol=1e-8)
        for g, e in zip(grams, report, strict=True):
            np.testing.assert_allclose(
                measure(g, solution, z[probes]), e[:, probes], rtol=2e-7
            )
        result[label + "_directions"] = directions
        result[label + "_amplitudes"] = coeff
        result[label + "_indices"] = pivots
        result[label + "_fit"] = np.stack(history) if history else initial[:1]
        result[label + "_groups"] = report[1:]
        print(
            tag,
            label,
            trial.shape[1],
            len(pivots),
            "held mean",
            np.sqrt(report[1:, 1].mean(0) / mass.mean()).mean(),
            flush=True,
        )
    result["seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--span", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.input, args.span, args.models, args.output)
