# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test frozen whole-band responses after projecting their angular dependence."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from jaqmc_contrib_lit.defect import corrected_moments
from mode_moments import RADII
from solve_ions import measure


def evaluate(span: Path, models: Path, folder: Path, output: Path) -> None:
    """Measure ordinary and projected responses on a new stream of paired rows."""
    start = perf_counter()
    with np.load(span) as d, np.load(models) as fit:
        tag, seed, zero, z = str(d["tag"]), int(d["seed"]), float(d["zero"]), d["z"]
        for key in ("tag", "seed", "zero", "z"):
            np.testing.assert_equal(d[key], fit[key])
        n = int(fit["base"])
        u = fit["original_vectors"]
        m = len(u)
        c = np.zeros((m, len(z)), dtype=complex)
        c[2:n] = d["amplitudes"]
        a = fit["snapshots_dipoles"][:, None] / (fit["snapshots_energies"][:, None] - z)
        changes = {
            "snapshots": (
                np.column_stack((fit["snapshots_vectors"], u)),
                np.vstack((a, -c[2:4])),
            ),
            "step_3": (fit["directions"], fit["step_3_amplitudes"]),
        }
        old = fit["digests"]
    labels = ("original", *changes)
    results = {name: np.empty((8, 2, len(RADII) + 1, 2, len(z))) for name in labels}
    optical = np.empty((8, 2, len(z)))
    work = np.empty((8, 2, len(RADII) + 1, len(z)), dtype=complex)
    delta, readout = changes["snapshots"]
    wave = c + delta @ readout
    active = np.flatnonzero(np.any(wave != 0, axis=1))
    block = wave[active]
    mass = np.empty((8, 2, len(RADII) + 1))
    ground = np.empty(8)
    digests = []
    index = np.r_[1, 0, 2:m]
    checks = np.unique(
        np.r_[0 : len(z) : 127, abs(c[2]).argmax(), abs(c[3]).argmax(), len(z) - 1]
    )
    probes = {"original": c[:, checks]}
    for name, (directions, amplitudes) in changes.items():
        probes[name] = c[:, checks] + directions @ amplitudes[:, checks]
    for i in range(8):
        with np.load(folder / f"{i}.npz") as g:
            for key, value in (
                ("tag", tag),
                ("seed", seed),
                ("index", i),
                ("base", n),
                ("zero", zero),
                ("radii", RADII),
            ):
                np.testing.assert_equal(g[key], value)
            digests.append(str(g["digest"]))
            parts = g["moments"]
            field_seconds = float(g["field_seconds"])
            moments_seconds = float(g["seconds"])
        np.testing.assert_equal(parts.shape, (2, len(RADII) + 1, 3, m, m))
        ground[i] = parts[0, :, 0, 0, 0].sum()
        for p, regions in enumerate(parts):
            summed = np.zeros((3, m, m))
            for j, raw in enumerate(regions):
                gram = raw[:, index][:, :, index]
                summed += gram
                mass[i, p, j] = gram[0, 0, 0]
                base = measure(gram[:, :n, :n], c[:n], z)
                results["original"][i, p, j] = base
                for name, (d, a) in changes.items():
                    results[name][i, p, j] = corrected_moments(c, base, d, a, gram, z)
                # The imaginary part includes the kinetic flux through the
                # region boundaries. Symmetrizing the action would erase it.
                action = gram[1][np.ix_(active, active)] @ block
                source = gram[0, active, :1]
                work[i, p, j] = (block.conj() * (action - source)).sum(0) - z * results[
                    "snapshots"
                ][i, p, j, 0]
            optical[i, p] = (summed[0, 0] @ wave).imag / z.imag
            for name, solution in probes.items():
                np.testing.assert_allclose(
                    measure(summed, solution, z[checks]),
                    results[name][i, p].sum(0)[:, checks],
                    rtol=2e-7,
                    atol=1e-9,
                )
        print(tag, i, perf_counter() - start, flush=True)
    np.testing.assert_equal(len(set(digests).union(old)), 20)
    archive: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        zero=zero,
        z=z,
        radii=RADII,
        digests=digests,
        ground=ground,
        mass=mass,
        optical=optical,
        work=work,
        regions=results["snapshots"],
        seconds=perf_counter() - start,
        field_seconds=field_seconds,
        moments_seconds=moments_seconds,
    )
    for name in labels:
        total = results[name].sum(2)
        np.testing.assert_(np.isfinite(total).all() and (total.mean(0) > 0).all())
        archive[name] = total
        rho = np.sqrt(total[:, :, 1].mean(0) / mass.sum(2).mean(0)[:, None])
        print(
            tag,
            name,
            "mean",
            rho.mean(1),
            "first",
            rho[:, abs(c[2]).argmax()],
            flush=True,
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--span", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.span, args.models, args.input, args.output)
