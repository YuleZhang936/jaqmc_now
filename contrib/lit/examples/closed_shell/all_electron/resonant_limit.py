# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the best possible fit in a larger space at fixed response intensity."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from resonant_grams import reference
from resonant_solve import PENALTY, VARIANTS, responses
from scipy import linalg
from solve_ions import measure


def limit(tag: str, folder: Path, model: Path, output: Path) -> None:
    """Solve the norm-constrained problem and transfer the minimizers to tuning."""
    start = perf_counter()
    z, c, _, seed, _ = reference(tag)
    with np.load(model) as archive, np.load(DATA / f"{tag}.npz") as parent:
        data = dict(archive)
        high = np.flatnonzero(z.real >= parent["ion_threshold"])
    np.testing.assert_equal(data["seed"], seed)
    np.testing.assert_equal(data["z"], z)
    choice = int(data["choice"])
    vectors, cases = responses(z, c, data)
    centers = data["energy"][0]
    at = np.r_[
        np.argmin(abs(z[:, None].real - centers), axis=0),
        high[np.linspace(0, len(high) - 1, 5, dtype=int)],
    ]
    chosen = cases[VARIANTS[choice]][:, at]
    n = len(c)
    x = np.pad(chosen[:n], ((0, len(vectors) - n), (0, 0))) + vectors @ chosen[n:]
    matrices = []
    for j, stream in enumerate((467, 521)):
        with np.load(folder / f"{stream}.npz") as file:
            np.testing.assert_equal(file["digests"], data["digests"][j])
            g = file["moments"] / data["ground_scales"][j]
        np.testing.assert_allclose(
            measure(g, x, z[at]), data["metrics"][j, choice][:, at], rtol=2e-6
        )
        matrices.append(g)
    s, t, k = matrices[0]
    center = z.real.mean()
    q = k - center * (t + t.T) + (center**2 + PENALTY**2) * s
    # Include the actual probes before resolving near dependencies. Measure
    # how much of each one falls outside the retained numerical space.
    b = np.column_stack((np.eye(len(q)), x.real, x.imag))
    metric = b.T @ q @ b
    scales = np.sqrt(metric.diagonal())
    live = scales > 0
    scaled = b[:, live] / scales[live]
    gram = scaled.T @ q @ scaled
    values, eig = linalg.eigh((gram + gram.T) / 2)
    keep = values > 1e-10 * values[-1]
    basis = scaled @ (eig[:, keep] / np.sqrt(values[keep]))
    overlap = basis.T @ s @ basis
    values, eig = linalg.eigh((overlap + overlap.T) / 2)
    keep = values > 1e-12 * values[-1]
    basis = basis @ eig[:, keep]
    delta = x - basis @ linalg.solve(
        basis.T @ q @ basis, basis.T @ q @ x, assume_a="pos"
    )
    omitted = np.sqrt(
        np.maximum(0, (delta.conj() * (q @ delta)).sum(0).real)
        / (x.conj() * (q @ x)).sum(0).real
    )
    print(tag, basis.shape, omitted, flush=True)
    forms = ResponseForms.project(basis, 1, s, t, k)
    solutions = []
    minimum = []
    for i in at:
        target = float(data["metrics"][0, choice, 0, i])
        rho, v = forms.minimum_residual_at_strength(z[i], 0, target, target)
        solutions.append(basis @ v)
        minimum.append(rho)
        print(tag, i, rho, perf_counter() - start, flush=True)
    coeff = np.column_stack(solutions)
    measured = np.stack([measure(g, coeff, z[at]) for g in matrices])
    mass = np.array([g[0, 0, 0] for g in matrices])
    np.testing.assert_allclose(
        measured[0, 0], data["metrics"][0, choice, 0, at], rtol=1e-5
    )
    np.testing.assert_allclose(np.sqrt(measured[0, 1] / mass[0]), minimum, rtol=1e-5)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        at=at,
        z=z[at],
        mass=mass,
        digests=data["digests"],
        rank=basis.shape[1],
        omitted=omitted,
        minimum=minimum,
        coeff=coeff,
        measured=measured,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for name in ("input", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    limit(args.tag, args.input, args.model, args.output)
