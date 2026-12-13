# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Grow the frozen-source response with electron-resolved pair products."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.band_fit import dress_low_band
from jaqmc_contrib_lit.nes_projection import orthogonal_extension
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_growth import grow_response
from joint_response import evaluate
from product_solve import build, equation
from scipy import linalg
from solve_ions import measure
from source_response import NAMES

METHODS = ("parent", "scalar", "directional")


def check_space(
    name: str, vectors: np.ndarray, matrices: np.ndarray, tag: str, out: dict[str, Any]
) -> None:
    """Split a predicted residual and measure a retrospective strength floor."""
    s, t, k = matrices
    mass = s[0, 0]
    forms = ResponseForms.project(vectors, 1, s, t, k)
    c = out[f"{name}_coefficients"]
    z = out["omega"][out[f"{name}_peaks"]] + 1j * out["eta"]
    sx, ax = s @ c, t @ c
    chol = linalg.cholesky(forms.overlap, lower=True)
    residual = ax - z * sx - s[:, :1]
    inside = linalg.solve_triangular(chol, vectors.T @ residual, lower=True)
    projected = linalg.solve_triangular(chol, vectors.T @ ax, lower=True)
    out_of_space = (c.conj() * (k @ c)).sum(0).real - (abs(projected) ** 2).sum(0)
    split = np.sqrt(np.stack(((abs(inside) ** 2).sum(0), out_of_space)) / mass)
    rho = out[f"{name}_rho"][out[f"{name}_peaks"]]
    np.testing.assert_allclose(np.linalg.norm(split, axis=0), rho, rtol=1e-5)
    out[f"{name}_split"] = split
    with np.load(DATA / f"{tag}_limits.npz") as prior:
        shift = float(prior["omega"]) + 1j * out["eta"]
        lo, hi = float(prior["lower"]), float(prior["upper"])
    floor, coeff = forms.minimum_residual_at_strength(shift, 0, lo, hi)
    value, defect = measure(matrices, (vectors @ coeff)[:, None], np.array([shift]))[
        :, 0
    ]
    np.testing.assert_allclose(floor, np.sqrt(defect / mass), rtol=1e-5)
    np.testing.assert_(lo * (1 - 1e-5) <= value <= hi * (1 + 1e-5))
    out[f"{name}_floor"] = floor
    out[f"{name}_floor_norm"] = value
    print(name, "inside and outside", split, "floor", floor, flush=True)


def solve(
    folder: Path,
    baseline: Path,
    output: Path,
    neutral: str = "products",
    controls: Path | None = None,
) -> None:
    """Compare scalar and directional growth at a common source and rank budget."""
    start = perf_counter()
    with np.load(folder / "0.npz") as g:
        tag = str(g["tag"])
        ends = tuple(int(a) for a in g["ends"])
        sizes = g["local_ends"]
        seed = int(g["seed"])
        zeros = g["zeros"]
    index = NAMES.index(neutral)
    with np.load(baseline) as ref:
        np.testing.assert_equal(tag, str(ref["tag"]))
        np.testing.assert_equal(seed, int(ref["seed"]))
        np.testing.assert_equal(ends, ref["ends"])
        np.testing.assert_array_equal(zeros, ref["zeros"])
        z = ref["omega"] + 1j * ref["eta"]
        shift = float(ref["shifts"][index])
        offset = float(ref["offsets"][index])
        digests = np.r_[ref["stream_353_digests"], ref["stream_359_digests"]]
        expected = ref[f"{neutral}_energies"]
        reference_norm = ref[f"{neutral}_norm"]
        reference_rho = ref[f"{neutral}_rho"]
    base = int(sizes[0])
    n = int(sizes[-1]) + 6
    g0 = np.eye(n)[index - 6]
    phi = np.eye(n)[index - 3] + offset * g0
    out: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        neutral=neutral,
        zeros=zeros,
        shift=shift,
        offset=offset,
        ends=ends,
        local_ends=sizes,
        digests=digests,
        omega=z.real,
        eta=z.imag[0],
    )
    timing = []

    def moments(i: int) -> np.ndarray:
        with np.load(folder / f"{i}.npz") as group:
            np.testing.assert_equal(str(group["digest"]), digests[i])
            np.testing.assert_equal(group["seed"], seed)
            np.testing.assert_equal(group["ends"], ends)
            np.testing.assert_equal(group["local_ends"], sizes)
            np.testing.assert_equal(group["stream"], 353 if i < 4 else 359)
            np.testing.assert_array_equal(group["zeros"], zeros)
            timing.append(float(group["seconds"]))
        return equation(read_group(folder, i, tag), np.arange(n - 6), g0, phi, shift)

    full = np.mean([moments(i) for i in range(4)], axis=0)
    parent = build(full[:, :base, :base], ends, z, "parent", out)
    models = []
    for name, size in zip(METHODS, sizes, strict=True):
        s, t, k = full[:, :size, :size]
        model = parent
        if size > base:
            trial = orthogonal_extension(s, parent.vectors, 1e-7)
            out[f"{name}_trial_rank"] = trial.shape[1]
            model = Ritz(
                parent.energy,
                np.pad(parent.vectors, ((0, size - base), (0, 0))),
                parent.dipoles,
            )
            for j in range(2):
                step = grow_response(model, trial, s, t, k, z, count=4, peaks=2)
                model, trial = step.model, step.remaining
                out[f"{name}_step_{j}_indices"] = step.indices
                out[f"{name}_step_{j}_corrections"] = step.corrections
        forms = ResponseForms.project(model.vectors, 1, s, t, k)
        models.append(dress_low_band(model, forms, z.real[-1]))
    np.testing.assert_allclose(models[0].energy[:2], expected[:2], rtol=1e-5, atol=1e-7)
    methods = list(METHODS)
    widths = list(sizes)
    if controls is not None:
        with np.load(controls) as ctrl:
            np.testing.assert_equal(ctrl["digests"], digests)
            np.testing.assert_equal(ctrl["seed"], seed)
            np.testing.assert_equal(str(ctrl["tag"]), tag)
            correction = ctrl["corrections"].mean(0)
        last = models[-1]
        low = np.flatnonzero(last.energy >= z.real[0])[:2]
        dipoles = last.dipoles.copy()
        dipoles[low, 0] -= np.sign(dipoles[low, 0]) * correction
        out["dipole_correction"] = correction
        methods.append("controlled")
        widths.append(widths[-1])
        models.append(Ritz(last.energy, last.vectors, dipoles))
    evaluation = np.stack([moments(i) for i in range(4, 12)])
    out["group_seconds"] = timing
    out["mass"] = evaluation[:, 0, 0, 0]
    for name, model, size in zip(methods, models, widths, strict=True):
        blind = evaluation[:, :, :size, :size]
        fit = full[:, :size, :size]
        evaluate(name, model, fit, blind, z, out, False, limit=128)
        if name == "parent":
            np.testing.assert_allclose(out["parent_norm"], reference_norm, rtol=1e-4)
            np.testing.assert_allclose(out["parent_rho"], reference_rho, rtol=1e-4)
        poles = out[f"{name}_pole_vectors"]
        out[f"{name}_pole_moments"] = np.stack(
            [
                np.vstack(
                    [np.diag(poles.T @ a @ poles) for a in g] + [poles.T @ g[0, :, 0]]
                )
                for g in blind
            ]
        )
        check_space(name, model.vectors, blind.mean(0), tag, out)
    out["seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neutral", choices=NAMES, default="products")
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    solve(args.input, args.baseline, args.output, args.neutral, args.controls)
