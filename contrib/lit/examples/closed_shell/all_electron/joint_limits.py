# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Audit the refined equation at fixed strength on independent measurements."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from atomic_lines import LEVELS
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.nes_projection import nested_projections, orthogonal_extension
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from joint_response import moments
from scipy import linalg
from solve_ions import measure


def compare(folder: Path, source: Path, output: Path) -> None:
    """Measure limits and energy dispersion after fixing the complete fit."""
    with np.load(folder / "6.npz") as raw:
        tag = str(raw["tag"])
        digest = str(raw["digest"])
        zeros = raw["zeros"]
        ends = tuple(int(i) for i in raw["ends"])
    with np.load(source / f"{tag}_joint.npz") as data:
        np.testing.assert_equal(data["eval_pool_sha256"], digest)
        np.testing.assert_equal(data["zeros"], zeros)
        offset = float(data["offsets"][1])
        seed = int(data["seed"])
        eta = float(data["eta"])
        updates = [data[f"refined_step_{i}_corrections"] for i in range(2)]
        added = np.column_stack([v for c in updates for v in (c.real, c.imag)])
        poles = {
            name: data[f"{name}_pole_vectors"]
            for name in ("refined", "refined_hidden", "refined_low")
        }
        peaks = {
            name: (
                data[f"{name}_coefficients"],
                data["omega"][data[f"{name}_peaks"]] + 1j * eta,
                data[f"{name}_rho"][data[f"{name}_peaks"]],
            )
            for name in poles
        }
        mass = data["refined_source_by_group"]
        ranks = [len(data[f"{key}_energies"]) for key in ("refined", "refined_hidden")]
    fit = np.mean(
        [moments(read_group(folder, i, tag), zeros, 1, offset) for i in range(2)],
        axis=0,
    )
    s, t, _ = fit
    parent = nested_projections(s, t, 1, 1e-8, ends)[-1].vectors
    trial = orthogonal_extension(s, parent, 1e-6)
    u = np.pad(parent, ((0, len(s) - len(parent)), (0, 0)))
    extended = np.column_stack((u, added))
    np.testing.assert_equal([u.shape[1], extended.shape[1]], ranks)
    # The reference defines only this retrospective intensity interval.
    if tag.startswith("be"):
        omega = LEVELS["be"][0]
        lower = 1.29 / (2 * omega * eta**2)
        upper = mass.mean() / eta**2
    else:
        omega = 0.131
        lower, upper = 0.98 * 103192, 1.02 * 103192
    z = omega + 1j * eta
    out: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        omega=omega,
        eta=eta,
        lower=lower,
        upper=upper,
        eval_pool_sha256=digest,
    )
    groups = []
    ground = []
    for i in range(2, 7):
        raw = read_group(folder, i, tag)
        ground.append(raw[:, 2, 2])
        groups.append(moments(raw, zeros, 1, offset))
    bound = np.mean(groups, axis=0)
    np.testing.assert_allclose([g[0, 0, 0] for g in groups], mass)
    out["ground"] = np.asarray(ground)
    out["zeros"] = zeros
    for name, v in poles.items():
        n = len(v)
        # Include only the modes of this model in the reported dispersion.
        measures = []
        for g in groups:
            norms, energies, squares = [np.diag(v.T @ m[:n, :n] @ v) for m in g]
            measures.append(np.stack([norms, energies, squares, v.T @ g[0, :n, 0]]))
        out[f"{name}_moments"] = np.stack(measures)
        norm, h, k, d = np.mean(measures, axis=0)
        e = h / norm
        print(
            tag,
            name,
            "Rayleigh",
            e,
            "sigma",
            np.sqrt(k / norm - e**2),
            "dipole squared",
            d**2 / norm,
            flush=True,
        )
    spaces = {"parent": u, "grown": extended, "all": np.column_stack((u, trial))}
    # In these matched architectures each ion contributes two active
    # factors times 304 biases. Apply the same truncation within each half.
    np.testing.assert_equal(len(s) - len(parent), 2 * 608)
    for ion, candidates in zip(
        ("dication", "cation"), np.split(np.arange(len(parent), len(s)), 2), strict=True
    ):
        idx = np.r_[: len(parent), candidates]
        subset = orthogonal_extension(s[np.ix_(idx, idx)], parent, 1e-6)
        padded = np.zeros((len(s), subset.shape[1]))
        padded[idx] = subset
        spaces[ion] = np.column_stack((u, padded))
    for name, basis in spaces.items():
        forms = ResponseForms.project(basis, 1, *bound)
        # Project the actual complex peak solutions in the validation metric.
        # Only the action can escape because both X and the source are retained.
        chol = linalg.cholesky(forms.overlap, lower=True)
        for model, (coeff, shifts, total) in peaks.items():
            retained = "parent" if model == "refined" else "grown"
            if name not in (retained, "all"):
                continue
            x = np.pad(coeff, ((0, len(s) - len(coeff)), (0, 0)))
            sx, ax, kx = [m @ x for m in bound]
            proj = linalg.solve_triangular(
                chol, basis.T @ np.column_stack((ax, sx, bound[0, :, 0])), lower=True
            )
            h, u0, dip = np.split(proj, [len(shifts), 2 * len(shifts)], axis=1)
            np.testing.assert_allclose(np.linalg.norm(dip) ** 2, mass.mean())
            np.testing.assert_allclose(
                (abs(u0) ** 2).sum(0), (x.conj() * sx).sum(0).real
            )
            inside = (abs(h - u0 * shifts - dip) ** 2).sum(0)
            outside = (x.conj() * kx).sum(0).real - (abs(h) ** 2).sum(0)
            split = np.sqrt(np.stack((inside, outside)) / mass.mean())
            np.testing.assert_allclose(np.linalg.norm(split, axis=0), total)
            out[f"{model}_{name}_split"] = split
        rho, c = forms.minimum_residual_at_strength(z, 0, lower, upper)
        value, defect = measure(bound, (basis @ c)[:, None], np.array([z]))[:, 0]
        np.testing.assert_allclose(rho, np.sqrt(defect / mass.mean()), rtol=1e-5)
        np.testing.assert_(lower * (1 - 1e-5) <= value <= upper * (1 + 1e-5))
        out[f"{name}_floor"] = rho
        out[f"{name}_rank"] = basis.shape[1]
        out[f"{name}_strength"] = value
        print(tag, name, basis.shape[1], "floor", rho, flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.input, args.source, args.output)
