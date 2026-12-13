# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fit the shared product corrections and compare solutions on broad samples."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.band_fit import dress_low_band, project_low_band
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
    orthogonal_extension,
)
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response
from jaqmc_contrib_lit.residual_growth import ground_corrections, grow_response
from joint_response import evaluate
from solve_ions import measure


def equation(
    raw: np.ndarray,
    columns: np.ndarray,
    ground: np.ndarray,
    source: np.ndarray,
    shift: float,
) -> np.ndarray:
    """Return the driven moments for a fixed ground, source and energy zero."""
    # The first response column is replaced by the fitted source.
    a = raw[:, columns][:, :, columns]
    a[:, 0, :] = source @ raw[:, :, columns]
    a[:, :, 0] = raw[:, columns] @ source
    a[:, 0, 0] = source @ raw @ source
    a /= ground @ raw[0] @ ground
    s, t, k = a
    k -= shift * (t + t.T) - shift**2 * s
    t -= shift * s
    return a


def build(
    fit: np.ndarray,
    ends: tuple[int, ...],
    z: np.ndarray,
    name: str,
    out: dict[str, Any],
) -> Ritz:
    """Return the action-ordered response after two residual updates."""
    s, t, k = fit
    size = ends[-1]
    parent = nested_projections(s, t, 1, 1e-8, ends)[-1]
    m = action_ordered_projection(parent, t[:size, :size], k[:size, :size])
    if len(s) == size:
        return m
    trial = orthogonal_extension(s, m.vectors, 1e-7)
    out[f"{name}_trial_rank"] = trial.shape[1]
    m = Ritz(m.energy, np.pad(m.vectors, ((0, len(s) - size), (0, 0))), m.dipoles)
    for i in range(2):
        step = grow_response(m, trial, s, t, k, z, count=4, peaks=2)
        m, trial = step.model, step.remaining
        out[f"{name}_step_{i}_indices"] = step.indices
        out[f"{name}_step_{i}_corrections"] = step.corrections
    return m


def fit_controls(
    folder: Path, source: Path
) -> tuple[dict[str, Any], dict[str, tuple[Ritz, np.ndarray]], np.ndarray]:
    """Fit all controls from the first two groups.

    Returns:
        Metadata, fitted models with their field indices and fitting moments.
    """
    with np.load(folder / "training.npz") as training:
        out: dict[str, Any] = dict(training)
    tag = str(out["tag"])
    ends = tuple(int(i) for i in out["ends"])
    n = ends[-1]
    linear = int(out["linear"])
    width = out["trained"].shape[-1]
    with np.load(source / f"{tag}_joint.npz") as d:
        z = d["omega"] + 1j * d["eta"]
    out.update(omega=z.real, eta=z.imag[0])
    with np.load(folder / "1.npz") as d:
        out["fit_pool_sha256"] = d["digest"]
    raw = np.stack([read_group(folder, i, tag) for i in range(2)])
    fit = raw.mean(0)
    r = linear + 2 * width
    starts = np.array([n, n + r])
    left = n + 2 * r
    length = 1 + linear + width
    idx = np.arange(left, left + length)
    ground_fit = fit[:, idx][:, :, idx]
    updates, rank = ground_corrections(
        ground_fit[0], ground_fit[1], ground_fit[2], tolerance=1e-8
    )
    out["ground_rank"] = rank
    grounds = np.zeros((2, fit.shape[1]))
    sources = grounds.copy()
    grounds[0, left] = 1
    grounds[1, idx] = updates[:, 0]
    sources[:, idx + length] = grounds[:, idx]
    centers = np.sum((sources @ fit[0]) * grounds, axis=1)
    offsets = centers[0] - centers
    sources += offsets[:, None] * grounds
    shifts = np.array([0.0, grounds[1] @ fit[1] @ grounds[1]])
    out.update(grounds=grounds, sources=sources, offsets=offsets, shifts=shifts)
    models: dict[str, tuple[Ritz, np.ndarray]] = {}
    for key, hidden, j in (
        ("parent", None, 0),
        ("radial", 0, 0),
        ("initial", 1, 0),
        ("learned", 2, 0),
        ("updated", 2, 1),
    ):
        cols = np.arange(n)
        if hidden is not None:
            add = np.arange(linear)
            if hidden:
                add = np.r_[add, linear + (hidden - 1) * width + np.arange(width)]
            cols = np.r_[cols, (starts[:, None] + add).ravel()]
        moments = np.mean(
            [equation(g, cols, grounds[j], sources[j], shifts[j]) for g in raw], axis=0
        )
        m = build(moments, ends, z, key, out)
        models[key] = (m, cols)
        out[f"{key}_ground"] = j
        if key in ("parent", "learned", "updated"):
            forms = ResponseForms.project(m.vectors, 1, *moments)
            models[key + "_low"] = (project_low_band(m, moments[1], z.real[-1]), cols)
            models[key + "_dressed"] = (dress_low_band(m, forms, z.real[-1]), cols)
            out[f"{key}_low_ground"] = j
            out[f"{key}_dressed_ground"] = j
        print(tag, key, "poles", m.energy[:3], flush=True)
    return out, models, raw


def solve(folder: Path, source: Path, output: Path) -> None:
    """Check fixed fields and compare the two source choices over the entire grid."""
    start = perf_counter()
    out, models, raw = fit_controls(folder, source)
    tag = str(out["tag"])
    z = out["omega"] + 1j * out["eta"]
    validation = np.stack([read_group(folder, i, tag) for i in range(2, 7)])
    stats, top, values, actions, sources = [], [], [], [], []
    for i in range(2, 7):
        with np.load(folder / f"{i}.npz") as group:
            stats.append(group["sq_stats"])
            top.append(group["top_coordinates"])
            values.append(group["top_values"])
            actions.append(group["top_actions"])
            sources.append(group["top_source"])
            if i == 6:
                out["eval_pool_sha256"] = group["digest"]
                out["train_and_gram_seconds"] = group["seconds"]
    with np.load(source / f"{tag}_joint.npz") as prior:
        np.testing.assert_(out["eval_pool_sha256"] != prior["eval_pool_sha256"])
    np.testing.assert_(out["eval_pool_sha256"] != out["fit_pool_sha256"])
    out.update(
        sq_stats=np.stack(stats),
        top_coordinates=np.stack(top),
        top_values=np.stack(values),
        top_actions=np.stack(actions),
        top_source=np.stack(sources),
    )
    # Reconstruct the frozen wavefunctions from their independently measured
    # real and imaginary components. Source is the first response field.
    eye = np.eye(len(raw[0, 0]))
    probe = eye[:, -4:-2] + 1j * eye[:, -2:]
    out["frozen_by_group"] = np.stack([measure(g, probe, out["z"]) for g in validation])
    np.testing.assert_allclose(
        out["frozen_by_group"][:, 1], out["sq_stats"][:, 0], rtol=1e-8
    )
    out["frozen_source"] = validation[:, 0, 0, 0]
    out["ground_groups"] = np.stack(
        [
            np.diagonal(out["grounds"] @ group @ out["grounds"].T, axis1=-2, axis2=-1)
            for group in validation
        ]
    )
    out["methods"] = np.asarray(list(models))
    for name, (m, cols) in models.items():
        j = int(out[f"{name}_ground"])
        args = cols, out["grounds"][j], out["sources"][j], out["shifts"][j]
        fit = np.mean([equation(g, *args) for g in raw], axis=0)
        blind = np.stack([equation(g, *args) for g in validation])
        lines = np.flatnonzero(m.energy >= z.real[0])[:2]
        poles = m.vectors[:, lines]
        positions = np.argmin(abs(z.real[:, None] - m.energy[lines]), axis=0)
        forms = ResponseForms.project(m.vectors, 1, *fit)
        c = relax_response(m, forms, z[positions], z.real[-1])[:, :, 0].T
        groups = np.stack([measure(g, c, z[positions]) for g in blind])
        mass = blind[:, 0, 0, 0]
        out[f"{name}_columns"] = cols
        out[f"{name}_energies"] = m.energy
        out[f"{name}_dipoles"] = m.dipoles[:, 0]
        out[f"{name}_source_by_group"] = mass
        out[f"{name}_test_indices"] = positions
        out[f"{name}_test_coefficients"] = c
        out[f"{name}_test_groups"] = groups
        out[f"{name}_pole_moments"] = np.stack(
            [
                np.vstack(
                    [np.diag(poles.T @ a @ poles) for a in g] + [poles.T @ g[0, :, 0]]
                )
                for g in blind
            ]
        )
        print(
            tag,
            name,
            "line",
            m.energy[lines],
            2 * m.energy[lines] * m.dipoles[lines, 0] ** 2,
            "rho",
            np.sqrt(groups[:, 1].mean(0) / mass.mean()),
            flush=True,
        )
        if name in ("parent_dressed", "learned_dressed", "updated_dressed"):
            evaluate(name, m, fit, blind, z, out, False)
        if name in ("parent_dressed", "updated_dressed"):
            # The two fixed external strength tests are read only after fitting.
            with np.load(source / f"{tag}_limits.npz") as limits:
                omega = float(limits["omega"])
                lower = float(limits["lower"])
                upper = float(limits["upper"])
            bound = blind.mean(0)
            check = ResponseForms.project(m.vectors, 1, *bound)
            rho, coeff = check.minimum_residual_at_strength(
                omega + 1j * z.imag[0], 0, lower, upper
            )
            norm, defect = measure(
                bound,
                (m.vectors @ coeff)[:, None],
                np.asarray([omega + 1j * z.imag[0]]),
            )[:, 0]
            np.testing.assert_allclose(np.sqrt(defect / mass.mean()), rho, rtol=1e-5)
            np.testing.assert_(lower * (1 - 1e-5) <= norm <= upper * (1 + 1e-5))
            out[f"{name}_floor"] = rho
            out[f"{name}_floor_norm"] = norm
        del blind
    out["solve_seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.input, args.source, args.output)
