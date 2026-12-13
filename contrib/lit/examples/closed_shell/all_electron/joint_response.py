# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Solve the full band with matched source and response variations."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.band_fit import project_low_band, solve_band
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
    orthogonal_extension,
)
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response
from jaqmc_contrib_lit.residual_growth import grow_response
from scipy.signal import find_peaks
from solve_ions import measure


def moments(
    raw: np.ndarray, zeros: np.ndarray, index: int, offset: float
) -> np.ndarray:
    """Return group moments with the selected source and consistent energy zero."""
    g = 2 * index
    idx = np.r_[g + 1, 2 * len(zeros) : len(raw[0])]
    # A single raw integral contains all ground functions and centered dipoles.
    # Recenter with the fit offset, never with a validation group estimate.
    gram = raw[:, idx, :][:, :, idx].copy()
    gram[:, 0, :] += offset * raw[:, g, idx]
    gram[:, :, 0] += offset * raw[:, idx, g]
    gram[:, 0, 0] += offset**2 * raw[:, g, g]
    gram /= raw[0, g, g]
    s, t, k = gram
    shift = zeros[0] - zeros[index]
    k += shift * (t + t.T) + shift**2 * s
    t += shift * s
    return gram


def evaluate(
    name: str,
    model: Ritz,
    fit: np.ndarray,
    blind: np.ndarray,
    z: np.ndarray,
    out: dict[str, Any],
    benchmark: bool,
    *,
    limit: int = 64,
) -> None:
    """Store unshifted spectra on the entire grid with an exact solver cross-check."""
    forms = ResponseForms.project(model.vectors, 1, *fit)
    # Projection through nearly dependent fields can amplify roundoff in
    # Gram matrices. Both solvers must see the same Hermitian problem.
    # The one-sided action T stays asymmetric by construction.
    for key, gram in (("overlap", forms.overlap), ("squared", forms.squared)):
        out[f"{name}_{key}_skew"] = np.max(abs(gram - gram.T))
        gram[:] = (gram + gram.T) / 2
    start = perf_counter()
    solution = solve_band(model, forms, z, z.real[-1], limit=limit)
    elapsed = perf_counter() - start
    c = solution.coefficients
    out[f"{name}_solver_seconds"] = elapsed
    out[f"{name}_selected"] = solution.indices
    out[f"{name}_direct"] = solution.direct
    out[f"{name}_bound"] = solution.relative_bound
    if benchmark:
        start = perf_counter()
        direct = relax_response(model, forms, z, z.real[-1])[:, :, 0].T
        out[f"{name}_direct_seconds"] = perf_counter() - start
        diff = c - direct
        error = np.sqrt(
            (diff.conj() * (fit[0] @ diff)).sum(0).real
            / (direct.conj() * (fit[0] @ direct)).sum(0).real
        )
        out[f"{name}_direct_error"] = error
        print(
            name,
            "seconds",
            elapsed,
            out[f"{name}_direct_seconds"],
            "error",
            error.max(),
            flush=True,
        )
        np.testing.assert_array_less(error, solution.relative_bound + 2e-8)
    groups = np.stack([measure(g, c, z) for g in blind])
    y, defect = groups.mean(0)
    rho = np.sqrt(defect / blind[:, 0, 0, 0].mean())
    peaks = find_peaks(y, prominence=10)[0][:2]
    idx = np.flatnonzero(model.energy >= z[0].real)[:2]
    out[f"{name}_energies"] = model.energy
    out[f"{name}_dipoles"] = model.dipoles[:, 0]
    out[f"{name}_pole_vectors"] = model.vectors[:, idx]
    out[f"{name}_peaks"] = peaks
    out[f"{name}_coefficients"] = c[:, peaks]
    out[f"{name}_by_group"] = groups
    out[f"{name}_norm"] = y
    out[f"{name}_rho"] = rho
    out[f"{name}_fit"] = measure(fit, c, z)
    print(
        name,
        len(model.energy),
        model.energy[idx],
        2 * model.energy[idx] * model.dipoles[idx, 0] ** 2,
        z.real[peaks],
        y[peaks].round(),
        rho[peaks].round(3),
        rho.max(),
        len(solution.indices),
        len(solution.direct),
        flush=True,
    )


def solve(folder: Path, source: Path, output: Path) -> None:
    """Compare the response on the retained and hidden-derivative spaces."""
    start = perf_counter()
    with np.load(folder / "0.npz") as raw:
        tag = str(raw["tag"])
        ends = tuple(int(v) for v in raw["ends"])
        zeros = raw["zeros"]
        center = float(raw["center"])
        seed = int(raw["seed"])
    with np.load(source / f"{tag}_growth.npz") as previous:
        z = previous["omega"] + 1j * previous["eta"]
        old = previous["step_4_energies"]
        old_digest = str(previous["eval_pool_sha256"])
        np.testing.assert_equal(seed, int(previous["seed"]))
    with np.load(folder / "6.npz") as last, np.load(folder / "1.npz") as first:
        digest = str(last["digest"])
        fit_hash = str(first["digest"])
        np.testing.assert_(digest not in (old_digest, fit_hash))
    out: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        zeros=zeros,
        ends=ends,
        eta=z.imag[0],
        omega=z.real,
        center=center,
        eval_pool_sha256=digest,
        fit_pool_sha256=fit_hash,
    )
    raw_fit = [read_group(folder, i, tag) for i in range(2)]
    offsets = [0.0]
    for j in range(1, len(zeros)):
        # The change in the center is measured on common fit rows.
        offsets.append(
            float(
                np.mean(
                    [
                        g[0, 0, 1] / g[0, 0, 0]
                        - g[0, 2 * j, 2 * j + 1] / g[0, 2 * j, 2 * j]
                        for g in raw_fit
                    ]
                )
            )
        )
    out["offsets"] = offsets
    n = ends[-1]
    for j, offset in enumerate(offsets):
        key = ("original", "refined")[j]
        fit = np.mean([moments(g, zeros, j, offset) for g in raw_fit], axis=0)
        s, t, k = fit
        base = nested_projections(s, t, 1, 1e-8, ends)[-1]
        parent = action_ordered_projection(base, t[:n, :n], k[:n, :n])
        if j == 0:
            np.testing.assert_allclose(parent.energy[:4], old[:4], atol=2e-7)
        trial = orthogonal_extension(s, parent.vectors, 1e-6)
        out[f"{key}_trial_rank"] = trial.shape[1]
        m = Ritz(
            parent.energy,
            np.pad(parent.vectors, ((0, len(s) - n), (0, 0))),
            parent.dipoles,
        )
        for step in range(2):
            growth = grow_response(m, trial, s, t, k, z, count=4, peaks=2)
            m, trial = growth.model, growth.remaining
            out[f"{key}_step_{step}_pivots"] = growth.indices
            out[f"{key}_step_{step}_corrections"] = growth.corrections
            out[f"{key}_step_{step}_scores"] = growth.scores
            print(tag, key, step, z.real[growth.indices], flush=True)
        # All models are now frozen for this source.
        low = project_low_band(m, t, z.real[-1])
        blind = np.stack(
            [moments(read_group(folder, i, tag), zeros, j, offset) for i in range(2, 7)]
        )
        out[f"{key}_source_by_group"] = blind[:, 0, 0, 0]
        evaluate(key, parent, fit[:, :n, :n], blind[:, :, :n, :n], z, out, False)
        evaluate(f"{key}_hidden", m, fit, blind, z, out, False)
        if j == len(zeros) - 1:
            evaluate(f"{key}_low", low, fit, blind, z, out, True)
        del blind
    out["total_seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.input, args.source, args.output)
