# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Grow a shared response without using validation data to select corrections."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
    orthogonal_extension,
)
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response
from jaqmc_contrib_lit.residual_growth import grow_response
from scipy import linalg
from scipy.signal import find_peaks
from solve_ions import measure


def read_group(folder: Path, index: int, tag: str) -> np.ndarray:
    """Return raw overlap, action and squared-action matrices."""
    with np.load(folder / f"{index}.npz") as group:
        np.testing.assert_equal(str(group["tag"]), tag)
        return np.asarray([group[key] for key in "stk"])


def solve(folder: Path, output: Path, rounds: int = 4) -> None:
    """Store fit trajectories and fresh held-out measurements."""
    start = perf_counter()
    with np.load(folder / "0.npz") as raw:
        tag = str(raw["tag"])
        ends = tuple(int(v) for v in raw["ends"])
    with np.load(DATA / f"{tag}_relaxed_contact.npz") as d:
        z = d["omega"] + 1j * d["eta"]
        original = d["coupled_energies"]
        old_digest = str(d["eval_pool_sha256"])
        seed = int(d["seed"])
    fit = (read_group(folder, 0, tag) + read_group(folder, 1, tag)) / 2
    s, t, k = fit
    n = ends[-1]
    raw_model = nested_projections(s, t, 1, 1e-8, ends)[-1]
    parent = action_ordered_projection(raw_model, t[:n, :n], k[:n, :n])
    np.testing.assert_allclose(parent.energy[:4], original[:4], atol=1e-7)
    trial = orthogonal_extension(s, parent.vectors, 1e-6)
    model = Ritz(
        parent.energy, np.pad(parent.vectors, ((0, len(s) - n), (0, 0))), parent.dipoles
    )
    out = dict(
        tag=tag,
        seed=seed,
        omega=z.real,
        eta=z.imag[0],
        rounds=rounds,
        trial_rank=trial.shape[1],
        width=len(s),
    )
    snapshots = []
    for step in range(rounds + 1):
        prefix = f"step_{step}"
        out[f"{prefix}_energies"] = model.energy
        out[f"{prefix}_dipoles"] = model.dipoles[:, 0]
        snapshots.append(model)
        if step == rounds:
            break
        growth = grow_response(model, trial, s, t, k, z, count=4, peaks=2)
        out[f"{prefix}_pivots"] = growth.indices
        out[f"{prefix}_scores"] = growth.scores
        out[f"{prefix}_corrections"] = growth.corrections
        model, trial = growth.model, growth.remaining
        print(tag, step, "pivots", z.real[growth.indices], flush=True)
    out["growth_seconds"] = perf_counter() - start
    # The solution sequence is now frozen.
    with np.load(folder / "6.npz") as group:
        digest = str(group["digest"])
        np.testing.assert_(digest != old_digest)
    out["eval_pool_sha256"] = digest
    blind = np.asarray([read_group(folder, i, tag) for i in range(2, 7)])
    masses = blind[:, 0, 0, 0]
    out["source_by_group"] = masses
    for step, model in enumerate(snapshots):
        prefix = f"step_{step}"
        # Report the full band before and after growth. Intermediate
        # stages only need small neighborhoods of the first two peaks.
        centers = find_peaks(model.norm(z)[:, 0, 0])[0][:2]
        grid = (
            np.arange(len(z))
            if step in (0, rounds)
            else np.unique(
                np.clip((centers[:, None] + np.arange(-4, 5)).ravel(), 0, len(z) - 1)
            )
        )
        forms = ResponseForms.project(model.vectors, 1, *fit)
        coeff = relax_response(model, forms, z[grid], z.real[-1])[:, :, 0].T
        groups = np.stack([measure(g, coeff, z[grid]) for g in blind])
        norm, defect = groups.mean(0)
        rho = np.sqrt(defect / masses.mean())
        peaks = np.asarray(
            [np.argmax(np.where(abs(grid - j) <= 4, norm, -np.inf)) for j in centers]
        )
        out[f"{prefix}_grid"] = grid
        out[f"{prefix}_peaks"] = grid[peaks]
        out[f"{prefix}_coefficients"] = coeff[:, peaks]
        out[f"{prefix}_by_group"] = groups
        out[f"{prefix}_norm"] = norm
        out[f"{prefix}_rho"] = rho
        out[f"{prefix}_fit"] = measure(fit, coeff, z[grid])
        # A separate two-vector diagnostic tests the sensitivity of pole
        # extraction to the high-energy part of the constrained response.
        idx = np.flatnonzero(model.energy >= z.real[0])[:2]
        shifts = model.energy[idx] + 1j * z.imag[0]
        y = relax_response(model, forms, shifts, z.real[-1])[:, :, 0].T.imag
        h = y.T @ t @ y
        e, r = linalg.eigh((h + h.T) / 2, y.T @ s @ y)
        out[f"{prefix}_snapshot_energy"] = e
        out[f"{prefix}_snapshot_vectors"] = y @ r
        out[f"{prefix}_pole_vectors"] = model.vectors[:, idx]
        out[f"{prefix}_snapshot_dipole"] = r.T @ y.T @ s[:, 0]
        print(
            tag,
            step,
            len(model.energy),
            model.energy[idx],
            2 * model.energy[idx] * model.dipoles[idx, 0] ** 2,
            z.real[grid[peaks]],
            norm[peaks].round(),
            rho[peaks].round(3),
            flush=True,
        )
    out["total_seconds"] = perf_counter() - start
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.input, args.output)
