# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Vary the core correlations and radial range on identical fitting samples."""

from typing import Any

import numpy as np
from jaqmc_contrib_lit.band_fit import locked_projection
from jaqmc_contrib_lit.defect import stable_subspace
from jaqmc_contrib_lit.nes_projection import orthogonal_extension
from jaqmc_contrib_lit.orbital import Ritz
from scipy import linalg
from solve_ions import measure


def shell_models(
    fixed: Ritz,
    span: np.ndarray,
    size: int,
    waves: int,
    fit: np.ndarray,
    overlaps: np.ndarray,
    out: dict[str, Any],
) -> dict[str, Ritz]:
    """Return matched vector contractions and two nested exterior extensions."""
    s, t, k = fit
    angular = 0 if len(s) - size == 192 + waves else 2 * waves
    width = waves // 2 if not angular else 3 * waves
    end = size + angular
    np.testing.assert_equal(len(s), end + 192 + 2 * width)
    modes = span
    if angular:
        extra = orthogonal_extension(s[:end, :end], span[:size], 1e-7)
        modes = np.column_stack((modes, np.pad(extra, ((0, len(s) - end), (0, 0)))))
    models = {"parent": locked_projection(fixed, modes, s, t, k)}
    for i, key in enumerate(("compact", "relaxed")):
        indices = np.r_[np.arange(end), end + 96 * i + np.arange(96)]
        trial = orthogonal_extension(s[np.ix_(indices, indices)], modes[:end], 1e-7)
        block = np.zeros((len(s), trial.shape[1]))
        block[indices] = trial
        block, out[key + "_deviation"] = stable_subspace(block, overlaps)
        models[key] = locked_projection(fixed, np.column_stack((modes, block)), s, t, k)
    end += 192
    prior = models["relaxed"].vectors
    shells = []
    for key in ("outer", "unscreened"):
        stop = end + width
        block = orthogonal_extension(s[:stop, :stop], prior[:end], 1e-7)
        block = np.pad(block, ((0, len(s) - stop), (0, 0)))
        shells.append(block)
        grams = np.stack([block.T @ g @ block for g in overlaps])
        out[key + "_spread"] = np.stack([linalg.eigvalsh((g + g.T) / 2) for g in grams])
        model = locked_projection(fixed, np.column_stack((prior, block)), s, t, k)
        models[key] = model
        print(
            out["tag"],
            key,
            "rank",
            len(model.energy),
            "range",
            grams.shape,
            out[key + "_spread"].min(),
            out[key + "_spread"].max(),
            flush=True,
        )
        prior = model.vectors
        end = stop
    # Filter the two shells jointly so cross-shell cancellations are tested.
    # Keep the original pole model if the entire span passes the screen.
    stable, out["shell_deviation"] = stable_subspace(np.column_stack(shells), overlaps)
    print(
        out["tag"],
        "stable shells",
        stable.shape[1],
        "of",
        len(out["shell_deviation"]),
        flush=True,
    )
    models["paired"] = models["unscreened"]
    if stable.shape[1] < len(out["shell_deviation"]):
        basis = np.column_stack((models["relaxed"].vectors, stable))
        models["paired"] = locked_projection(fixed, basis, s, t, k)
    return models


def compressed_measure(
    model: Ritz,
    c: np.ndarray,
    z: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate independent groups on the numerical span of the pole amplitudes.

    Returns:
        Two measured curves for each group, rank and direct check errors.
    """
    a = model.amplitudes(z)[:, :, 0].T
    # Weight high poles so small amplitudes with a large action are retained.
    weight = np.hypot(1, model.energy)
    weighted = weight[:, None] * a
    snapshots = weighted / linalg.norm(weighted, axis=0)
    q, s, _ = linalg.svd(
        np.column_stack((snapshots.real, snapshots.imag)), full_matrices=False
    )
    keep = s > 1e-12 * s[0]
    q = q[:, keep]
    b = q.T @ weighted
    error = np.max(
        linalg.norm(weighted - q @ b, axis=0) / linalg.norm(weighted, axis=0)
    )
    np.testing.assert_(error < 1e-9)
    source = np.eye(len(c), 1)
    raw = np.column_stack((source, model.vectors @ (q / weight[:, None])))
    reduced = np.vstack((np.zeros(len(z)), b))
    points = np.unique(
        np.r_[np.arange(0, len(z), 97), len(z) - 1, np.argmax(linalg.norm(a, axis=0))]
    )
    measured = []
    discrepancy = []
    for g in groups:
        value = measure(raw.T @ (g @ raw), reduced, z)
        exact = measure(g, c[:, points], z[points])
        np.testing.assert_allclose(value[:, points], exact, rtol=2e-6, atol=1e-8)
        discrepancy.append(abs(value[:, points] / exact - 1).max(1))
        measured.append(value)
    return np.stack(measured), np.r_[keep.sum(), error, np.max(discrepancy, axis=0)]


def predict(
    model: Ritz,
    fit: np.ndarray,
    blind: np.ndarray,
    out: dict[str, Any],
) -> None:
    """Extend the spectrum beyond the selection grid with the frozen corrections."""
    z = out["omega"][-1] + 0.00025 * np.arange(121) + 1j * out["eta"]
    initial = model.vectors @ model.amplitudes(z)[:, :, 0].T
    d = out["directions"]
    s, t, k = fit
    v = d.T @ s
    w = d.T @ t
    h = d.T @ t.T
    a = d.T @ k
    rhs = (
        h[:, :1]
        - z.conj() * v[:, :1]
        - (a @ initial)
        + z * (h @ initial)
        + z.conj() * (w @ initial)
        - abs(z) ** 2 * (v @ initial)
    )
    normal = (
        (a @ d)
        - z[:, None, None] * (h @ d)
        - z.conj()[:, None, None] * (w @ d)
        + (abs(z) ** 2 + out["penalty"] ** 2)[:, None, None] * (v @ d)
    )
    coeff = np.linalg.solve(normal, rhs.T[..., None])[:, :, 0].T
    np.testing.assert_allclose(
        coeff[:, 0], out["amplitudes"][:, -1], rtol=1e-5, atol=1e-7
    )
    updated = initial + d @ coeff
    np.testing.assert_allclose(s[0] @ (updated - initial), 0, atol=1e-7)
    out["prediction"] = z.real
    for key, c in (("paired", initial), ("step_3", updated)):
        groups = np.stack([measure(g, c, z) for g in blind])
        np.testing.assert_allclose(
            groups[:, :, 0], out[key + "_groups"][:, :, -1], rtol=2e-6
        )
        out[key + "_prediction"] = groups
        out[key + "_prediction_fit"] = measure(fit, c, z)
