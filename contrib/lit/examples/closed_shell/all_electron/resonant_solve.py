# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Separate pole action errors from the regular part of a driven response."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from jaqmc_contrib_lit.defect import refine_defect
from jaqmc_contrib_lit.mode_fit import relax_modes, restore_metric, transport_modes
from jaqmc_contrib_lit.orbital import Ritz
from resonant_grams import reference
from scipy import linalg
from solve_ions import measure

PENALTY = 0.5
POLES = ("prior", "independent", "poles", "conserved")
CORRECTIONS = {
    "driven": "prior",
    "separate": "poles",
    "joint": "poles",
    "transport": "conserved",
}
VARIANTS = (*POLES, *CORRECTIONS)


def screen(grams: np.ndarray, n: int, center: float) -> tuple[np.ndarray, np.ndarray]:
    """Return independent exchange directions in the penalized center metric."""
    s, t, k = grams[:, n:, n:]
    metric = k - center * (t + t.T) + (PENALTY**2 + center**2) * s
    scale = np.sqrt(metric.diagonal())
    e, v = linalg.eigh(metric / scale[:, None] / scale)
    keep = e > 1e-9 * e[-1]
    trial = np.pad((v[:, keep] / scale[:, None]) / np.sqrt(e[keep]), ((n, 0), (0, 0)))
    return trial, e


def rebuild(old: Ritz, trial: np.ndarray, grams: np.ndarray) -> Ritz:
    """Return the fit using only the exchange layer to represent each mode.

    Regress the previous shape in a shifted action norm, using a physical
    norm penalty on the difference. The neutral overlap is constrained to
    zero. Normalization and energy updates follow the incremental fit.
    """
    s, t, _ = grams
    basis = trial @ linalg.null_space((s[1] @ trial)[None])
    rhs = PENALTY**2 * (basis.T @ s @ old.vectors)
    a, b, d = basis.T @ grams @ basis
    coefs = []
    for j, e in enumerate(old.energy):
        normal = d - e * (b + b.T) + (e**2 + PENALTY**2) * a
        coefs.append(linalg.solve(normal, rhs[:, j], assume_a="pos"))
    return restore_metric(old, basis @ np.column_stack(coefs), s, t, basis).model


def responses(
    z: np.ndarray, c: np.ndarray, model: dict[str, Any]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the raw change of basis and compressed complex solutions."""
    n = len(c)
    vectors = model["vectors"]
    old = model["prior"]
    width = vectors.shape[1]
    modes = len(old.T)
    base = np.pad(c, ((0, width), (0, 0)))
    background = base.copy()
    background[:n] -= old[:n] @ (
        model["dipoles"][0, :, None] / (model["energy"][0, :, None] - z)
    )
    cases = {"prior": base}
    for j, label in enumerate(POLES[1:], 1):
        updated = background.copy()
        start = n + (j - 1) * modes
        updated[start : start + modes] = model["dipoles"][j, :, None] / (
            model["energy"][j, :, None] - z
        )
        cases[label] = updated
    for label, parent in CORRECTIONS.items():
        a = cases[parent].copy()
        lo, hi = model[label + "_block"]
        a[n + lo : n + hi] = model[label + "_coefficients"]
        cases[label] = a
    return vectors, cases


def propose(
    fit: np.ndarray, original: Ritz, c: np.ndarray, z: np.ndarray
) -> dict[str, Any]:
    """Return energy updates, signed fields and nested full-band solves."""
    n = len(c)
    s, t, k = fit
    trial, eig = screen(fit, n, float(z.real.mean()))
    direct = rebuild(original, trial, fit)
    neutral = np.eye(len(s), 2)[:, 1:2]
    change = relax_modes(
        original, trial, neutral, s, t, k, penalty=PENALTY, tolerance=1e-10
    )
    updated = change.model
    anchors = np.eye(len(s), 2)
    locked = relax_modes(
        original, trial, anchors, s, t, k, penalty=PENALTY, tolerance=1e-10
    )
    conserved = transport_modes(original, locked.model.vectors, anchors, s)
    np.testing.assert_allclose(
        s[:2] @ conserved.vectors, s[:2] @ original.vectors, atol=1e-9
    )
    poles = (original, direct, updated, conserved)
    model: dict[str, Any] = dict(
        energy=np.stack([q.energy for q in poles]),
        dipoles=np.stack([q.dipoles[:, 0] for q in poles]),
        prior=original.vectors,
        eigen=eig,
        rank=trial.shape[1],
        movement=change.movement,
    )
    initial = np.pad(c, ((0, len(s) - n), (0, 0)))
    bg = initial - original.vectors @ original.amplitudes(z)[:, :, 0].T
    improved = bg + updated.vectors @ updated.amplitudes(z)[:, :, 0].T
    drive = np.eye(len(s), 1)[:, 0] - updated.vectors @ updated.dipoles[:, 0]
    fixed = bg + conserved.vectors @ conserved.amplitudes(z)[:, :, 0].T
    vectors = np.column_stack((direct.vectors, updated.vectors, conserved.vectors))
    for label, base, source in zip(
        CORRECTIONS,
        (initial, bg, improved, fixed),
        (None, drive, None, None),
        strict=True,
    ):
        steps = list(
            refine_defect(
                base,
                trial,
                s,
                t,
                k,
                z,
                np.arange(0, len(z), 2),
                penalty=PENALTY,
                rounds=3,
                width=6,
                drive=source,
            )
        )
        last = steps[-1]
        left = vectors.shape[1]
        vectors = np.column_stack((vectors, last.directions))
        model[label + "_block"] = np.array([left, vectors.shape[1]])
        model[label + "_coefficients"] = last.amplitudes
        model[label + "_indices"] = np.concatenate([item.indices for item in steps])
        model[label + "_bound"] = last.gain_bound
        np.testing.assert_allclose(s[0] @ last.directions, 0, atol=1e-7)
    model["vectors"] = vectors
    return model


def scores(z: np.ndarray, energy: np.ndarray, metrics: np.ndarray) -> np.ndarray:
    """Return selection scores across the grid and within one width of each pole.

    Use the larger of the relative defect ratio and its value corrected
    for a possible reduction in response intensity. A smaller amplitude
    alone cannot earn a gain.
    """
    even = np.arange(len(z)) % 2 == 0
    norm = metrics[:, 0]
    defect = metrics[:, 1]
    gain = 1 - defect / defect[0] * np.maximum(1, norm[0] / norm)
    bands = [even, *[even & (abs(z.real - e) <= z.imag) for e in energy]]
    return np.stack([gain[:, mask].mean(1) for mask in bands], axis=1)


def solve(tag: str, folder: Path, output: Path) -> None:
    """Fit spectral changes and select a model on a second independent stream."""
    start = perf_counter()
    z, c, _, seed, zero = reference(tag)
    n = len(c)
    with (
        np.load(folder / "467.npz") as train,
        np.load(folder / "521.npz") as tune,
        np.load(DATA / f"{tag}_partition.npz") as ref,
    ):
        for group, key in ((train, "dev"), (tune, "digests")):
            np.testing.assert_equal(group["tag"], tag)
            np.testing.assert_equal(group["z"], z)
            np.testing.assert_equal(group["seed"], seed)
            np.testing.assert_equal(group["base"], n)
            np.testing.assert_equal(group["digests"], ref[key])
        weights = train["weights"]
        np.testing.assert_equal(weights, tune["weights"])
        fit = train["moments"]
        select = tune["moments"]
        hashes = np.stack((train["digests"], tune["digests"]))
        seconds = float(tune["seconds"])
    with np.load(DATA / f"{tag}_modes.npz") as previous:
        count = len(previous["snapshots_energies"])
        v = np.zeros((len(fit[0]), count))
        old = previous["snapshots_vectors"]
        v[: len(old)] = old
        np.testing.assert_equal(v[n:], 0)
        original = Ritz(
            previous["snapshots_energies"], v, previous["snapshots_dipoles"][:, None]
        )
    # The field caches carry the absolute sampling normalization. Paired
    # dipole changes require the same unit ground norm as the parent model.
    scales = np.array([fit[0, 1, 1], select[0, 1, 1]])
    fit /= scales[0]
    select /= scales[1]
    model = propose(fit, original, c, z)
    print(
        tag,
        model["rank"],
        model["energy"],
        model["dipoles"],
        perf_counter() - start,
        flush=True,
    )
    vectors, cases = responses(z, c, model)
    transform = np.column_stack((np.eye(len(v), n), vectors))
    results = []
    path = []
    # Retain the normal equations along the nested source-preserving path
    # so all rounds can be solved again without a configuration cache.
    lo, hi = model["transport_block"]
    for grams in fit, select:
        g = transform.T @ grams @ transform
        metrics = np.stack([measure(g, cases[label], z) for label in VARIANTS])
        np.testing.assert_allclose(
            measure(grams[:, :n, :n], c, z), metrics[0], rtol=1e-6
        )
        results.append(metrics)
        path.append(
            ReducedDefect.from_grams(
                cases["conserved"][: n + lo], g[:, : n + hi, : n + hi], z
            )
        )
        np.testing.assert_allclose(
            path[-1].baseline, metrics[VARIANTS.index("conserved"), 1], rtol=1e-6
        )
    stats = np.stack([scores(z, original.energy, obs) for obs in results])
    # Half of the score is broadband. The other half is shared equally
    # between the two resonant neighborhoods fixed by the parent poles.
    score = 0.5 * (stats[1, :, 0] + stats[1, :, 1:].mean(1))
    choice = int(score.argmax())
    print(tag, stats, VARIANTS[choice], perf_counter() - start, flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        z=z,
        seed=seed,
        zero=zero,
        base=n,
        weights=weights,
        digests=hashes,
        variants=VARIANTS,
        ground_scales=scales,
        metrics=np.stack(results),
        path_grams=np.stack([item.grams for item in path]),
        path_rhs=np.stack([item.rhs for item in path]),
        path_base=np.stack([item.baseline for item in path]),
        scores=stats,
        choice=choice,
        measurement_seconds=seconds,
        seconds=perf_counter() - start,
        **model,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.tag, args.input, args.output)
