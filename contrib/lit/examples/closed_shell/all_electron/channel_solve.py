# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fit a single Hermitian response with additional ionic partial waves."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.band_fit import dress_low_band, locked_projection, solve_band
from jaqmc_contrib_lit.defect import (
    DefectStep,
    corrected_moments,
    refine_defect,
    stable_subspace,
)
from jaqmc_contrib_lit.nes_projection import orthogonal_extension
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_growth import grow_response
from product_solve import build
from shell_models import compressed_measure, predict, shell_models
from solve_ions import measure

METHODS = ("constrained", "locked", "adaptive", "complete")
ABLATIONS = ("angular", "polarization")


def parent_space(
    fit: np.ndarray,
    z: np.ndarray,
    ends: tuple[int, ...],
    base: int,
    correction: np.ndarray,
) -> Ritz:
    """Return the local response with the archived dipole correction."""
    s, t, k = fit
    parent = build(fit[:, :base, :base], ends, z, "parent", {})
    trial = orthogonal_extension(s, parent.vectors, 1e-7)
    columns = np.pad(parent.vectors, ((0, len(s) - base), (0, 0)))
    model = Ritz(parent.energy, columns, parent.dipoles)
    for _ in range(2):
        step = grow_response(model, trial, s, t, k, z, count=4, peaks=2)
        model, trial = step.model, step.remaining
    forms = ResponseForms.project(model.vectors, 1, s, t, k)
    model = dress_low_band(model, forms, z.real[-1])
    low = np.flatnonzero(model.energy >= z.real[0])[:2]
    model.dipoles[low, 0] -= np.sign(model.dipoles[low, 0]) * correction
    return model


def pair_models(
    fixed: Ritz,
    span: np.ndarray,
    size: int,
    waves: int,
    fit: np.ndarray,
    overlaps: np.ndarray,
    out: dict[str, Any],
) -> dict[str, Ritz]:
    """Return exterior and pair models with and without fit stability screening."""
    s, t, k = fit
    angular = len(s) - size - 480
    np.testing.assert_(angular in (0, 2 * waves))
    models = {}
    for name, end in (
        ("axial", size + min(waves, angular)),
        ("higher", size + angular),
    ):
        if name == "higher" and not angular:
            continue
        modes = span
        if end > size:
            extra = orthogonal_extension(s[:end, :end], span[:size], 1e-7)
            modes = np.column_stack((span, np.pad(extra, ((0, len(s) - end), (0, 0)))))
        models[name] = locked_projection(fixed, modes, s, t, k)
    extra = orthogonal_extension(s, modes[: size + angular], 1e-7)
    stable, out["deviation"] = stable_subspace(extra, overlaps)
    for name, block in (("unfiltered", extra), ("paired", stable)):
        models[name] = locked_projection(
            fixed, np.column_stack((modes, block)), s, t, k
        )
    out["stable_rank"] = stable.shape[1]
    out["deviation_limit"] = 0.5
    return models


def pair_refinement(
    model: Ritz,
    base: int,
    size: int,
    fit: np.ndarray,
    z: np.ndarray,
    out: dict[str, Any],
) -> dict[str, DefectStep]:
    """Return nested corrections using unselected local modes and high poles."""
    s, t, k = fit
    u = model.vectors
    # Adding a duplicate prefix lets the overlap projection discard the
    # directions already selected by the original local growth.
    indices = np.r_[np.arange(len(s)), np.arange(base, size)]
    extra = orthogonal_extension(s[np.ix_(indices, indices)], u, 1e-7)
    local = extra[: len(s)].copy()
    local[base:size] += extra[len(s) :]
    local -= u @ (u.T @ s @ local)
    trial = np.column_stack((local, u[:, model.energy > z.real[-1]]))
    c = u @ model.amplitudes(z)[:, :, 0].T
    out.update(trial_rank=trial.shape[1], local_rank=local.shape[1], penalty=1.0)
    solutions = {}
    for i, step in enumerate(
        refine_defect(
            c,
            trial,
            s,
            t,
            k,
            z,
            np.arange(0, len(z), 2),
            penalty=out["penalty"],
            rounds=3,
            width=8,
        ),
        1,
    ):
        name = f"step_{i}"
        delta = step.directions @ step.amplitudes
        solutions[name] = step
        out[f"{name}_indices"] = step.indices
        out[f"{name}_scores"] = step.scores
        out[f"{name}_gain_bound"] = step.gain_bound
        out[f"{name}_source_change"] = s[0] @ delta
        out[f"{name}_movement"] = (delta.conj() * (s @ delta)).sum(0).real
        out["directions"] = step.directions
        out["amplitudes"] = step.amplitudes
        print(name, "pivots", z.real[step.indices], flush=True)
    return solutions


def channel_models(
    parent: Ritz,
    fixed: Ritz,
    span: np.ndarray,
    fit: np.ndarray,
    waves: int,
    z: np.ndarray,
    continuum: np.ndarray,
    out: dict[str, Any],
) -> list[Ritz]:
    """Return the original single-removal models and channel ablations."""
    s, t, k = fit
    size = len(parent.vectors)
    extra = len(s) - size
    out["methods"] = METHODS
    locked = locked_projection(fixed, span, s, t, k)
    trial = orthogonal_extension(s, parent.vectors, 1e-7)
    complete = locked_projection(fixed, np.column_stack((span, trial)), s, t, k)
    out["trial_rank"] = trial.shape[1]
    adaptive = locked
    for i in range(2):
        step = grow_response(adaptive, trial, s, t, k, z[continuum], count=4)
        out[f"indices_{i}"] = continuum[step.indices]
        out[f"corrections_{i}"] = step.corrections
        trial = step.remaining
        adaptive = locked_projection(fixed, step.model.vectors, s, t, k)
    models = [parent, locked, adaptive, complete]
    if extra > 240:
        # Separate long-range angular motion from local changes in the ion.
        np.testing.assert_equal(extra, waves + 240)
        out["methods"] = METHODS + ABLATIONS
        for added in (
            np.arange(size, size + waves),
            np.arange(size + waves, len(s)),
        ):
            cols = np.r_[np.arange(size), added]
            block = orthogonal_extension(s[np.ix_(cols, cols)], parent.vectors, 1e-7)
            padded = np.zeros((len(s), block.shape[1]))
            padded[cols] = block
            models.append(
                locked_projection(fixed, np.column_stack((span, padded)), s, t, k)
            )
    return models


def evaluate(
    models: list[Ritz],
    fixed: Ritz,
    refinements: dict[str, DefectStep],
    fit: np.ndarray,
    blind: np.ndarray,
    z: np.ndarray,
    out: dict[str, Any],
    *,
    compress: bool = False,
) -> None:
    """Measure each model on fitting and independent configurations."""
    continuum = np.flatnonzero(z.real >= out["threshold"])
    initial = np.empty((0, 0))
    for name, model in zip(out["methods"], models, strict=True):
        now = perf_counter()
        if name in refinements:
            step = refinements[name]
            c = initial + step.directions @ step.amplitudes
            groups = np.stack(
                [
                    corrected_moments(
                        initial, moments, step.directions, step.amplitudes, g, z
                    )
                    for moments, g in zip(out["paired_groups"], blind, strict=True)
                ]
            )
        elif name == "constrained":
            size = len(model.vectors)
            forms = ResponseForms.project(model.vectors, 1, *fit[:, :size, :size])
            for gram in forms.overlap, forms.squared:
                gram[:] = (gram + gram.T) / 2
            solution = solve_band(model, forms, z, z.real[-1], limit=128)
            c = np.pad(solution.coefficients, ((0, out["extra"]), (0, 0)))
            out["direct"] = solution.direct
        else:
            c = model.vectors @ model.amplitudes(z)[:, :, 0].T
            at = np.searchsorted(model.energy, fixed.energy)
            np.testing.assert_equal(model.energy[at], fixed.energy)
            np.testing.assert_equal(model.dipoles[at], fixed.dipoles)
        out[f"{name}_energies"] = model.energy
        out[f"{name}_dipoles"] = model.dipoles[:, 0]
        out[f"{name}_fit"] = measure(fit, c, z)
        if name not in refinements:
            if compress:
                groups, out[name + "_compression"] = compressed_measure(
                    model, c, z, blind
                )
            else:
                groups = np.stack([measure(g, c, z) for g in blind])
        if name == "paired":
            initial = c
        out[f"{name}_groups"] = groups
        out[f"{name}_solve_seconds"] = perf_counter() - now
        out[f"{name}_optical"] = (blind[:, 0, 0] @ c).imag / z.imag
        y, r = groups.mean(0)
        peak = continuum[np.argmax(y[continuum])]
        out[f"{name}_peak_coefficients"] = c[:, peak]
        print(
            out["tag"],
            name,
            len(model.energy),
            z.real[peak],
            y[peak],
            np.sqrt(r[peak] / np.mean(out["mass"])),
            perf_counter() - now,
            flush=True,
        )


def solve(
    folder: Path, tag: str, output: Path, *, pairs: bool = False, shells: bool = False
) -> None:
    """Compare constrained, locked and expanded models on held-out scrambles."""
    start = perf_counter()
    with (
        np.load(DATA / f"{tag}_dipole_local.npz") as d,
        np.load(DATA / f"{tag}.npz") as ion,
    ):
        seed = int(d["seed"])
        zero = float(d["zeros"][1] + d["shift"])
        threshold = float(ion["ion_energy"]) - zero
        ends = tuple(int(a) for a in d["ends"])
        waves = 2 * len(ion["ion_momenta"])
        size = int(d["local_ends"][-1])
        base = int(d["local_ends"][0])
        correction = d["dipole_correction"]
        z = d["omega"] + 1j * d["eta"]
        old = d["controlled_energies"]
        previous = d["digests"]
    digests = []
    seconds = []

    validation = 431 if shells else (401 if pairs else 397)

    def read(i: int) -> np.ndarray:
        with np.load(folder / f"{i}.npz") as m:
            np.testing.assert_equal(m["seed"], seed)
            np.testing.assert_equal(m["size"], size)
            np.testing.assert_equal(m["stream"], 353 if i < 4 else validation)
            np.testing.assert_equal(m["count"], 131072 if i < 4 else 65536)
            np.testing.assert_allclose(m["zero"], zero, rtol=0, atol=1e-12)
            digest = str(m["digest"])
            if i < 4:
                np.testing.assert_equal(digest, previous[i])
            else:
                np.testing.assert_(digest not in previous)
            digests.append(digest)
            seconds.append(float(m["seconds"]))
        return read_group(folder, i, tag)

    training = np.stack([read(i) for i in range(4)])
    fit = training.mean(axis=0)
    s = fit[0]
    local = fit[:, :size, :size]
    parent = parent_space(local, z, ends, base, correction)
    stop = int(np.flatnonzero(parent.energy >= z.real[0])[1]) + 1
    diff = parent.energy[:stop] - old[:stop]
    np.testing.assert_allclose(diff, 0, atol=2e-6)
    extra = len(s) - size
    span = np.pad(parent.vectors, ((0, extra), (0, 0)))
    fixed = Ritz(parent.energy[:stop], span[:, :stop], parent.dipoles[:stop])
    out: dict[str, Any] = dict(
        tag=tag,
        seed=seed,
        zero=zero,
        threshold=threshold,
        omega=z.real,
        eta=z.imag[0],
        locked_count=stop,
        fit_gap_change=diff,
        extra=extra,
        validation=validation,
    )
    continuum = np.flatnonzero(z.real >= threshold)
    refinements: dict[str, DefectStep] = {}
    if pairs or shells:
        build_variants = shell_models if shells else pair_models
        variants = build_variants(fixed, span, size, waves, fit, training[:, 0], out)
        paired = variants["paired"]
        refinements = pair_refinement(paired, base, size, fit, z, out)
        out["methods"] = (*variants, *refinements)
        models = [*variants.values(), *([paired] * len(refinements))]
    else:
        models = channel_models(parent, fixed, span, fit, waves, z, continuum, out)
    del training
    out["model_seconds"] = perf_counter() - start
    print(
        tag,
        "frozen energies",
        fixed.energy,
        "added",
        extra,
        out["trial_rank"],
        flush=True,
    )
    blind = np.stack([read(i) for i in range(4, 12)])
    np.testing.assert_equal(len(set(digests)), 12)
    out.update(digests=digests, field_seconds=seconds, mass=blind[:, 0, 0, 0])
    if pairs or shells:
        for name, variant in variants.items():
            # Characterize every low pole, including any spurious intruders.
            poles = variant.vectors[:, variant.energy <= fixed.energy[-1]]
            out[f"{name}_moments"] = np.stack(
                [(poles * (g @ poles)).sum(1) for g in (fit, *blind)]
            )
    evaluate(models, fixed, refinements, fit, blind, z, out, compress=shells)
    if shells:
        predict(variants["paired"], fit, blind, out)
    out["total_seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument(
        "--shells", action="store_true", help="Compare core and radial extensions."
    )
    experiment.add_argument(
        "--pairs",
        action="store_true",
        help="Test active pairs on independent stream 401.",
    )
    args = parser.parse_args()
    solve(args.input, args.tag, args.output, pairs=args.pairs, shells=args.shells)
