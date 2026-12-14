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
from jaqmc_contrib_lit.nes_projection import orthogonal_extension
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_growth import grow_response
from product_solve import build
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


def solve(folder: Path, tag: str, output: Path) -> None:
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

    def read(i: int) -> np.ndarray:
        with np.load(folder / f"{i}.npz") as m:
            np.testing.assert_equal(m["seed"], seed)
            np.testing.assert_equal(m["size"], size)
            np.testing.assert_equal(m["stream"], 353 if i < 4 else 397)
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

    fit = np.mean([read(i) for i in range(4)], axis=0)
    s, t, k = fit
    local = fit[:, :size, :size]
    parent = parent_space(local, z, ends, base, correction)
    stop = int(np.flatnonzero(parent.energy >= z.real[0])[1]) + 1
    diff = parent.energy[:stop] - old[:stop]
    np.testing.assert_allclose(diff, 0, atol=2e-6)
    extra = len(s) - size
    span = np.pad(parent.vectors, ((0, extra), (0, 0)))
    fixed = Ritz(parent.energy[:stop], span[:, :stop], parent.dipoles[:stop])
    locked = locked_projection(fixed, span, s, t, k)
    trial = orthogonal_extension(s, parent.vectors, 1e-7)
    complete = locked_projection(fixed, np.column_stack((span, trial)), s, t, k)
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
        trial_rank=trial.shape[1],
        methods=METHODS,
    )
    adaptive = locked
    continuum = np.flatnonzero(z.real >= threshold)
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
        for added in (np.arange(size, size + waves), np.arange(size + waves, len(s))):
            cols = np.r_[np.arange(size), added]
            block = orthogonal_extension(s[np.ix_(cols, cols)], parent.vectors, 1e-7)
            padded = np.zeros((len(s), block.shape[1]))
            padded[cols] = block
            models.append(
                locked_projection(fixed, np.column_stack((span, padded)), s, t, k)
            )
    out["model_seconds"] = perf_counter() - start
    print(
        tag,
        "frozen energies",
        fixed.energy,
        "added",
        extra,
        out["trial_rank"],
        "pivots",
        z.real[out["indices_0"]],
        z.real[out["indices_1"]],
        flush=True,
    )
    blind = np.stack([read(i) for i in range(4, 12)])
    np.testing.assert_equal(len(set(digests)), 12)
    out.update(digests=digests, field_seconds=seconds, mass=blind[:, 0, 0, 0])
    for name, model in zip(out["methods"], models, strict=True):
        now = perf_counter()
        if name == "constrained":
            forms = ResponseForms.project(model.vectors, 1, *local)
            for gram in forms.overlap, forms.squared:
                gram[:] = (gram + gram.T) / 2
            solution = solve_band(model, forms, z, z.real[-1], limit=128)
            c = np.pad(solution.coefficients, ((0, extra), (0, 0)))
            out["direct"] = solution.direct
        else:
            c = model.vectors @ model.amplitudes(z)[:, :, 0].T
            np.testing.assert_allclose(model.energy[:stop], fixed.energy, atol=1e-10)
        out[f"{name}_solve_seconds"] = perf_counter() - now
        out[f"{name}_energies"] = model.energy
        out[f"{name}_dipoles"] = model.dipoles[:, 0]
        out[f"{name}_fit"] = measure(fit, c, z)
        out[f"{name}_groups"] = groups = np.stack([measure(g, c, z) for g in blind])
        out[f"{name}_optical"] = (blind[:, 0, 0] @ c).imag / z.imag
        y, r = groups.mean(0)
        peak = continuum[np.argmax(y[continuum])]
        out[f"{name}_peak_coefficients"] = c[:, peak]
        print(
            tag,
            name,
            len(model.energy),
            z.real[peak],
            y[peak],
            np.sqrt(r[peak] / np.mean(out["mass"])),
            perf_counter() - now,
            flush=True,
        )
    out["total_seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.input, args.tag, args.output)
