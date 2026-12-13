# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ablate the first correction and measure the best attainable strong residual."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from atomic_lines import LEVELS
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
    orthogonal_extension,
)
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response
from jaqmc_contrib_lit.residual_growth import grow_response
from solve_ions import measure


def compare(folder: Path, source: Path, output: Path) -> None:
    """Compare matched-budget fits and retrospective strength constraints."""
    with np.load(folder / "0.npz") as raw:
        tag = str(raw["tag"])
        ends = tuple(int(v) for v in raw["ends"])
    with np.load(source / f"{tag}_growth.npz") as d:
        z = d["omega"] + 1j * d["eta"]
        digest = str(d["eval_pool_sha256"])
        first = d["step_1_energies"]
        final = d["step_4_energies"]
    fit = (read_group(folder, 0, tag) + read_group(folder, 1, tag)) / 2
    n = ends[-1]
    parent = nested_projections(fit[0], fit[1], 1, 1e-8, ends)[-1]
    parent = action_ordered_projection(parent, fit[1, :n, :n], fit[2, :n, :n])
    names = ("parent", "pairs", "orbitals", "unreserved", "both", "four")
    masks = (
        np.r_[:n],
        np.r_[:n, n + 512 : n + 1024],
        np.r_[: n + 512],
        np.r_[: n + 1024],
        np.r_[: n + 1024],
        np.r_[: n + 1024],
    )
    out: dict[str, Any] = dict(
        tag=tag, names=np.asarray(names), eval_pool_sha256=digest
    )
    spans = {}
    solutions = {}
    for name, mask in zip(names, masks, strict=True):
        s, t, k = fit[:, mask][:, :, mask]
        m = Ritz(
            parent.energy,
            np.pad(parent.vectors, ((0, len(mask) - n), (0, 0))),
            parent.dipoles,
        )
        if name != "parent":
            trial = orthogonal_extension(s, parent.vectors, 1e-6)
            if name == "four":
                spans["all"] = np.column_stack((m.vectors, trial))
            for _ in range(4 if name == "four" else 1):
                step = grow_response(
                    m,
                    trial,
                    s,
                    t,
                    k,
                    z,
                    count=4,
                    peaks=0 if name == "unreserved" else 2,
                )
                m, trial = step.model, step.remaining
                out[f"{name}_pivots"] = step.indices
        if name in ("both", "four"):
            np.testing.assert_allclose(
                m.energy[:4], (first if name == "both" else final)[:4], atol=1e-7
            )
        if name in ("parent", "four"):
            spans[name] = np.pad(m.vectors, ((0, len(fit[0]) - len(mask)), (0, 0)))
        idx = np.flatnonzero(m.energy >= z.real[0])[:2]
        shifts = z[np.argmin(abs(z.real[:, None] - m.energy[idx]), axis=0)]
        c = relax_response(
            m, ResponseForms.project(m.vectors, 1, s, t, k), shifts, z.real[-1]
        )[:, :, 0].T
        full = np.zeros((len(fit[0]), 2), complex)
        full[mask] = c
        solutions[name] = (full, shifts)
        out[f"{name}_shifts"] = shifts
        out[f"{name}_energies"] = m.energy[idx]
        out[f"{name}_strength"] = 2 * m.energy[idx] * m.dipoles[idx, 0] ** 2
    with np.load(folder / "6.npz") as last:
        np.testing.assert_equal(str(last["digest"]), digest)
    blind = np.stack([read_group(folder, i, tag) for i in range(2, 7)])
    mass = blind[:, 0, 0, 0]
    out["source_by_group"] = mass
    for name, (full, shifts) in solutions.items():
        group = np.stack([measure(g, full, shifts) for g in blind])
        out[f"{name}_by_group"] = group
        print(tag, name, np.sqrt(group[:, 1].mean(0) / mass.mean()), flush=True)
    # These external constraints apply only to retrospective bounds.
    if tag.startswith("be"):
        omega = LEVELS["be"][0]
        lower = 1.29 / (2 * omega * z.imag[0] ** 2)
        upper = mass.mean() / z.imag[0] ** 2
    else:
        omega = 0.131
        lower, upper = 0.98 * 103192, 1.02 * 103192
    out.update(omega=omega, eta=z.imag[0], lower=lower, upper=upper)
    validation = blind.mean(0)
    for name, u in spans.items():
        forms = ResponseForms.project(u, 1, *validation)
        shift = omega + 1j * z.imag[0]
        floor, c = forms.minimum_residual_at_strength(shift, 0, lower, upper)
        norm, defect = measure(validation, (u @ c)[:, None], np.array([shift]))[:, 0]
        np.testing.assert_allclose(floor, np.sqrt(defect / mass.mean()), rtol=1e-5)
        np.testing.assert_(lower * (1 - 1e-5) <= norm <= upper * (1 + 1e-5))
        print(tag, name, "floor", u.shape[1], floor, flush=True)
        out[f"{name}_rank"] = u.shape[1]
        out[f"{name}_floor"] = floor
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.input, args.source, args.output)
