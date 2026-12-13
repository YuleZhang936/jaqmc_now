# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare projected and residual-minimizing responses on nested ion spaces."""

import argparse
from pathlib import Path

import numpy as np
from atomic_lines import LEVELS
from audit import DATA
from jaqmc_contrib_lit.nes_projection import (
    action_ordered_projection,
    nested_projections,
)
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from jaqmc_contrib_lit.residual_fit import relax_response
from scipy.signal import find_peaks


def measure(grams: np.ndarray, c: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return squared norms and squared residual norms for one axial response."""
    b = c * z
    b[0] += 1
    s, t, k = grams
    strength = (c.conj() * (s @ c)).sum(axis=0).real
    defect = (c.conj() * (k @ c) + b.conj() * (s @ b - 2 * (t @ c))).sum(axis=0).real
    return np.stack((strength, defect))


def solve(tag: str, folder: Path, output: Path) -> None:
    """Fit only on the first two groups, then evaluate on the last five."""
    with np.load(DATA / f"{tag}.npz") as d:
        width = len(d["pooled_vectors"])
        z = d["omega"] + 1j * d["eta"]
        seed = int(d["seed"])
        old_hash = d["eval_pool_sha256"][0]
        baseline = d["stage_norm"][-1, :, 0]
        original_rho = d["stage_residual"][-1, :, 0]
        tolerance = float(d["rank_tolerance"])
    groups = []
    for i in range(7):
        with np.load(folder / f"{i}.npz") as data:
            groups.append([data[key] for key in "stk"])
            digest = str(data["digest"])
    fit = np.mean(groups[:2], axis=0)
    blind = np.asarray(groups[2:])
    masses = blind[:, 0, 0, 0]
    with np.load(folder / "layout.npz") as layout:
        np.testing.assert_equal(str(layout["tag"]), tag)
        ends = tuple(int(m) for m in layout["ends"])
        np.testing.assert_equal((ends[0], ends[-1]), (width, len(fit[0])))
        if bool(layout["contacts"]):
            np.testing.assert_(digest != old_hash)
        else:
            np.testing.assert_equal(digest, old_hash)
    names = ("fixed", "ionic", "coupled")[: len(ends)]
    models = nested_projections(fit[0], fit[1], 1, tolerance, ends)
    result = dict(
        tag=tag,
        seed=seed,
        omega=z.real,
        eta=z.imag[0],
        eval_pool_sha256=digest,
        source_by_group=masses,
        names=names,
        ends=ends,
    )
    for name, raw, m in zip(names, models, ends, strict=True):
        s, t, k = fit[:, :m, :m]
        model = action_ordered_projection(raw, t, k)
        forms = ResponseForms.project(model.vectors, 1, s, t, k)
        result[f"{name}_energies"] = model.energy
        result[f"{name}_dipoles"] = model.dipoles[:, 0]
        for method, cutoff in (("projected", np.inf), ("relaxed", z[-1].real)):
            prefix = f"{name}_{method}"
            c = relax_response(model, forms, z, cutoff)[:, :, 0].T
            estimates = np.array([measure(g, c, z) for g in blind[:, :, :m, :m]])
            norm, defect = estimates.mean(0)
            rho = np.sqrt(defect / masses.mean())
            idx = find_peaks(norm, prominence=10)[0][:2]
            result[f"{prefix}_by_group"] = estimates
            result[f"{prefix}_norm"] = norm
            result[f"{prefix}_rho"] = rho
            result[f"{prefix}_peaks"] = idx
            result[f"{prefix}_coefficients"] = c[:, idx]
            result[f"{prefix}_fit"] = measure(fit[:, :m, :m], c, z)
            if name == "fixed" and method == "projected" and digest == old_hash:
                np.testing.assert_allclose(norm, baseline, rtol=2e-5)
                np.testing.assert_allclose(rho, original_rho, rtol=2e-5)
            print(
                tag,
                prefix,
                len(model.energy),
                z.real[idx],
                norm[idx].round(),
                rho[idx].round(3),
                rho.max(),
                flush=True,
            )
        # Retrospective feasibility test. The reference never sets a shift
        # or normalization in the preceding coefficient solve.
        validation = ResponseForms.project(
            model.vectors, 1, *blind[:, :, :m, :m].mean(0)
        )
        if tag.startswith("be"):
            omega = LEVELS["be"][0]
            lower = 1.29 / (2 * omega * z.imag[0] ** 2)
            upper = masses.mean() / z.imag[0] ** 2
        else:
            omega, lower, upper = 0.131, 0.98 * 103192, 1.02 * 103192
        floor, _ = validation.minimum_residual_at_strength(
            omega + 1j * z.imag[0], 0, lower, upper
        )
        result[f"{name}_floor"] = floor
        print(tag, "floor", floor, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)


def main() -> None:
    """Analyze one set of seven group matrices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.tag, args.input, args.output)


if __name__ == "__main__":
    main()
