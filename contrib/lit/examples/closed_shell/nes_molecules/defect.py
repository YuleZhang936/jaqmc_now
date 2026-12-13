# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Archive and recheck the original real-space NES response spaces."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.nes_projection import response_defect
from jaqmc_contrib_lit.orbital import Ritz
from scipy import linalg
from scipy.signal import find_peaks


def archive(source: Path, target: Path) -> None:
    """Keep only the pooled model and averaged validation moments for rechecking."""
    with np.load(source) as a:
        groups = len(a["source_strength_by_group"])
        fields = {
            key: np.mean([a[f"blind_{i}_{key}"] for i in range(groups)], axis=0)
            for key in ("overlap", "action", "squared")
        }
        np.savez_compressed(
            target,
            **fields,
            **{
                k: a[k]
                for k in (
                    "omega",
                    "eta",
                    "norm_lit",
                    "equation_relative_residual",
                    "pooled_energies",
                    "pooled_vectors",
                    "pooled_dipoles",
                    "eval_pool_sha256",
                )
            },
        )


def check(path: Path) -> None:
    """Measure the decomposition and a retrospective least-squares minimum."""
    with np.load(path) as data:
        z = data["omega"] + 1j * data["eta"]
        model = Ritz(
            data["pooled_energies"], data["pooled_vectors"], data["pooled_dipoles"]
        )
        s, t, k = data["overlap"], data["action"], data["squared"]
        diagnostics = response_defect(model, z, s, t, k)
        inside = diagnostics["in_space_residual"][0]
        outside = diagnostics["out_of_space_residual"][0]
        np.testing.assert_allclose(
            np.hypot(inside, outside),
            data["equation_relative_residual"][0],
            rtol=1.0e-5,
            atol=1.0e-9,
        )
        print(path.name, "minimum leakage (Ha)", diagnostics["minimum_action_leakage"])
        print("omega,inside,outside,leakage_floor,best_rho,best_norm")
        u = model.vectors
        su, tu, ku = (u.T @ gram @ u for gram in (s, t, k))
        for i in find_peaks(data["norm_lit"][0], prominence=100)[0][:3]:
            shift = z[i]
            a = ku - shift * tu.T - shift.conjugate() * tu + abs(shift) ** 2 * su
            b = u.T @ (t[0] - shift.conjugate() * s[0])
            c = linalg.solve((a + a.conj().T) / 2, b, assume_a="pos")
            best = np.sqrt(max(0.0, 1 - np.vdot(c, b).real / s[0, 0]))
            print(
                shift.real,
                inside[i],
                outside[i],
                diagnostics["leakage_residual_floor"][0, i],
                best,
                np.vdot(c, su @ c).real,
                sep=",",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.source:
        archive(args.source, args.archive)
    check(args.archive)
