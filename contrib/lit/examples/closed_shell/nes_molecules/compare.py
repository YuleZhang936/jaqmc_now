# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recompute column ablations from single-axis molecular LIT archives."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.nes_projection import action_ordered_projection, nes_projection
from scipy.linalg import eigh
from scipy.signal import find_peaks


def subset(
    data: dict[str, np.ndarray], columns: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the refitted norm and residual using the original blind samples."""
    index = np.ix_(columns, columns)

    def matrices(name: str) -> np.ndarray:
        return np.stack(
            [data[f"{name}_{k}"][index] for k in ("overlap", "action", "squared")]
        )

    s, t, k = (matrices("fit") + matrices("refit")) / 2
    model = action_ordered_projection(
        nes_projection(s, t, 1, float(data["rank_tolerance"])), t, k
    )
    coeff = model.vectors @ (model.dipoles / (model.energy[:, None] - z))
    u = z * coeff
    u[0] += 1
    groups = len(data["source_strength_by_group"])
    s, t, k = np.mean([matrices(f"blind_{i}") for i in range(groups)], axis=0)
    norm = (coeff.conj() * (s @ coeff)).sum(0).real
    defect = (
        (coeff.conj() * (k @ coeff) + u.conj() * (s @ u - 2 * (t @ coeff))).sum(0).real
    )
    return norm, np.sqrt(defect / s[0, 0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--raw", type=Path, help="Unprojected NES matrices for this geometry"
    )
    args = parser.parse_args()
    with np.load(args.spectrum) as archive:
        data = dict(archive)
    if str(data["axes"]) != "z":
        parser.error("Expected a single z-polarized calculation")
    omega = data["omega"]
    z = omega + 1j * data["eta"]
    k = len(data["ground_coefficients"])
    end = 1 + k * (1 + len(data["envelope_scales"]))
    all_columns = np.arange(len(data["pooled_overlap"]))
    output = {"omega_Ha": omega}
    if args.raw:
        with np.load(args.raw) as raw:
            h = raw["raw_hamiltonian"]
            e, c = eigh((h + h.T) / 2, raw["raw_overlap"])
            d = c[:, 1:].T @ raw["raw_dipole"] @ c[:, 0]
            output["raw_NES"] = (abs(d[:, None] / (e[1:, None] - e[0] - z)) ** 2).sum(0)
    for name, columns in (
        ("source_and_states", all_columns[: 1 + k]),
        ("omit_pairs", all_columns[:end]),
        ("omit_stretch", np.r_[all_columns[: 1 + k], all_columns[end:]]),
        ("full", all_columns),
    ):
        norm, residual = subset(data, columns, z)
        output[name] = norm
        output[name + "_rho"] = residual
        peaks = find_peaks(norm, prominence=norm.max() * 0.001)[0]
        print(name, omega[peaks[:3]], norm[peaks[:3]])
    np.testing.assert_allclose(output["full"], data["norm_lit"][0], rtol=1e-4)
    np.testing.assert_allclose(
        output["full_rho"], data["equation_relative_residual"][0], rtol=1e-4
    )
    np.savetxt(
        args.output,
        np.column_stack(list(output.values())),
        header=",".join(output),
        delimiter=",",
        fmt="%.10g",
        comments="",
    )


if __name__ == "__main__":
    main()
