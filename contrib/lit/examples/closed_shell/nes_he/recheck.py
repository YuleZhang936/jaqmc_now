# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recompute frozen helium spectra and column ablations from archived matrices."""

from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.nes_projection import action_ordered_projection, nes_projection
from scipy.linalg import eigh
from scipy.signal import find_peaks


def replay(
    data: dict[str, np.ndarray], columns: np.ndarray, z: np.ndarray, *, ordered: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return blind response norms and full residuals for a subset of columns."""
    ix = np.ix_(columns, columns)
    keys = ("overlap", "action", "squared")
    s, t, k = ((data[f"fit_{key}"][ix] + data[f"refit_{key}"][ix]) / 2 for key in keys)
    model = nes_projection(s, t, 1, float(data["rank_tolerance"]))
    if ordered:
        model = action_ordered_projection(model, t, k)
    c = model.vectors @ (model.dipoles / (model.energy[:, None] - z))
    u = c * z
    u[0] += 1
    groups = len(data["source_strength_by_group"])
    s, t, k = (
        np.mean([data[f"blind_{i}_{key}"][ix] for i in range(groups)], axis=0)
        for key in keys
    )
    norm = (c.conj() * (s @ c)).sum(0).real
    residual = (c.conj() * (k @ c) + u.conj() * (s @ u - 2 * (t @ c))).sum(0).real
    return norm, np.sqrt(residual / s[0, 0])


def main() -> None:
    path = Path(__file__).resolve().parent
    with np.load(path / "radial_matrices.npz") as archive:
        data = dict(archive)
    omega = data["omega"]
    z = omega + 1j * data["eta"]
    h = data["raw_hamiltonian"]
    energies, states = eigh((h + h.T) / 2, data["raw_overlap"])
    dipoles = states[:, 1:].T @ data["raw_dipole"] @ states[:, 0]
    raw = (abs(dipoles[:, None] / (energies[1:, None] - energies[0] - z)) ** 2).sum(0)
    first = 1 + len(energies)
    all_columns = np.arange(len(data["fit_overlap"]))
    output = {"omega_Ha": omega, "raw_NES": raw}
    for name, columns in (
        ("radial", all_columns),
        ("symmetric", all_columns),
        ("omit_odd_NES", np.r_[0, all_columns[first:]]),
        ("omit_radial", all_columns[:first]),
    ):
        output[name], output[name + "_rho"] = replay(
            data, columns, z, ordered=name != "symmetric"
        )
    np.testing.assert_allclose(output["radial"], data["norm_lit"][0], rtol=1e-5)
    np.testing.assert_allclose(
        output["radial_rho"], data["equation_relative_residual"][0], rtol=1e-4
    )
    reference = np.genfromtxt(
        path.parent / "frequency_he_10000.csv", names=True, delimiter=","
    )
    np.testing.assert_allclose(omega, reference["omega_Ha"])
    output["reference"] = reference["reference_Lz"]
    for name in ("raw_NES", "radial", "reference"):
        peaks = find_peaks(output[name], prominence=5)[0]
        for i in peaks[omega[peaks] <= 0.895]:
            print(f"{name:10} {omega[i]:.5f} Ha  {output[name][i]:9.2f}")
    np.savetxt(
        path / "radial.csv",
        np.column_stack(list(output.values())),
        header=",".join(output),
        fmt="%.10g",
        delimiter=",",
        comments="",
    )


if __name__ == "__main__":
    main()
