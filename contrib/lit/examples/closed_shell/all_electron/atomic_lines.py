# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare dipole poles with atomic observations after fitting the response."""

import argparse

import numpy as np
from audit import DATA, HERE, control
from jaqmc_contrib_lit.atomic_pairs import (
    angular_components,
    pair_fields,
    pair_quadrature,
)
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from scipy import linalg
from scipy.signal import find_peaks

# NIST Handbook level differences from the singlet ground state in cm^-1.
# See atoms.md for the direct measurements and transition assignments.
HARTREE_CM = 219474.63136314
# Be I recommendations from Fuhr and Wiese (2010), Table 3.
BE_STRENGTH = np.array([1.38, 0.00898])
LEVELS = {
    "he": np.array([171134.8970, 186209.3651, 191492.7120]) / HARTREE_CM,
    "be": np.array([42565.35, 60187.34]) / HARTREE_CM,
}


def response_poles(d: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    """Return Ritz poles and dipoles from uniform snapshots on the fit rule."""
    inverse_mass = float(d.get("inverse_mass", 0.0))
    rule = pair_quadrature(int(d["order"]))
    c = d["coefficients"][:, ::20]
    directions = np.column_stack((c.real, c.imag))
    vectors, actions, sources = [], [], []
    for i in range(0, len(rule[0]), 4096):
        start = slice(i, i + 4096)
        r, s, t, weight = rule
        block = (r[start], s[start], t[start], weight[start])
        g, _ = pair_fields(
            block, d["scalar_rates"], 2.0, scalar=True, inverse_mass=inverse_mass
        )
        psi = (g @ d["ground_coefficients"])[:, None]
        sources.append(-angular_components(block, psi, psi).ravel())
        v, w = pair_fields(
            block, d["response_rates"], 2.0, scalar=False, inverse_mass=inverse_mass
        )
        vectors.append(v @ directions)
        actions.append((w - d["ground_energy"] * v) @ directions)
    v, w, source = np.vstack(vectors), np.vstack(actions), np.concatenate(sources)
    scale = np.linalg.norm(v, axis=0)
    s, q = linalg.eigh((v / scale).T @ (v / scale))
    keep = s > s[-1] * 1e-10
    u = q[:, keep] / scale[:, None] / np.sqrt(s[keep])
    h = (v @ u).T @ (w @ u)
    energy, rotation = linalg.eigh(0.5 * (h + h.T))
    dipole = rotation.T @ ((v @ u).T @ source)
    return energy, dipole


def window(d: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    """Return independent group means and the pooled strong relative defect."""
    a = d["metadata"]
    source = a[:, 3] / a[:, 0]
    norm, defect, _ = d["groups"].mean(0)
    return norm, np.sqrt(defect / source.mean())


def report(tag: str) -> None:
    """Print peak and fitted pole measurements with independent diagnostics."""
    atom = tag.split("_")[0]
    with np.load(DATA / f"{tag}.npz") as d:
        omega = d["omega"]
        if atom == "he":
            norm, rho = window(d)
            energies, dipoles = response_poles(d)
            meta = d["grid_metadata"]
            print("Grid max residual", np.sqrt(d["grid"][1].max() * meta[0] / meta[3]))
            print("Ground RMS", np.sqrt(meta[2] / meta[0]))
            x, reference = control(atom)
            np.testing.assert_allclose(omega, x[: len(omega)])
            err = abs(norm / reference[: len(omega)] - 1)
            print("Band mean, max, within 2%", err.mean(), err.max(), sum(err <= 0.02))
            print(
                "Worst group",
                np.sqrt(
                    (
                        d["groups"][:, 1]
                        * d["metadata"][:, 0, None]
                        / d["metadata"][:, 3, None]
                    ).max()
                ),
            )
        else:
            norm, rho = d["signed_lit"][0], d["equation_relative_residual"][0]
            energies, dipoles = d["pooled_energies"], d["pooled_dipoles"][:, 0]
            # A deliberately loose Be strength requirement derived from the
            # lower end of the two reported experimental intervals.
            frequency = LEVELS["be"][0]
            minimum = 1.29 / (2 * frequency * float(d["eta"]) ** 2)
            forms = ResponseForms.project(
                d["pooled_vectors"],
                1,
                d["blind_mean_overlap"],
                d["blind_mean_action"],
                d["blind_mean_squared"],
            )
            floor, _ = forms.minimum_residual_at_strength(
                frequency + 1j * d["eta"],
                0,
                minimum,
                forms.mass[0] / float(d["eta"]) ** 2,
            )
            print("Be trial minimum strength and residual floor", minimum, floor)
        print(
            tag,
            "max residual",
            rho.max(),
            "seconds",
            float(d["seconds"] if atom == "he" else d["total_seconds"]),
        )
        peaks = find_peaks(norm, prominence=10)[0]
        rows = []
        for peak, ref in zip(peaks[: len(LEVELS[atom])], LEVELS[atom], strict=True):
            i = np.argmax(abs(dipoles / (energies - omega[peak] - 1j * d["eta"])))
            e = energies[i]
            rows.append(
                [
                    ref,
                    e,
                    (e - ref) * HARTREE_CM,
                    2 * e * dipoles[i] ** 2,
                    omega[peak],
                    norm[peak],
                    rho[peak],
                ]
            )
        print(np.array(rows))
        np.savetxt(
            HERE / f"{tag}_lines.csv",
            rows,
            delimiter=",",
            comments="",
            header="nist_Ha,pole_Ha,delta_cm_inverse,oscillator_strength,peak_Ha,height,relative_residual",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tags",
        nargs="*",
        default=[
            "he_window",
            "he_window_repeat",
            "he_recoil",
            "he_recoil_repeat",
            "be",
            "be_repeat",
            "be_exp",
        ],
    )
    for name in parser.parse_args().tags:
        report(name)
