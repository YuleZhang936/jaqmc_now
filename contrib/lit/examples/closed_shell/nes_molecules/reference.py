# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent finite-basis dipole checks for the H2 and LiH examples."""

from pathlib import Path

import numpy as np
from pyscf import ao2mo, gto, scf, symm
from scipy.linalg import eigh


def singlets(
    h: np.ndarray, eri: np.ndarray, labels: np.ndarray, symmetry: int, roots: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return energies and symmetric two-electron CI tensors in one irrep."""
    i, j = np.triu_indices(len(h))
    keep = (labels[i] ^ labels[j]) == symmetry
    i, j = i[keep], j[keep]

    def pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        large = np.maximum(a, b)
        return large * (large + 1) // 2 + np.minimum(a, b)

    def matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (
            eri[pair(i[:, None], a), pair(j[:, None], b)]
            + (j[:, None] == b) * h[i[:, None], a]
            + (i[:, None] == a) * h[j[:, None], b]
        )

    factor = 1 / np.sqrt(1.0 + (i == j))
    block = (matrix(i, j) + matrix(j, i)) * factor * factor[:, None]
    energy, rotation = eigh(block, subset_by_index=(0, roots - 1))
    amplitude = np.zeros((roots, len(h), len(h)))
    amplitude[:, i, j] = rotation.T * factor / np.sqrt(2)
    return energy, amplitude + amplitude.transpose(0, 2, 1)


def transitions(
    mol: gto.Mole, axis_irrep: str, roots: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute axial absorption lines with two active electrons.

    Returns:
        Excitation energies, transition moments and the threshold for
        leaving one electron in the same frozen-core orbital space.

    Raises:
        RuntimeError: The molecular Hartree-Fock calculation failed.
    """
    hf = scf.RHF(mol).run()
    if not hf.converged:
        raise RuntimeError("Hartree-Fock did not converge")
    # The lowest doubly occupied orbital in LiH is frozen in both sectors.
    frozen = mol.nelectron // 2 - 1
    core = hf.mo_coeff[:, :frozen]
    orbitals = hf.mo_coeff[:, frozen:]
    h = orbitals.T @ (hf.get_hcore() + hf.get_veff(dm=2 * core @ core.T)) @ orbitals
    dipole = orbitals.T @ mol.intor("int1e_r", comp=3)[2] @ orbitals
    labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, orbitals)
    eri = ao2mo.kernel(mol, orbitals, compact=True)
    irrep = symm.irrep_name2id(mol.groupname, axis_irrep)
    if irrep == 0:
        energies, states = singlets(h, eri, labels, 0, roots + 1)
        energy, ground = energies[0], states[0]
        excited, response = energies[1:], states[1:]
    else:
        e, g = singlets(h, eri, labels, 0, 1)
        energy, ground = e[0], g[0]
        excited, response = singlets(h, eri, labels, irrep, roots)
    moments = 2 * (response * (dipole @ ground)).sum((1, 2))
    return excited - energy, moments, float(np.linalg.eigvalsh(h)[0] - energy)


def spectrum(mol: gto.Mole, omega: np.ndarray, axis_irrep: str) -> np.ndarray:
    """Return a broadened axial spectrum with two active electrons."""
    gaps, moments, _ = transitions(mol, axis_irrep, 30)
    return (moments**2 / ((gaps - omega[:, None]) ** 2 + 0.003**2)).sum(1)


def main() -> None:
    path = Path(__file__).resolve().parent
    h2 = gto.M(
        atom="H 0 0 -0.7; H 0 0 0.7; ghost-He 0 0 0",
        basis={
            "H": "aug-cc-pvqz",
            "ghost-He": [
                [ang, [0.05 / 3**j, 1.0]] for j in range(5) for ang in range(3)
            ],
        },
        symmetry="D2h",
        unit="Bohr",
        verbose=0,
    )
    lih = gto.M(
        atom="Li 0 0 0; H 0 0 3",
        basis="aug-cc-pvdz",
        symmetry="C2v",
        unit="Bohr",
        verbose=0,
    )
    for label, mol, grid, irrep in (
        ("lih", lih, np.linspace(0.05, 0.4, 351), "A1"),
        ("h2", h2, np.linspace(0.4, 0.7, 1201), "B1u"),
    ):
        values = spectrum(mol, grid, irrep)
        np.savetxt(
            path / f"{label}_reference.csv",
            np.column_stack((grid, values)),
            fmt="%.10g",
            delimiter=",",
            header="omega_Ha,CI_Lz",
            comments="",
        )


if __name__ == "__main__":
    main()
