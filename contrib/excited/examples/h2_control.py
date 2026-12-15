# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent finite-basis singlet CI comparison for H2 at 1.4 bohr."""

import csv
import sys

import numpy as np
from pyscf import ao2mo, gto, scf
from scipy.linalg import eigh


def compare(order: str, extra: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Diagonalize symmetric spatial products in the Ag and B1u sectors.

    Returns:
        Ground energy, vertical gaps and longitudinal oscillator strengths.
    """
    shells = gto.basis.load(f"aug-cc-pv{order}z", "H")
    for angular in range(3):
        exps = sorted(shell[-1][0] for shell in shells if shell[0] == angular)
        if len(exps) > 1:
            for k in range(1, extra + 1):
                shells.append([angular, [exps[0] * (exps[0] / exps[1]) ** k, 1.0]])
    mol = gto.M(
        atom="H 0 0 -0.7; H 0 0 0.7",
        unit="Bohr",
        symmetry="D2h",
        basis={"H": shells},
        verbose=0,
        max_memory=3000,
    )
    overlap = mol.intor("int1e_ovlp")
    core = scf.hf.get_hcore(mol)
    orbitals = []
    energies = []
    labels = []
    for sym, block in zip(mol.irrep_id, mol.symm_orb, strict=True):
        s, w = eigh(block.T @ overlap @ block)
        keep = s > 1e-8
        w = block @ w[:, keep] / np.sqrt(s[keep])
        e, u = eigh(w.T @ core @ w)
        orbitals.append(w @ u)
        energies.extend(e)
        labels.extend([sym] * len(e))
    c = np.column_stack(orbitals)
    v = ao2mo.kernel(mol, c, compact=True, max_memory=3000)
    z = c.T @ mol.intor("int1e_r")[2] @ c
    n = c.shape[1]
    a, b = np.tril_indices(n)
    product = np.bitwise_xor(np.array(labels)[a], np.array(labels)[b])

    def pair(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        k = np.maximum(i[:, None], j)
        return k * (k + 1) // 2 + np.minimum(i[:, None], j)

    def sector(sym: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        i, j = a[product == sym], b[product == sym]
        scale = 1 / np.sqrt(1 + (i == j).astype(float))
        h = (
            (v[pair(i, i), pair(j, j)] + v[pair(i, j), pair(j, i)])
            * scale[:, None]
            * scale
        )
        h[np.diag_indices(len(i))] += np.array(energies)[i] + np.array(energies)[j]
        e, q = eigh(h, subset_by_index=(0, count - 1))
        coeff = np.zeros((n, n, count))
        coeff[i, j] = q * scale[:, None] / np.sqrt(2)
        coeff += coeff.transpose(1, 0, 2).copy()
        return e + mol.energy_nuc(), coeff

    g, gs = sector(0, 1)
    ep, ps = sector(5, 2)
    gaps = ep - g[0]
    d = 2 * np.einsum("ab,ac,cbk->k", gs[:, :, 0], z, ps)
    return g[0], gaps, 2 / 3 * gaps * d * d


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("basis", "extra", "ground_Ha", "gap1_Ha", "gap2_Ha", "length1", "length2")
    )
    for order, extra in [("d", 0), ("t", 0), ("t", 1), ("q", 0), ("q", 1), ("q", 2)]:
        energy, gaps, length = compare(order, extra)
        writer.writerow((f"aug-cc-pv{order}z", extra, energy, *gaps, *length))
