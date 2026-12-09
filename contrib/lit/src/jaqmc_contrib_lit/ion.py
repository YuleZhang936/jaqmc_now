# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ab initio residual-ion CI states, transition moments and Slater cofactors."""

from dataclasses import dataclass
from math import comb

import numpy as np
from pyscf import fci, gto, mcscf, mp, scf
from pyscf.fci import cistring

from jaqmc.app.molecule.config import MoleculeConfig
from jaqmc_contrib_lit.config import ChannelConfig
from jaqmc_contrib_lit.ionic_orbitals import confined_jet, one_electron_states


def determinants(
    values: np.ndarray, laps: np.ndarray, occupied: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Slater determinants and traces by multilinearity, also at nodes.

    Returns:
        Values and Laplacians for every walker and orbital occupancy.
    """
    if values.shape[1] == 0:
        return np.ones((len(values), 1)), np.zeros((len(values), 1))
    matrices = values[:, :, occupied].transpose(0, 2, 1, 3).copy()
    second = laps[:, :, occupied].transpose(0, 2, 1, 3)
    if values.shape[1] == 1:
        return matrices[:, :, 0, 0], second[:, :, 0, 0]
    original = matrices.copy()
    result = np.linalg.det(matrices)
    lap = np.zeros_like(result)
    for i in range(values.shape[1]):
        matrices[:, :, i] = second[:, :, i]
        lap += np.linalg.det(matrices)
        matrices[:, :, i] = original[:, :, i]
    return result, lap


@dataclass
class Ion:
    """One spin orientation of a doublet and its spin-reversed partner."""

    molecule: gto.Mole
    mo: np.ndarray
    occupancies: tuple[np.ndarray, np.ndarray]
    ci: np.ndarray
    energies: np.ndarray
    dipole: np.ndarray
    second_moment: np.ndarray
    origin: np.ndarray
    radius: float
    orbital_defect: np.ndarray

    def cofactors(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ion amplitudes and Laplacians for every choice of outgoing electron.

        Returns:
            Ion amplitudes and their spectator-coordinate Laplacians.
        """
        nb, ne, _ = x.shape
        jet = self.molecule.eval_gto("GTOval_sph_deriv2", x.reshape(-1, 3)) @ self.mo
        val, _, lap = confined_jet(
            self.molecule, x.reshape(-1, 3), self.origin, self.radius, jet
        )
        val = val.reshape(nb, ne, -1)
        lap = lap.reshape(nb, ne, -1)
        n = ne // 2
        result, traces = [], []
        for i in range(ne):
            same, opposite = (
                (range(n), range(n, ne)) if i < n else (range(n, ne), range(n))
            )
            rest = [j for j in same if j != i]
            a, la = determinants(
                val[:, opposite], lap[:, opposite], self.occupancies[0]
            )
            b, lb = determinants(val[:, rest], lap[:, rest], self.occupancies[1])
            sign = (-1) ** (n - 1 - i % n)
            ac = np.einsum("bi,kij->bkj", a, self.ci, optimize=True)
            result.append(sign * np.einsum("bkj,bj->bk", ac, b))
            traces.append(
                sign
                * (
                    np.einsum("bi,kij,bj->bk", la, self.ci, b, optimize=True)
                    + np.einsum("bkj,bj->bk", ac, lb)
                )
            )
        return np.stack(result, axis=1), np.stack(traces, axis=1)


def _radial_basis(system: MoleculeConfig, name: str) -> dict:
    """Augment all s shells with tight primitives for the strong residual.

    Returns:
        A PySCF basis dictionary indexed by element symbol.
    """
    basis = {}
    for symbol in {a.symbol for a in system.atoms}:
        shells = gto.basis.load(name, symbol)
        if sum(system.electron_spins) == 2:
            # The analytic cusp supplies the singular slope. Resolve smooth
            # radial and angular variations around every nucleus.
            radial = gto.charge(symbol) ** 2 * np.geomspace(0.003, 180, 19)
            basis[symbol] = [shell for shell in shells if shell[0] >= 2] + [
                [ell, [exponent, 1.0]] for ell in (0, 1) for exponent in radial
            ]
            continue
        # A strong residual probes the nuclear cusp even when the variational
        # energy has converged. Resolve the s tail on successively smaller scales.
        radial = gto.uncontract([shell for shell in shells if shell[0] == 0])
        tight = max(shell[1][0] for shell in radial)
        basis[symbol] = (
            [shell for shell in shells if shell[0] != 0]
            + radial
            + [[0, [tight * 3.5**j, 1.0]] for j in range(1, 6)]
        )
    return basis


def solve_ion(system: MoleculeConfig, cfg: ChannelConfig) -> Ion:
    """Solve the residual doublet and form signed electron-minus-nuclear moments.

    Returns:
        CI coefficients, orbitals, ionic energies and multipole moments.

    Raises:
        ValueError: The matching sphere, CI size or spin sector is incompatible.
    """
    mol = gto.M(
        atom=[(a.symbol, a.coords) for a in system.atoms],
        unit="Bohr",
        charge=system.total_charge + 1,
        spin=1,
        basis=_radial_basis(system, cfg.basis),
        verbose=0,
    )
    origin = np.average(mol.atom_coords(), axis=0, weights=mol.atom_charges())
    rel = mol.atom_coords() - origin
    if np.linalg.norm(rel, axis=1).max() >= cfg.radius / 2:
        raise ValueError(
            "Choose a matching radius greater than twice the nuclear extent"
        )
    if mol.nelectron == 1:
        energies, mo, dip, quad, defect = one_electron_states(
            mol, cfg.roots, origin, cfg.radius
        )
        occ = (np.arange(cfg.roots)[:, None], np.empty((1, 0), int))
        coeff = np.eye(cfg.roots)[:, :, None]
    else:
        energies, mo, occ, coeff, dip, quad = _ionic_ci(mol, cfg, origin)
        defect = np.empty(0)
    for k in range(cfg.roots):
        dip[k, k] -= mol.atom_charges() @ rel
        quad[k, k] -= (rel.T * mol.atom_charges()) @ rel
    return Ion(mol, mo, occ, coeff, energies, dip, quad, origin, cfg.radius, defect)


def _ionic_ci(mol: gto.Mole, cfg: ChannelConfig, origin: np.ndarray) -> tuple:
    """Construct the correlated many-electron ion and its transition moments.

    Returns:
        Energies, orbital coefficients, occupancies, CI vectors and moments.

    Raises:
        RuntimeError: The mean field or CI solution did not converge.
        ValueError: The active space or spin multiplicity is incompatible.
    """
    mf = scf.ROHF(mol).run()
    if not mf.converged:
        raise RuntimeError("Residual-ion ROHF did not converge")
    nmo = min(cfg.active_orbitals, mf.mo_coeff.shape[1])
    na, nb = mol.nelec
    if nmo < na or cfg.roots > comb(nmo, na) * comb(nmo, nb):
        raise ValueError(
            "The active orbital space is too small for the requested ionic states"
        )
    # Select the correlated ion space by natural occupation. Energy-ordered
    # virtuals can discard compact core correlation in ions with a filled 1s shell.
    perturbation = mp.UMP2(mf.to_uhf()).run()
    density = np.sum(perturbation.make_rdm1(ao_repr=True), axis=0)
    dual = mf.get_ovlp() @ mf.mo_coeff
    # Keep low-energy attachment directions for excited ionic roots. Choose
    # remaining virtuals by correlation occupation in the orthogonal complement.
    retained = min(nmo, na + cfg.roots - 1)
    if retained > na:
        # A degenerate virtual level can have any orientation. Keep its full
        # eigenspace before selecting other directions by natural occupation.
        cutoff = mf.mo_energy[retained - 1]
        retained += int(
            np.count_nonzero(
                np.isclose(mf.mo_energy[retained:], cutoff, atol=1e-7, rtol=1e-6)
            )
        )
        if retained > nmo:
            raise ValueError(
                "Increase active_orbitals to include the degenerate virtual shell"
            )
    virtual = dual[:, retained:]
    _, rotation = np.linalg.eigh(virtual.T @ density @ virtual)
    orbitals = np.column_stack(
        (mf.mo_coeff[:, :retained], mf.mo_coeff[:, retained:] @ rotation[:, ::-1])
    )

    mo = orbitals[:, :nmo]
    cas = mcscf.CASCI(mf, nmo, (na, nb), ncore=0)
    cas.fcisolver = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), ss=0.75)
    cas.fcisolver.nroots = cfg.roots
    cas.canonicalization = False
    energies, _, states, *_ = cas.kernel(orbitals)
    if not np.all(cas.converged):
        raise RuntimeError("Residual-ion CI did not converge")
    energies = np.atleast_1d(energies)
    coeff = np.asarray([states] if cfg.roots == 1 else states)
    for c in coeff:
        spin, _ = fci.spin_op.spin_square(c, nmo, (na, nb))
        if abs(spin - 0.75) > 1e-5:
            raise ValueError("Ionic CI selected a non-doublet state")
    occ = tuple(cistring.gen_occslst(range(nmo), n) for n in (na, nb))
    with mol.with_common_orig(origin):
        first = mol.intor("int1e_r", comp=3)
        second = mol.intor("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
    dip = np.empty((cfg.roots, cfg.roots, 3))
    quad = np.empty((cfg.roots, cfg.roots, 3, 3))
    for k, bra in enumerate(coeff):
        for j, ket in enumerate(coeff):
            dm = mo @ fci.direct_spin1.trans_rdm1(bra, ket, nmo, (na, nb)) @ mo.T
            dip[k, j] = np.einsum("ab,iab->i", dm, first)
            quad[k, j] = np.einsum("ab,ijab->ij", dm, second)
    return energies, mo, (occ[0], occ[1]), coeff, dip, quad
