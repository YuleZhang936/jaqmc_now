# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fixed-rank spin determinants and dipole spectral measures for molecules."""

import logging
from dataclasses import dataclass
from itertools import combinations
from math import comb
from time import perf_counter

import numpy as np
from pyscf import ao2mo, gto, scf
from scipy import linalg

from jaqmc_contrib_lit.config import CISDConfig

logger = logging.getLogger(__name__)


@dataclass
class DipoleMeasure:
    """A discrete spectral measure in atomic units for each Cartesian source."""

    energy: np.ndarray
    strength: np.ndarray
    ground: float
    threshold: float
    orbitals: int
    determinants: int
    largest_block: int
    seconds: float
    frozen_core: int = 0


def _molecule(opt: CISDConfig, basis_name: str) -> gto.Mole:
    system = opt.system
    atoms = [(a.symbol, a.coords) for a in system.atoms]
    basis = {}
    for symbol in sorted({a.symbol for a in system.atoms}):
        shells = gto.basis.load(basis_name, symbol)
        basis[symbol] = gto.uncontracted_basis(shells) if opt.uncontract else shells
    if opt.diffuse_layers:
        center = np.average(
            [a.coords for a in system.atoms],
            axis=0,
            weights=[a.charge for a in system.atoms],
        )
        extra: list[list] = []
        minimum: dict[int, float] = {}
        for shells in basis.values():
            for angular, *rows in shells:
                for row in rows:
                    minimum[angular] = min(minimum.get(angular, np.inf), row[0])
        for angular in range(opt.diffuse_lmax + 1):
            # The smaller member of a cardinal pair may lack the highest l.
            channel = min(minimum, key=lambda key: (abs(key - angular), key))
            extra.extend(
                [angular, [minimum[channel] / opt.diffuse_ratio**j, 1.0]]
                for j in range(1, opt.diffuse_layers + 1)
            )
        for i, (symbol, xyz) in enumerate(atoms):
            if np.linalg.norm(xyz - center) < 1e-10:
                atoms[i] = (symbol + "1", xyz)
                basis[symbol + "1"] = basis[symbol] + extra
                break
        else:
            atoms.append(("ghost-H", center.tolist()))
            basis["ghost-H"] = extra
    mol = gto.M(
        atom=atoms,
        basis=basis,
        unit="Bohr",
        charge=system.total_charge,
        spin=abs(system.spin_imbalance),
        verbose=0,
        symmetry=True,
        max_memory=opt.max_memory_mb,
    )
    # Only Abelian subgroup labels can be multiplied by bitwise XOR.
    if mol.groupname in ("SO3", "Dooh", "Coov"):
        mol.symmetry_subgroup = "C2v" if mol.groupname == "Coov" else "D2h"
        mol.build(False, False)
    return mol


def _strings(n: int, nocc: int, degree: int) -> list[tuple[int, ...]]:
    occupied = tuple(range(nocc))
    return [
        tuple(i for i in occupied if i not in holes) + particles
        for holes in combinations(occupied, degree)
        for particles in combinations(range(nocc, n), degree)
    ]


def _configurations(n: int, spins: tuple[int, int]) -> np.ndarray:
    # Truncate before forming products. No FCI address table is constructed.
    up, down = spins
    a = [_strings(n, up, k) for k in range(3)]
    b = [_strings(n, down, k) for k in range(3)]
    return np.asarray(
        [
            x + tuple(n + i for i in y)
            for size in range(3)
            for k in range(size + 1)
            for x in a[k]
            for y in b[size - k]
        ],
        dtype=int,
    )


def _links(occ: np.ndarray, degree: int) -> dict:
    # Determinants sharing all spectator spin orbitals contribute a signed
    # one- or two-body matrix element. Each ordered deletion is used once.
    links: dict = {}
    deletions = list(combinations(range(occ.shape[1]), degree))
    for i, row in enumerate(occ.tolist()):
        for holes in deletions:
            key = tuple(x for j, x in enumerate(row) if j not in holes)
            sign = (-1) ** sum(holes)
            links.setdefault(key, []).append((i, sign, *(row[j] for j in holes)))
    return links


def _one_body(occ: np.ndarray, ops: np.ndarray, vector: np.ndarray) -> np.ndarray:
    n = ops.shape[-1]
    out = np.zeros((len(occ), len(ops)))
    for group in _links(occ, 1).values():
        i, s, a = np.asarray(group).T
        # The deleted spin is fixed by the spectator string.
        if np.any(vector[i]):
            mat = ops[:, (a % n)[:, None], a % n]
            out[i] += (mat @ (s * vector[i])).T * s[:, None]
    return out


def _matrix(occ: np.ndarray, h: np.ndarray, eri: np.ndarray) -> np.ndarray:
    n = len(h)
    a = np.zeros((len(occ), len(occ)))
    for group in _links(occ, 1).values():
        i, s, p = np.asarray(group).T
        a[np.ix_(i, i)] += s[:, None] * s * h[(p % n)[:, None], p % n]

    def pair(p: np.ndarray, r: np.ndarray) -> np.ndarray:
        high = np.maximum(p, r)
        return high * (high + 1) // 2 + np.minimum(p, r)

    for group in _links(occ, 2).values():
        i, s, p, q = np.asarray(group).T
        exchange = p[0] // n == q[0] // n
        p, q = p % n, q % n
        for start in range(0, len(i), 128):
            sl = slice(start, start + 128)
            value = eri[pair(p[sl, None], p), pair(q[sl, None], q)]
            if exchange:
                value -= eri[pair(p[sl, None], q), pair(q[sl, None], p)]
            a[np.ix_(i[sl], i)] += s[sl, None] * s * value
    return a


@dataclass
class _SpinBlock:
    # For equal spin populations the reference and dipole source are even
    # under simultaneous exchange of the two ordered spin strings.
    matrix: np.ndarray
    left: np.ndarray
    right: np.ndarray
    factor: np.ndarray

    def expand(self, c: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.left) + np.count_nonzero(self.left != self.right))
        out[self.left] += self.factor * c
        out[self.right] += self.factor * c
        return out

    def project(self, x: np.ndarray) -> np.ndarray:
        return (x[self.left] + x[self.right]) * self.factor[:, None]


def _block(occ: np.ndarray, h: np.ndarray, eri: np.ndarray, paired: bool) -> _SpinBlock:
    a = _matrix(occ, h, eri)
    if not paired:
        idx = np.arange(len(a))
        return _SpinBlock(a, idx, idx, np.full(len(a), 0.5))
    m = len(h)
    half = occ.shape[1] // 2
    addresses = {tuple(row): i for i, row in enumerate(occ.tolist())}
    swap = np.column_stack((occ[:, half:] - m, occ[:, :half] + m))
    partners = np.asarray([addresses[tuple(row)] for row in swap.tolist()])
    left = np.flatnonzero(np.arange(len(a)) <= partners)
    right = partners[left]
    weight = 1 / np.sqrt(1.0 + (left == right))
    reduced = (
        (a[np.ix_(left, left)] + a[np.ix_(left, right)]) * weight * weight[:, None]
    )
    return _SpinBlock(reduced, left, right, weight / np.sqrt(2))


def _sector(
    n: int, spins: tuple[int, int], sym: np.ndarray, limit: int
) -> tuple[np.ndarray, np.ndarray]:
    up, down = spins
    size = sum(
        comb(up, k) * comb(n - up, k) * comb(down, j) * comb(n - down, j)
        for k in range(3)
        for j in range(3 - k)
    )
    if size * sum(spins) * 8 > limit:
        raise MemoryError(f"{size} CISD determinants exceed the configuration budget")
    occ = _configurations(n, spins)
    labels = np.bitwise_xor.reduce(sym[occ % n], axis=1)
    largest = np.bincount(labels).max()
    if 4 * 8 * int(largest) ** 2 > limit:
        raise MemoryError(
            f"Dense CISD sector of size {largest} exceeds the memory budget"
        )
    return occ, labels


def dipole_measure(
    opt: CISDConfig, axes: tuple[int, ...], basis_name: str
) -> DipoleMeasure:
    """Compute a spectrum once, independent of the output grid and broadening.

    Returns:
        Excitation energies, dipole weights, ionization estimate and costs.

    Raises:
        ValueError: The SCF fails or a requested dipole has zero norm.
        MemoryError: The orbital integrals exceed the requested memory budget.
    """
    start = perf_counter()
    mol = _molecule(opt, basis_name)
    mf = scf.RHF(mol)
    # Closely spaced even-tempered shells can make the AO metric singular.
    scf.addons.remove_linear_dep_(mf, threshold=1e-10, lindep=1e-10)
    mf.run(conv_tol=1e-12)
    if not mf.converged:
        raise ValueError("CISD reference SCF did not converge")
    ordered = np.lexsort((mf.mo_energy, -mf.mo_occ))
    core = opt.frozen_core
    if core > min(opt.system.electron_spins) or 2 * core >= mol.nelectron:
        raise ValueError("The frozen core must leave at least one active electron")
    mo = mf.mo_coeff[:, ordered[core:]]
    n = mo.shape[1]
    spins = (max(opt.system.electron_spins), min(opt.system.electron_spins))
    spins = (spins[0] - core, spins[1] - core)
    sym = mf.get_orbsym()[ordered[core:]]
    limit = opt.max_memory_mb * 10**6
    if sum(spins) > 1:
        limit -= 8 * (n * (n + 1) // 2) ** 2
    if limit <= 0:
        raise MemoryError("CISD orbital integrals exceed max_memory_mb")
    occ, labels = _sector(n, spins, sym, limit)
    largest = int(np.bincount(labels).max())
    logger.info(
        "CISD %s: %d orbitals, %d determinants, largest sector %d",
        basis_name,
        n,
        len(occ),
        largest,
    )
    constant = mol.energy_nuc()
    one = mf.get_hcore()
    if core:
        frozen = mf.mo_coeff[:, ordered[:core]]
        dm = 2 * frozen @ frozen.T
        potential = scf.hf.get_veff(mol, dm)
        constant += np.sum(dm * (one + potential / 2))
        one = one + potential
    h = mo.T @ one @ mo
    eri = (
        ao2mo.kernel(mol, mo, compact=True, max_memory=opt.max_memory_mb)
        if sum(spins) > 1
        else np.empty((0, 0))
    )
    dip = -mo.T @ mol.intor("int1e_r", comp=3)[list(axes)] @ mo
    sel = labels == labels[0]
    paired = spins[0] == spins[1]
    initial = _block(occ[sel], h, eri, paired)
    e0, u = linalg.eigh(initial.matrix, subset_by_index=[0, 0], overwrite_a=True)
    ground = np.zeros(len(occ))
    ground[sel] = initial.expand(u[:, 0])
    del initial
    source = _one_body(occ, dip, ground)
    source -= ground[:, None] * (ground @ source)
    masses = linalg.norm(source, axis=0)
    if np.any(masses < 1.0e-10):
        raise ValueError("Unresolved dipole in the selected CISD basis")
    poles = []
    strengths = []
    for label in np.unique(labels):
        idx = labels == label
        if np.all(linalg.norm(source[idx], axis=0) < 1.0e-12 * masses):
            continue
        block = _block(occ[idx], h, eri, paired)
        energy, vec = linalg.eigh(block.matrix, driver="evd", overwrite_a=True)
        poles.append(energy - e0[0])
        strengths.append((vec.T @ block.project(source[idx])) ** 2)
        del block, vec
    # Vertical ionization estimate in the same neutral orbitals. Remove the
    # highest occupied orbital of the reference and allow singles and doubles.
    ion = 0.0
    if sum(spins) > 1:
        alpha, beta = spins
        charged = (alpha - 1, beta) if alpha > beta else (alpha, beta - 1)
        ions, tags = _sector(n, charged, sym, limit)
        ion = linalg.eigvalsh(
            _matrix(ions[tags == tags[0]], h, eri),
            subset_by_index=[0, 0],
            overwrite_a=True,
        )[0]
    energies = np.concatenate(poles)
    order = np.argsort(energies)
    return DipoleMeasure(
        energies[order],
        np.concatenate(strengths)[order],
        e0[0] + constant,
        ion - e0[0],
        n,
        len(occ),
        largest,
        perf_counter() - start,
        core,
    )
