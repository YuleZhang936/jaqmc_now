# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""NES-seeded molecular Krylov response with independent all-electron checks."""

import hashlib
import logging
from collections.abc import Callable
from math import comb, factorial, prod

import jax
import numpy as np
from pyscf import ao2mo, gto, lib, scf
from pyscf.fci import cistring, direct_spin1
from scipy import linalg

from jaqmc_contrib_lit.common import response_statistics
from jaqmc_contrib_lit.config import ResponseConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_projection import ValidationFields
from jaqmc_contrib_lit.nes_sampling import atomic_sobol, molecular_sobol
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.sampling import batched

logger = logging.getLogger(__name__)


def _span(x: np.ndarray, tol: float) -> np.ndarray:
    u, s, _ = linalg.svd(x, full_matrices=False)
    return u[:, s > tol * s[0]]


def krylov_response(
    action: Callable[[np.ndarray], np.ndarray],
    source: np.ndarray,
    seeds: np.ndarray,
    steps: int,
    tolerance: float,
) -> tuple[Ritz, np.ndarray]:
    """Expand the dipoles by block Arnoldi and retain the independent NES directions.

    Returns:
        Projected poles and the unprojected action on their Ritz vectors.

    Raises:
        ValueError: An axis has no resolved source in the orbital space.
    """
    if steps < 1 or np.any(linalg.norm(source, axis=0) < 1e-12):
        raise ValueError("Positive Krylov length and nonzero dipoles are required")
    q = _span(source, np.finfo(float).eps * max(source.shape))

    # A source chain unaffected by noisy NES overlaps preserves its moments.
    # Augment once at the end to retain all projected low-state information.
    def extend(q: np.ndarray, block: np.ndarray, cutoff: float) -> np.ndarray:
        # Reproject *after* normalization. Tiny singular values from a nearly
        # exhausted symmetry sector amplify roundoff in the left vectors.
        r = block - q @ (q.T @ block)
        r -= q @ (q.T @ r)
        u, s, _ = linalg.svd(r, full_matrices=False)
        new = u[:, s > cutoff][:, : len(q) - q.shape[1]]
        if not new.size:
            return new
        new -= q @ (q.T @ new)
        u, s, _ = linalg.svd(new, full_matrices=False)
        return u[:, s > 0.5]

    start = 0
    actions = []
    for step in range(steps):
        w = action(q[:, start:])
        actions.append(w)
        start = q.shape[1]
        if start == len(q) or step + 1 == steps:
            break
        cutoff = np.finfo(float).eps * len(q) * max(1.0, linalg.norm(w))
        new = extend(q, w, cutoff)
        if not new.size:
            break
        q = np.column_stack((q, new))
    if seeds.size and q.shape[1] < len(q):
        extra = extend(q, _span(seeds, tolerance), tolerance)
        if extra.size:
            q = np.column_stack((q, extra))
            actions.append(action(extra))
    aq = np.column_stack(actions)
    h = q.T @ aq
    energy, rotation = linalg.eigh((h + h.T) / 2)
    vectors = q @ rotation
    return Ritz(energy, vectors, vectors.T @ source), aq @ rotation


class MolecularSpace:
    """Orthonormal spin determinants with a common frozen core for both sectors."""

    def __init__(self, net: NESNetwork) -> None:
        opt = net.opt
        basis = {}
        for symbol in sorted({a.symbol for a in opt.system.atoms}):
            shells = gto.basis.load(opt.response_basis or opt.hf_basis, symbol)
            for angular in (0, 1):
                exponents = [
                    row[0]
                    for shell in shells
                    if shell[0] == angular
                    for row in shell[1:]
                ]
                if exponents:
                    for layer in range(opt.diffuse_layers):
                        shells.append(
                            [angular, [min(exponents) / 3 ** (layer + 1), 1.0]]
                        )
            basis[symbol] = shells
        self.mol = gto.M(
            atom=[(a.symbol, a.coords) for a in opt.system.atoms],
            unit="Bohr",
            basis=basis,
            charge=opt.system.total_charge,
            spin=abs(net.spins[0] - net.spins[1]),
            verbose=0,
        )
        hf = scf.RHF(self.mol).run()
        if not hf.converged:
            raise ValueError("Orbital initialization did not converge")
        core = opt.frozen_core
        self.nelec = (net.spins[0] - core, net.spins[1] - core)
        n = opt.active_orbitals or hf.mo_coeff.shape[1] - core
        if n < max(self.nelec) or n + core > hf.mo_coeff.shape[1] or n >= 64:
            raise ValueError(
                "Select enough occupied orbitals with active_orbitals below 64"
            )
        dimension = prod(comb(n, count) for count in self.nelec)
        # Even the two projected NES sectors alone require this much storage.
        if dimension * 2 * net.opt.states * 8 > self.mol.max_memory * 1e6:
            raise MemoryError(
                f"{dimension} determinants exceed the PySCF memory budget for "
                "the NES projection. Reduce active_orbitals or enlarge frozen_core."
            )
        self.norb = n
        self.orbitals = hf.mo_coeff[:, : core + n]
        active = self.orbitals[:, core:]
        frozen = self.orbitals[:, :core]
        dm = 2 * frozen @ frozen.T
        h = hf.get_hcore()
        potential = scf.hf.get_veff(self.mol, dm)
        self.constant = self.mol.energy_nuc() + np.sum(dm * (h + potential / 2))
        one = active.T @ (h + potential) @ active
        eri = ao2mo.kernel(self.mol, active)
        r = self.mol.intor("int1e_r", comp=3)
        self.dipole = -(active.T @ r @ active)
        self.core_center = np.einsum("ij,aij->a", dm, r)
        self.occupations = []
        for spin in self.nelec:
            occ = cistring.gen_occslst(range(n), spin)
            self.occupations.append(
                np.column_stack((np.tile(np.arange(core), (len(occ), 1)), core + occ))
            )
        self.diagonal = direct_spin1.make_hdiag(one, eri, n, self.nelec)
        self.matrix = None
        # Cache small operators only. Large spaces use direct contractions.
        if self.diagonal.size <= 4096:
            _, self.matrix = direct_spin1.pspace(
                one, eri, n, self.nelec, hdiag=self.diagonal, np=self.diagonal.size
            )
        else:
            self.eri = direct_spin1.absorb_h1e(one, eri, n, self.nelec, 0.5)
        self.potential = jax.jit(jax.vmap(net.potential))

    def action(self, x: np.ndarray) -> np.ndarray:
        """Return the electronic Hamiltonian action without the core shift."""
        if self.matrix is not None:
            return self.matrix @ x
        return np.column_stack(
            [direct_spin1.contract_2e(self.eri, v, self.norb, self.nelec) for v in x.T]
        )

    def sources(
        self, ground: np.ndarray, axes: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all-electron position means and centered projected dipoles."""
        dipoles = np.column_stack(
            [
                direct_spin1.contract_1e(self.dipole[i], ground, self.norb, self.nelec)
                for i in axes
            ]
        )
        mean = ground @ dipoles
        return self.core_center[list(axes)] - mean, dipoles - ground[:, None] * mean

    def fields(self, x: np.ndarray, *, kinetic: bool) -> tuple[np.ndarray, np.ndarray]:
        """Return normalized determinants and their all-electron action at x."""
        coords = x.reshape(-1, 3)
        if kinetic:
            ao = self.mol.eval_gto("GTOval_sph_deriv2", coords)
            lap = ((ao[4] + ao[7] + ao[9]) @ self.orbitals).reshape(*x.shape[:2], -1)
            ao = ao[0]
        else:
            ao = self.mol.eval_gto("GTOval_sph", coords)
        mo = (ao @ self.orbitals).reshape(*x.shape[:2], -1)
        v = np.ones((len(x), 1))
        hv = np.asarray(self.potential(x))[:, None] if kinetic else np.zeros_like(v)
        offset = 0
        for occ in self.occupations:
            count = occ.shape[1]
            if not count:
                continue
            sl = slice(offset, offset + count)
            offset += count
            norm = np.sqrt(float(factorial(count)))
            block = mo[:, sl, occ].transpose(0, 2, 1, 3)
            det = block[..., 0, 0] if count == 1 else np.linalg.det(block) / norm
            term = hv[:, :, None] * det[:, None, :]
            if kinetic and count == 1:
                term -= 0.5 * v[:, :, None] * lap[:, sl.start, occ[:, 0]][:, None, :]
            elif kinetic:
                # The Laplacian replaces one electron row at a time, even at nodes.
                for i in range(count):
                    other = block.copy()
                    other[:, :, i, :] = lap[:, sl.start + i, occ]
                    term -= (
                        0.5 * v[:, :, None] * (np.linalg.det(other) / norm)[:, None, :]
                    )
            hv = term.reshape(len(x), -1)
            v = (v[:, :, None] * det[:, None, :]).reshape(len(x), -1)
        return v, hv


def run_krylov(
    net: NESNetwork,
    p: dict,
    opt: ResponseConfig,
    axes: tuple[int, ...],
    z: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    """Solve in a molecular orbital basis and measure residuals in real space.

    Returns:
        Both the finite-basis and the independent real-space spectra and defects.

    Raises:
        ValueError: The projected ground state or a source cannot be resolved.
    """
    space = MolecularSpace(net)
    sample = atomic_sobol if net.opt.integration == "atomic_sobol" else molecular_sobol
    psi = jax.jit(jax.vmap(lambda x: net.frozen_amplitudes(p, x, derivatives=False)))
    n = len(space.diagonal)
    logger.info(
        "Krylov expansion in %d determinants, %d active orbitals", n, space.norb
    )

    def project() -> np.ndarray:
        x, logq = sample(net, rng, opt.fit_samples)
        states, columns = batched(psi, x, opt.batch_size)
        values = np.column_stack((states, columns))
        integral = np.zeros((n, values.shape[1]))
        for i in range(0, len(x), opt.batch_size):
            sl = slice(i, i + opt.batch_size)
            v, _ = space.fields(x[sl], kinetic=False)
            w = np.exp(-logq[sl, None] / 2)
            integral += (v * w).T @ (values[sl] * w)
        return integral / len(x)

    result: dict = dict(
        method="nes_vmc",
        solver="molecular_krylov",
        projection=net.opt.projection,
        electrons=net.spins,
        axis_indices=axes,
        integration=net.opt.integration,
        active_orbitals=space.norb,
        diffuse_layers=net.opt.diffuse_layers,
        frozen_core=net.opt.frozen_core,
        response_basis=net.opt.response_basis or net.opt.hf_basis,
        orbitals=space.orbitals,
        krylov_steps=net.opt.krylov_steps,
        determinant_count=n,
        rank_tolerance=net.opt.rank_tolerance,
    )
    ns = len(axes)
    first, second = project(), project()
    names = ["fit", "refit", "pooled"]
    models = []
    for name, projected in zip(
        names, (first, second, (first + second) / 2), strict=True
    ):
        raw, seeds = np.hsplit(projected, 2)
        initial = _span(raw, net.opt.rank_tolerance)
        if not initial.size:
            raise ValueError("The NES ground sector has zero orbital projection")
        e, u = linalg.eigh(initial.T @ space.action(initial))
        start = initial @ u[:, 0]
        conv, roots, vectors = lib.davidson1(
            lambda xs: space.action(np.column_stack(xs)).T,
            [start],
            space.diagonal,
            tol=1e-13,
            tol_residual=1e-8,
            max_cycle=100,
            lindep=1e-18,
            verbose=0,
        )
        energy, ground = roots[0], vectors[0]

        def shifted(x: np.ndarray, e0: float = energy) -> np.ndarray:
            return space.action(x) - e0 * x

        defect = linalg.norm(shifted(ground[:, None]))
        if not conv[0] or defect > 1e-7:
            raise ValueError(f"Unresolved orbital ground residual {defect:.4g}")
        center, source = space.sources(ground, axes)
        model, action = krylov_response(
            shifted,
            source,
            seeds - ground[:, None] * (ground @ seeds),
            net.opt.krylov_steps,
            net.opt.rank_tolerance,
        )
        amplitude = model.amplitudes(z)
        # Norm of the full determinant-space defect, including the part outside Q.
        outside = action - model.vectors * model.energy
        # A rectangular QR keeps the frequency grid out of determinant-sized
        # work arrays and avoids cancellation in a difference of squared norms.
        missing = model.vectors @ model.dipoles - source
        (r,) = linalg.qr(np.column_stack((outside, missing)), mode="r")
        r = r[: r.shape[1]]
        diff = r[:, :-ns] @ amplitude + r[:, -ns:]
        residual = linalg.norm(diff, axis=1) / linalg.norm(source, axis=0)
        total = energy + space.constant
        result.update(
            {
                f"{name}_nes_projection": projected,
                f"{name}_initial_energies": e + space.constant,
                f"{name}_initial_ground_overlap": abs(ground @ start) ** 2,
                f"{name}_ground": ground,
                f"{name}_ground_energy": total,
                f"{name}_finite_ground_residual": defect,
                f"{name}_energies": model.energy,
                f"{name}_dipoles": model.dipoles,
                f"{name}_vectors": model.vectors,
                f"{name}_projected_lit": (abs(amplitude) ** 2).sum(1).T,
                f"{name}_finite_residual": residual.T,
                f"{name}_center": center,
            }
        )
        logger.info(
            "%s ground %.9f, rank %d, max finite residual %.3g",
            name,
            total,
            len(model.energy),
            residual.max(),
        )
        models.append((ground, center, total, model.vectors, amplitude))
    result.update(ground_energy=total, source_centers=center)
    _validate_response(
        space, opt, axes, z, models, names, lambda n: sample(net, rng, n), result
    )
    return result


def _validate_response(
    space: MolecularSpace,
    opt: ResponseConfig,
    axes: tuple[int, ...],
    z: np.ndarray,
    models: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]],
    names: list[str],
    sample: Callable[[int], tuple[np.ndarray, np.ndarray]],
    result: dict,
) -> None:
    ns = len(axes)
    # The physical source is Dg in real space. Projection of D into the orbital
    # basis must not remove any part of the source from this check.
    digest = hashlib.sha256()
    measurements, strengths, ground_stats = [], [], []
    for group in range(opt.blind_groups):
        x, logq = sample(opt.blind_samples)
        digest.update(x.tobytes())
        blocks: list[list] = [[] for _ in names]
        for i in range(0, len(x), opt.batch_size):
            sl = slice(i, i + opt.batch_size)
            v, w = space.fields(x[sl], kinetic=True)
            scale = np.exp(-logq[sl, None] / 2)
            v *= scale
            w *= scale
            for chunks, (g, center, e0, q, _) in zip(blocks, models, strict=True):
                values = v @ g
                source = (center - x[sl].sum(1)[:, axes]) * values[:, None]
                chunks.append(
                    (values, w @ g - e0 * values, source, v @ q, (w - e0 * v) @ q)
                )
        stats, sources, diagnostics = [], [], []
        for chunks, (_, _, _, _, a) in zip(blocks, models, strict=True):
            gv, gw, phi, vq, wq = (np.concatenate(t) for t in zip(*chunks, strict=True))
            den = gv @ gv
            diagnostics.append([gv @ gw / den, gw @ gw / den, den**2 / np.sum(gv**4)])
            blind = ValidationFields.from_fields(
                np.column_stack((phi, vq)) / np.sqrt(den),
                np.column_stack((np.zeros_like(phi), wq)) / np.sqrt(den),
            )
            stats.append(blind.measure(np.pad(a, ((0, 0), (ns, 0), (0, 0))), z))
            sources.append(np.diag(blind.overlap)[:ns])
        measurements.append(stats)
        strengths.append(sources)
        ground_stats.append(diagnostics)
        logger.info("Krylov blind group %d/%d complete", group + 1, opt.blind_groups)
    data = np.asarray(measurements)
    mass: np.ndarray = np.asarray(strengths)
    result.update(
        response_statistics(
            data[:, :, 0],
            data[:, :, 1],
            mass,
            z,
            names,
            opt.fit_samples,
            opt.blind_samples,
            final_stages=3,
        ),
        eval_pool_sha256=[digest.hexdigest()] * ns,
        stage_source_strength_by_group=mass,
        stage_ground_validation=np.asarray(ground_stats),
        ground_validation_columns=[
            "energy_shift",
            "variance_about_E0",
            "effective_samples",
        ],
    )
