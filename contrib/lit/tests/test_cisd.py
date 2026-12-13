# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent spin-determinant checks of the broadband CISD response."""

from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from jaqmc_contrib_lit.cisd import DipoleMeasure
from jaqmc_contrib_lit.cisd_response import run_cisd, spectrum
from jaqmc_contrib_lit.config import CISDConfig
from pyscf import ao2mo, fci, gto, lib, scf

from jaqmc.app.cli import cli
from jaqmc.app.molecule.config import AtomConfig, MoleculeConfig


@pytest.mark.parametrize("open_shell", [True, False])
def test_response_matches_projected_slater_matrix(open_shell: bool) -> None:
    atoms = [AtomConfig(symbol="H", coords=[0, 0, 0])]
    if open_shell:
        atoms.extend(
            [
                AtomConfig(symbol="H", coords=[0.4, 1.5, 0]),
                AtomConfig(symbol="H", coords=[1.3, -0.4, 0.2]),
            ]
        )
    else:
        atoms.append(AtomConfig(symbol="Li", coords=[0, 0, 3]))
    system = MoleculeConfig(atoms=atoms, s_z=0.5 if open_shell else 0.0)
    opt = CISDConfig(system=system, basis="sto-3g")
    omega = np.array([0.12, 0.21, 0.32])
    eta = 0.01
    with lib.with_omp_threads(1):
        result = run_cisd(opt, omega, (0, 2), eta)
        mol = gto.M(
            atom=[(a.symbol, a.coords) for a in atoms],
            unit="Bohr",
            spin=system.spin_imbalance,
            basis=opt.basis,
            verbose=0,
        )
        hf = scf.RHF(mol).run(conv_tol=1e-12)
        mo = hf.mo_coeff
        n = mo.shape[1]
        spins = system.electron_spins
        # Construct the independent, tiny full-CI matrix only in this test.
        levels = [(fci.cistring.gen_occslst(range(n), s) >= s).sum(1) for s in spins]
        keep = np.flatnonzero((levels[0][:, None] + levels[1]) <= 2)
        size = len(levels[0]) * len(levels[1])
        _, h = fci.direct_spin1.pspace(
            mo.T @ hf.get_hcore() @ mo, ao2mo.kernel(mol, mo), n, spins, np=size
        )
        e, u = np.linalg.eigh(h[np.ix_(keep, keep)])
        assert result["determinant_count"] == len(keep)
        assert result["ground_energy"] == pytest.approx(
            e[0] + mol.energy_nuc(), abs=1e-8
        )
        g = np.zeros(size)
        g[keep] = u[:, 0]
        d = mo.T @ mol.intor("int1e_r", comp=3)[[0, 2]] @ mo
        weights = np.stack(
            [
                (u[:, 1:].T @ fci.direct_spin1.contract_1e(op, g, n, spins)[keep]) ** 2
                for op in d
            ]
        )
        exact = weights @ (1 / ((e[1:, None] - e[0] - omega) ** 2 + eta**2))
        np.testing.assert_allclose(result["signed_lit"], exact, rtol=1e-6, atol=1e-9)


def test_grid_independence_and_extrapolation() -> None:
    opt = CISDConfig(
        basis="aug-cc-pvtz", smaller_basis="aug-cc-pvdz", cardinal=3, continuum=True
    )

    def measure(delta: float) -> DipoleMeasure:
        return DipoleMeasure(
            np.array([0.2 + delta, 0.45 + delta, 0.52 + delta, 0.7 + delta]),
            np.array([[0.3, 0.1], [0.1, 0.05], [0.02, 0.08], [0.03, 0.01]]),
            -1.0,
            0.5 + delta,
            0,
            0,
            0,
            0.0,
        )

    omega = np.linspace(0.19, 0.65, 101)
    big = measure(0.0001)
    small = measure(0.0001 * (3 / 2) ** 4)
    result = spectrum(opt, big, small, omega, 0.003)
    sub = spectrum(opt, big, small, omega[::5], 0.003)
    np.testing.assert_allclose(
        result["adjusted_poles"], measure(0.0).energy, atol=1.0e-12
    )
    np.testing.assert_allclose(
        result["signed_lit"][:, ::5], sub["signed_lit"], rtol=1.0e-9
    )
    np.testing.assert_array_equal(result["continuation_iqr"][:, omega < 0.49], 0.0)
    assert not result["protocol_passed"]
    with pytest.raises(ValueError, match="broadening"):
        spectrum(opt, big, small, omega, 0.0)


def test_checkpoint_free_hydrogen_grid(tmp_path: Path) -> None:
    case = Path(__file__).parents[1] / "examples" / "cisd" / "h.yml"
    with lib.with_omp_threads(1):
        call = CliRunner().invoke(
            cli, ["lit", "run", "--yml", str(case), f"workflow.save_path={tmp_path}"]
        )
    assert call.exit_code == 0, call.output
    with np.load(tmp_path / "lit_spectrum.npz") as a:
        assert a["orbital_lit"].shape == (1, 1201)
        assert abs(a["weighted_sum"][0] - 1.0) < 1e-3
        assert a["omega"][np.argmax(a["signed_lit"][0])] == pytest.approx(0.375)
        assert not a["real_space_validated"]
        assert a["spectrum_nonnegative"]
        assert a["determinant_count"] == a["orbitals"]
