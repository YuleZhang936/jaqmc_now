# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Krylov response identities and real-space checks on a bent open-shell molecule."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.config import NESConfig, ResponseConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_krylov import MolecularSpace, krylov_response, run_krylov
from pyscf import fci, lib, scf

from jaqmc.app.molecule.config import AtomConfig, MoleculeConfig


def test_krylov_source_moments_and_unsampled_residual() -> None:
    rng = np.random.default_rng(78)
    h = rng.normal(size=(15, 15))
    h = (h + h.T) / 2
    phi = rng.normal(size=(15, 2))
    seeds = np.column_stack((phi[:, 0], rng.normal(size=15)))
    z = np.array([0.05 + 0.01j, 0.6 + 0.03j])
    model, w = krylov_response(lambda x: h @ x, phi, seeds, 2, 1e-10)
    assert len(model.energy) == 5
    np.testing.assert_allclose(model.vectors @ model.dipoles, phi, atol=1e-12)
    np.testing.assert_allclose(
        model.vectors @ (model.vectors.T @ seeds), seeds, atol=1e-12
    )
    np.testing.assert_allclose(w, h @ model.vectors, atol=1e-12)
    diff = (w - model.vectors * model.energy) @ model.amplitudes(z)
    assert np.linalg.norm(diff) > 1e-3
    np.testing.assert_allclose(model.vectors.T @ diff, 0, atol=1e-11)
    full, _ = krylov_response(lambda x: h @ x, phi, seeds, 15, 1e-10)
    exact = np.array([np.linalg.solve(h - shift * np.eye(15), phi) for shift in z])
    np.testing.assert_allclose(full.vectors @ full.amplitudes(z), exact, atol=1e-10)
    with pytest.raises(ValueError, match="dipoles"):
        krylov_response(lambda x: h @ x, np.zeros_like(phi), seeds, 1, 1e-6)


def test_bent_open_shell_response_and_full_defect() -> None:
    system = MoleculeConfig(
        atoms=[
            AtomConfig(symbol="H", coords=xyz)
            for xyz in ([0.0, 0.0, 0.0], [1.6, 0.3, 0.0], [0.5, 1.9, 0.2])
        ],
        s_z=0.5,
    )
    opt = NESConfig(
        system=system,
        states=3,
        layers=1,
        width=4,
        integration="molecular_sobol",
        response_basis="sto-3g",
        krylov_steps=9,
    )
    rng = np.random.default_rng(195)
    z = np.array([0.15 + 0.05j, 0.45 + 0.05j])
    with jax.enable_x64(), lib.with_omp_threads(1):
        net = NESNetwork(opt)
        space = MolecularSpace(net)
        expected, _ = fci.FCI(scf.RHF(space.mol).run()).kernel()
        x = rng.normal(size=(3, 3, 3))
        v, w = space.fields(x, kinetic=True)
        flipped, _ = space.fields(x[:, [1, 0, 2]], kinetic=False)
        np.testing.assert_allclose(flipped, -v, atol=1e-13)
        numerical = np.asarray(jax.vmap(net.potential)(jnp.asarray(x)))[:, None] * v
        eps = 2.0e-4
        for d in np.eye(9).reshape(9, 3, 3):
            plus, _ = space.fields(x + d * eps, kinetic=False)
            minus, _ = space.fields(x - d * eps, kinetic=False)
            numerical -= 0.5 * (plus + minus - 2 * v) / eps**2
        np.testing.assert_allclose(numerical, w, atol=2e-8)
        result = run_krylov(
            net,
            net.initialize(rng),
            ResponseConfig(
                fit_samples=512, blind_groups=2, blind_samples=256, batch_size=128
            ),
            (0, 1),
            z,
            rng,
        )
    assert result["ground_energy"] == pytest.approx(expected, abs=1e-9)
    assert result["pooled_finite_residual"].max() < 1e-10
    assert result["equation_relative_residual"].min() > 0.01
    assert not result["protocol_passed"]
    assert result["signed_lit"].shape == (2, 2)
