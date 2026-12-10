# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Checks of signed orbital derivatives on native FermiNet checkpoints."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.orbital import OrbitalBasis

from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow


@pytest.mark.parametrize("system", ["He", "Be"])
def test_orbital_tangents_match_native_checkpoint(system: str) -> None:
    wf = MoleculeTrainWorkflow.from_config(
        [
            {
                "system": {"module": "atom", "symbol": system},
                "wf": {
                    "ndets": 2,
                    "hidden_dims_single": [8, 8],
                    "hidden_dims_double": [4, 4],
                },
            }
        ]
    )
    parent = wf.system() if callable(wf.system) else wf.system
    wf.wf.nspins = parent.electron_spins
    rng = np.random.default_rng(219)
    with jax.enable_x64():
        x = jnp.asarray(rng.normal(size=(sum(parent.electron_spins), 3)))
        data = MoleculeData(
            electrons=x,
            atoms=jnp.zeros((1, 3)),
            charges=jnp.array([parent.atoms[0].charge]),
        )
        params = jax.tree.map(
            lambda v: v.astype(jnp.float64), wf.wf.init_params(data, jax.random.key(9))
        )
        ground = Ground(parent, wf.wf, data, params, -1.0, 0)
        net = OrbitalBasis(ground)
        cols = net.columns(x)
        orbital = params["params"]["orbital_layer"]
        kernels = jax.tree.leaves(orbital)
        directions = jax.tree.map(
            lambda v: jnp.asarray(rng.normal(size=v.shape)), orbital
        )
        flat = jnp.concatenate([v.ravel() for v in jax.tree.leaves(directions)])
        tangent = cols[net.ndet :].reshape((len(kernels), *kernels[0].shape))
        np.testing.assert_allclose(
            jnp.einsum("sfdp,sfdp->dp", jnp.stack(kernels), tangent),
            jnp.broadcast_to(cols[: net.ndet, None], (net.ndet, len(x))),
            atol=1e-12,
        )

        def native(t: float, y: jax.Array) -> jax.Array:
            changed = {
                **params,
                "params": {
                    **params["params"],
                    "orbital_layer": jax.tree.map(
                        lambda a, b: a + t * b, orbital, directions
                    ),
                },
            }
            return Ground(parent, wf.wf, data, changed, -1.0, 0).amplitude(y)

        from jaqmc_contrib_lit.orbital_learning import ColumnBank

        seed = np.column_stack((flat, -2 * flat))
        bank = ColumnBank(net, 2, False)
        lengths = np.geomspace(1, 50, 4)
        trained = bank.initialize(seed, lengths, 1, rng)
        np.testing.assert_allclose(
            bank.values(trained, x), cols[net.ndet :] @ seed, rtol=1e-10, atol=1e-13
        )
        radial = ColumnBank(net, 2, True)
        p = radial.initialize(None, lengths, 1, rng)
        rval = radial.values(p, x)
        assert np.isfinite(rval).all() and np.linalg.norm(rval) > 1e-14
        if system == "Be":
            np.testing.assert_allclose(
                radial.values(p, x.at[:2].set(x[:2][::-1])), -rval, atol=1e-12
            )
        dx = 2e-5
        center = jnp.array([0.2, -0.3, 0.1])
        v, av = net.field(x, center)
        weight = jnp.asarray(rng.normal(size=len(v)) + 1j * rng.normal(size=len(v)))
        np.testing.assert_allclose(
            net.combination(x, center, weight), v @ weight, rtol=1e-10, atol=1e-12
        )
        plus = net.action(lambda y: native(dx, y), x)
        minus = net.action(lambda y: native(-dx, y), x)
        for field, a, b in zip((v, av), plus, minus, strict=True):
            np.testing.assert_allclose(
                field[3 + net.ndet :] @ flat, (a - b) / (2 * dx), rtol=4e-6, atol=3e-9
            )
        np.testing.assert_allclose(
            v[:3], (center - x.sum(0)) * ground.amplitude(x), atol=1e-13
        )
        if system == "Be":
            np.testing.assert_allclose(
                net.values(x.at[:2].set(x[:2][::-1]), center), -v, atol=1e-12
            )


def test_one_step_learned_orbitals_and_blind_checks(tmp_path: Path) -> None:
    from jaqmc_contrib_lit.config import ResponseConfig
    from jaqmc_contrib_lit.orbital import OrbitalPools
    from jaqmc_contrib_lit.orbital_learning import (
        correction,
        low_seeds,
        train_low_states,
    )
    from jaqmc_contrib_lit.orbital_run import Enrichment, blind_test, prepare
    from pydantic import TypeAdapter
    from upath import UPath

    model = MoleculeTrainWorkflow.from_config(
        [
            {
                "system": {"module": "atom", "symbol": "He"},
                "wf": {
                    "ndets": 2,
                    "hidden_dims_single": [3],
                    "hidden_dims_double": [2],
                },
            }
        ]
    )
    parent = model.system() if callable(model.system) else model.system
    model.wf.nspins = parent.electron_spins
    opts = TypeAdapter(ResponseConfig).validate_python(
        dict(
            chains=32,
            draws=4,
            presamples=256,
            batch_size=32,
            fit_samples=128,
            refit_samples=256,
            monitor_samples=128,
            low_state_steps=1,
            correction_steps=1,
            orbital_monitor_steps=1,
            warmup_sweeps=4,
            between_sweeps=1,
            final_samples=256,
            blind_groups=2,
            blind_samples=128,
            orbital_bootstrap=4,
        )
    )
    omega = np.array([0.7, 0.85])
    with jax.enable_x64():
        data = MoleculeData(
            electrons=jnp.array([[0.3, 0.0, 0.0], [0.0, 0.4, 0.0]]),
            atoms=jnp.zeros((1, 3)),
            charges=jnp.array([2.0]),
        )
        params = jax.tree.map(
            lambda v: v.astype(jnp.float64),
            model.wf.init_params(data, jax.random.key(3)),
        )
        g = Ground(parent, model.wf, data, params, -2.9, 0)
        pool = OrbitalPools(g, omega, 0.05, opts, 3)
        _, seeds = low_seeds(pool, 2)
        bank, p, log = train_low_states(pool, seeds)
        assert log["training_steps"] == 1
        assert (
            np.isfinite(log["trace_history"]).all()
            and len(log["monitored_energies"]) == 2
        )
        assert np.linalg.norm(bank.values(p, data.electrons)) > 0
        raw = np.r_[
            1.0 + 0.1j, 0.2j, 0.1, np.zeros(pool.basis.ndet + len(pool.basis.flat))
        ]
        pair, params, log = correction(
            pool, raw, np.array([1.0, 0.0, 0.0]), 0.7 + 0.05j, 0.85
        )
        assert (
            log["training_steps"] == 1 and np.isfinite(log["correction_history"]).all()
        )
        assert np.linalg.norm(pair.values(params, data.electrons)) > 0
        fits = prepare(pool, omega, 0.05, UPath(tmp_path))
        previous = {"worst_relative_residual": np.ones(2)}
        trial = Enrichment(
            pool,
            fits[1]["tangent"],
            previous,
            pool.draw(opts.monitor_samples),
            omega,
            0.05,
            (2,),
            UPath(tmp_path),
        )
        assert not trial.candidate(pair, params, log, "correction_1", 0)
        assert (
            trial.current is previous
            and trial.total_steps == 1
            and trial.accepted_steps == 0
        )
        with np.load(
            tmp_path / "correction_1" / "development_decision.npz"
        ) as decision:
            assert not decision["accepted"] and np.isfinite(decision["after"]).all()
        report = blind_test(pool, omega, 0.05, (2,), UPath(tmp_path))
        assert report["signed_lit"].shape == (1, 2)
        assert report["validation_pool"] == "blind" and not report["protocol_passed"]
        assert np.shape(report["blind_worst_residual"]) == (2, 2)
