# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from click.testing import CliRunner
from jaqmc_contrib_lit.inversion_io import aggregate_lit_npz

from jaqmc.app.cli import cli
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow
from jaqmc.utils.checkpoint import tree_to_npz


@pytest.mark.parametrize(
    "method",
    ["frequency_galerkin", "orbital_tangent", "neural_galerkin", "variational_bounds"],
)
def test_public_run_uses_checkpoint_system_and_selected_step(
    tmp_path: Path, method: str
) -> None:
    ground = tmp_path / "ground"
    ground.mkdir()
    model = MoleculeTrainWorkflow.from_config(
        [
            {
                "system": {
                    "module": "diatomic",
                    "formula": "H2",
                    "bond_length": 1.4,
                    "unit": "bohr",
                },
                "wf": {
                    "ndets": 2,
                    "hidden_dims_single": [8, 8],
                    "hidden_dims_double": [4, 4],
                },
            }
        ]
    )
    (ground / "train_config.yaml").write_text(model.to_yaml())
    system = model.system() if callable(model.system) else model.system
    atoms = jnp.array([a.coords for a in system.atoms])
    data = MoleculeData(electrons=atoms + 0.3, atoms=atoms, charges=jnp.ones(2))
    model.wf.nspins = (1, 1)
    params = model.wf.init_params(data, jax.random.key(6))
    checkpoint = ground / "train_ckpt_000007.npz"
    np.savez(checkpoint, allow_pickle=False, step=7, **tree_to_npz({"params": params}))
    (ground / "train_stats.csv").write_text(
        "step,total_energy\n0,-1.15\n7,-1.17\n8,15.0\n"
    )
    call = CliRunner().invoke(
        cli,
        [
            "lit",
            "run",
            f"lit.ground.checkpoint_path={checkpoint}",
            f"workflow.save_path={tmp_path / 'spectrum'}",
            "workflow.seed=827",
            *([f"lit.method={method}"] if method != "frequency_galerkin" else []),
            "lit.frequency.functions=3",
            "lit.frequency.poles=7",
            "lit.frequency.steps=2",
            "lit.frequency.chains=16",
            "lit.frequency.draws=4",
            "lit.frequency.eval_chains=16",
            "lit.frequency.batch_size=16",
            "lit.frequency.warmup_sweeps=4",
            "lit.frequency.presamples=1024",
            "lit.frequency.monitor_samples=128",
            "lit.frequency.fit_samples=256",
            "lit.frequency.blind_groups=2",
            "lit.frequency.blind_samples=128",
            "lit.response.fit_samples=256",
            "lit.response.refit_samples=512",
            "lit.axes=z" if method == "variational_bounds" else "lit.axes=xz",
            *(
                ["lit.bounds.heads=2", "lit.bounds.steps=2"]
                if method == "variational_bounds"
                else []
            ),
            "lit.omega.values=[0.3,0.7]",
            "lit.eta=0.03",
            "lit.response.heads=4",
            "lit.response.determinants=2",
            "lit.response.chains=64",
            "lit.response.draws=4",
            "lit.response.warmup_sweeps=2",
            "lit.response.between_sweeps=1",
            "lit.response.presamples=4096",
            "lit.response.monitor_samples=256",
            "lit.response.final_samples=512",
            "lit.response.blind_samples=256",
            "lit.response.max_steps=1",
            "lit.response.blind_groups=2",
            "lit.response.bootstrap=8",
            "lit.response.batch_size=16",
        ],
    )
    assert call.exit_code == 0, (call.output, call.exception)
    path = tmp_path / "spectrum/lit_spectrum.npz"
    if method == "variational_bounds":
        with (
            np.load(path) as archive,
            np.load(path.with_name("bounds_fields.npz")) as fields,
        ):
            assert archive["lower"].shape == (3, 2, 2, 2)
            assert int(archive["parent_dim"]) == 1
            assert np.isfinite(archive["training_history"]).all()
            np.testing.assert_allclose(
                archive["skew_correction"], archive["gap_mismatch"], atol=1e-10
            )
            np.testing.assert_allclose(
                archive["group_min_action"][1:]
                <= archive["group_min_action"][:1] + 1e-12,
                True,
            )
            c = archive["coefficients"][2, 1, 0]
            w, v = np.hsplit(fields["holdout"][1], 2)
            residual = (w - (0.3 + 0.03j) * v) @ (c[:, 0] + 1j * c[:, 1]) - v[:, 0]
            np.testing.assert_allclose(
                archive["rho_squared"][2, 1, 1, 0],
                np.sum(abs(residual) ** 2) / np.sum(v[:, 0] ** 2),
            )
        final_dir = tmp_path / "independent"
        frozen = CliRunner().invoke(
            cli,
            [
                "lit",
                "run",
                "--yml",
                str(path.with_name("lit_config.yaml")),
                f"workflow.save_path={final_dir}",
                "workflow.seed=828",
                f"lit.bounds.parent_run={path.parent}",
                "lit.bounds.parent_arm=log_ratio",
                "lit.bounds.steps=0",
            ],
        )
        assert frozen.exit_code == 0, (frozen.output, frozen.exception)
        with np.load(final_dir / "lit_spectrum.npz") as result:
            assert result["validation_pool"] == "independent"
            assert result["lower"].shape == (1, 2, 2, 2)
            assert result["training_history"].shape == (0, 2)
        with (
            np.load(path.with_name("bounds_networks.npz")) as before,
            np.load(final_dir / "bounds_networks.npz") as after,
        ):
            for key in before.files:
                if key.startswith("networks/"):
                    np.testing.assert_array_equal(after[key], before[key][2:])
        return
    data_set = aggregate_lit_npz(path)
    assert data_set.axes == "xz"
    assert data_set.signed_lit.shape == (2, 2)
    if method == "frequency_galerkin":
        with np.load(path) as archive:
            assert archive["method"] == "frequency_galerkin"
            assert archive["adam_updates"] == 2
            assert len(archive["training_omega"]) == 29
            assert archive["coefficients"].shape == (2, 5, 2)
            assert archive["stage_norm_by_group"].shape == (2, 3, 2, 2)
            np.testing.assert_allclose(
                archive["signed_lit"], archive["stage_norm"][-1].T
            )
            assert np.all(archive["stage_residual"] > 0)
            assert not archive["protocol_passed"]
        return
    if method == "orbital_tangent":
        with np.load(path) as archive:
            assert archive["adam_updates"] == 0
            assert not archive["matrix_stability_passed"]
            assert archive["ground_step"] == 7
            assert archive["validation_pool"] == "development"
            assert np.all(archive["worst_relative_residual"] >= 0)
        with np.load(path.with_name("orbital_fit.npz")) as fit:
            assert fit["tangent_sum_rule_relative_error"] < 1e-8
        with np.load(path.with_name("refit_tangent_development.npz")) as check:
            assert np.all(
                check["minres_train_rho"] <= check["galerkin_train_rho"] + 1e-9
            )
            assert max(check["pythagoras_relative_error"]) < 1e-8
        return
    with np.load(path.with_name("lit_monitor_000001.npz")) as monitor:
        assert monitor["step"] == 1
        assert monitor["adam_state/count"] == 1
        assert monitor["eta"] == pytest.approx(8 * 0.03)
    with np.load(path) as archive:
        assert archive["ground_energy"] == pytest.approx(-1.16)
        assert archive["ground_step"] == 7
        np.testing.assert_allclose(
            archive["signed_lit_covariance"], data_set.statistical_covariance
        )
        assert archive["residual_by_group"].shape == (2, 2, 2)
        assert np.all(archive["equation_relative_residual"] > 0)
        assert archive["stationary_tensor"].shape == (2, 3, 3)
        assert archive["trunk_parameter_change"] > 0
        assert not archive["protocol_passed"]
        assert archive["coefficients"].shape == (2, 7, 3)
        assert np.all(archive["validation_ground_ess"] <= 256)


@pytest.mark.parametrize("symbol", ["Be", "H"])
def test_spin_exchange_and_preserving_capacity_growth(symbol: str) -> None:
    from jaqmc_contrib_lit.ground import Ground
    from jaqmc_contrib_lit.network import ResponseNetwork

    model = MoleculeTrainWorkflow.from_config(
        [
            {
                "system": {"module": "atom", "symbol": symbol},
                "wf": {
                    "ndets": 2,
                    "hidden_dims_single": [8, 8],
                    "hidden_dims_double": [4, 4],
                    "use_last_layer": True,
                },
            }
        ]
    )
    sys = model.system() if callable(model.system) else model.system
    rng = np.random.default_rng(6823)
    with jax.enable_x64():
        model.wf.nspins = sys.electron_spins
        x = rng.normal(size=(sum(sys.electron_spins), 3))
        data = MoleculeData(
            electrons=jnp.array(x),
            atoms=jnp.zeros((1, 3)),
            charges=jnp.array([sys.atoms[0].charge]),
        )
        params = model.wf.init_params(data, jax.random.key(5))
        ground = Ground(sys, model.wf, data, params, -1.0, 0)
        net = ResponseNetwork(ground, np.geomspace(1, 60, 4))
        sign, logabs = model.wf.phase_logpsi(params, data)
        g, hg, dg = net.ground_field(jnp.asarray(x))
        np.testing.assert_allclose(g, sign * jnp.exp(logabs), rtol=1e-12)
        # Cartesian finite differences of the product independently check Eq. (5).
        center = jnp.array([0.1, -0.2, 0.3])

        def source(r: jax.Array) -> jax.Array:
            return (center - r.sum(0)) * ground.amplitude(r)

        step = 2e-4
        shifts = np.eye(x.size).reshape(x.size, *x.shape) * step
        points = jnp.asarray(np.concatenate((x + shifts, x - shifts)))
        lap = (
            jax.vmap(source)(points).sum(0) - 2 * x.size * source(jnp.asarray(x))
        ) / step**2
        fd_action = net.potential(jnp.asarray(x)) * source(jnp.asarray(x)) - 0.5 * lap
        np.testing.assert_allclose(
            (center - x.sum(0)) * hg + dg, fd_action, rtol=2e-5, atol=2e-9
        )
        p = net.initialize(4, 2, rng)
        before = np.asarray(net.values(p, jnp.asarray(x)))
        assert np.linalg.norm(before) > 1e-8
        if symbol == "Be":
            exchanged = x.copy()
            exchanged[[0, 1]] = x[[1, 0]]
            np.testing.assert_allclose(
                net.values(p, jnp.asarray(exchanged)), -before, atol=1e-13
            )
        for widen in (False, True):
            larger = net.grow(p, widen, rng)
            np.testing.assert_allclose(
                net.values(larger, jnp.asarray(x))[: len(before)],
                before,
                rtol=1e-11,
                atol=1e-13,
            )


def test_determinant_derivatives_at_singular_many_electron_orbitals() -> None:
    from jaqmc_contrib_lit.network import determinant

    # The two determinants vary as t(1+t)^2 and t²(1+t) through a common node.
    base = jnp.stack(
        (
            jnp.diag(jnp.array([0.0, 1.0, 1.0, 1.0, 1.0])),
            jnp.diag(jnp.array([0.0, 0.0, 1.0, 1.0, 1.0])),
        )
    )
    direction = jnp.diag(jnp.array([1.0, 1.0, 1.0, 0.0, 0.0]))

    def value(t: jax.Array) -> jax.Array:
        return determinant(base + t * direction)

    one = jnp.array(1.0)
    zero = jnp.array(0.0)

    def first(t: jax.Array) -> jax.Array:
        return jax.jvp(value, (t,), (one,))[1]

    def second(t: jax.Array) -> jax.Array:
        return jax.jvp(first, (t,), (one,))[1]

    np.testing.assert_allclose(first(zero), [1.0, 0.0])
    np.testing.assert_allclose(second(zero), [4.0, 2.0])
    np.testing.assert_allclose(jax.grad(lambda t: second(t).sum())(zero), 12.0)
