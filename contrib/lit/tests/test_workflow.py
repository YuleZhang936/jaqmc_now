# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from click.testing import CliRunner
from jaqmc_contrib_lit.inversion_io import aggregate_lit_npz
from pyscf import lib

from jaqmc.app.cli import cli
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow
from jaqmc.utils.checkpoint import tree_to_npz


def test_public_run_uses_checkpoint_system_and_selected_step(tmp_path: Path) -> None:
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
    with lib.with_omp_threads(1):
        call = CliRunner().invoke(
            cli,
            [
                "lit",
                "run",
                f"lit.ground.checkpoint_path={checkpoint}",
                f"workflow.save_path={tmp_path / 'spectrum'}",
                "workflow.seed=827",
                "lit.axes=xz",
                "lit.omega.values=[0.3,0.7]",
                "lit.eta=0.03",
                "lit.channels.basis=sto-3g",
                "lit.channels.inner_step=2",
                "lit.response.features=2",
                "lit.response.train_power=9",
                "lit.response.validation_power=8",
                "lit.response.validation_groups=2",
                "lit.response.batch_size=32",
            ],
        )
    assert call.exit_code == 0, (call.output, call.exception)
    path = tmp_path / "spectrum/lit_spectrum.npz"
    data_set = aggregate_lit_npz(path)
    assert data_set.axes == "xz"
    assert data_set.signed_lit.shape == (2, 2)
    with np.load(path) as archive:
        assert archive["ground_energy"] == pytest.approx(-1.16)
        assert archive["ground_step"] == 7
        np.testing.assert_allclose(
            archive["signed_lit_covariance"], data_set.statistical_covariance
        )
        assert archive["residual_by_group"].shape == (2, 2, 2)
        assert np.all(archive["equation_relative_residual"] > 0)
        assert np.all(
            (archive["exterior_source_squared_fraction"] >= 0)
            & (archive["exterior_source_squared_fraction"] <= 1)
        )
        assert np.all(archive["validation_ground_ess"] <= 256)


def test_open_shell_parent_rejected_from_its_training_config(tmp_path: Path) -> None:
    from jaqmc_contrib_lit.config import GroundStateConfig
    from jaqmc_contrib_lit.ground import load_ground

    (tmp_path / "train_config.yaml").write_text(
        "system: {module: atom, symbol: Li}\nwf: {}\n"
    )
    path = tmp_path / "train_ckpt_000007.npz"
    np.savez(path, step=7)
    with pytest.raises(ValueError, match="closed-shell"):
        load_ground(GroundStateConfig(checkpoint_path=str(path)))
