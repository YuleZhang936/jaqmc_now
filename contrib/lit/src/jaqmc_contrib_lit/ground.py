# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Restore the physical system and the signed neural amplitude together."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from upath import UPath

from jaqmc.app.molecule.config import MoleculeConfig
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.wavefunction.ferminet import FermiNetWavefunction
from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow
from jaqmc.utils.checkpoint import tree_from_npz
from jaqmc.utils.cli import load_yaml
from jaqmc_contrib_lit.config import GroundStateConfig


@dataclass
class Ground:
    """Trained FermiNet and frozen physical reference."""

    system: MoleculeConfig
    model: FermiNetWavefunction
    data: MoleculeData
    params: dict
    energy: float
    step: int

    def determinants(self, x: jax.Array) -> jax.Array:
        """Return the signed terms of the neural readout at one configuration."""
        from jaqmc_contrib_lit.network import determinant

        orbitals = self.model.orbitals(
            self.params, self.data.merge({"electrons": x}), precision="standard"
        )
        return determinant(orbitals)

    def amplitude(self, x: jax.Array) -> jax.Array:
        """Return the signed wavefunction of the restored state."""
        return self.determinants(x).sum()


def load_ground(config: GroundStateConfig) -> Ground:
    """Load a trained real NQS and its geometry from one training run.

    Returns:
        Frozen real FermiNet, geometry, energy and checkpoint step.

    Raises:
        FileNotFoundError: The ground directory has no training checkpoint.
        ValueError: The parent or saved energy is unsuitable for LIT.
    """
    path = UPath(config.checkpoint_path)
    directory = path if path.is_dir() else path.parent
    if path.is_dir():
        files = sorted(path.glob("train_ckpt_*.npz"))
        if not files:
            raise FileNotFoundError(f"No trained ground checkpoint in {path}")
        path = files[-1]
    with (directory / "train_config.yaml").open() as stream:
        saved = load_yaml(stream)
    training = MoleculeTrainWorkflow.from_config(
        [{k: saved[k] for k in ("wf", "system")}]
    )
    system = training.system() if callable(training.system) else training.system
    up, down = system.electron_spins
    if (
        min(up, down) < 0
        or up + down < 1
        or any(a.pp or a.charge != a.atomic_number for a in system.atoms)
    ):
        raise ValueError(
            "LIT requires an all-electron molecular parent and physical charges"
        )
    wf = training.wf
    if not isinstance(wf, FermiNetWavefunction) or wf.envelope not in (
        "isotropic",
        "abs_isotropic",
    ):
        raise ValueError(
            "Response initialization requires a real FermiNet with isotropic envelopes"
        )
    wf.nspins = (up, down)
    data = MoleculeData(
        electrons=jnp.asarray(np.random.default_rng(10).normal(size=(up + down, 3))),
        atoms=jnp.array([a.coords for a in system.atoms]),
        charges=jnp.array([a.charge for a in system.atoms]),
    )
    template = wf.init_params(data, jax.random.key(10))
    with path.open("rb") as ckpt, np.load(ckpt, allow_pickle=False) as archive:
        step = int(archive["step"])
        params = tree_from_npz(archive, {"params": template})["params"]
    energy = config.energy
    if energy is None:
        with (directory / "train_stats.csv").open() as stream:
            stats = np.genfromtxt(stream, names=True, delimiter=",", ndmin=1)
        history = stats["total_energy"][stats["step"] <= step]
        if not history.size or not np.isfinite(history[-1000:]).all():
            raise ValueError(
                "Missing finite ground energy history at the restored step"
            )
        energy = float(history[-1000:].mean())

    return Ground(
        system,
        wf,
        data,
        jax.tree.map(lambda v: jnp.asarray(v, dtype=jnp.float64), params),
        energy,
        step,
    )
