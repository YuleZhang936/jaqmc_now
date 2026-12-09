# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Restore the physical system and the signed neural amplitude together."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from upath import UPath

from jaqmc.app.molecule.config import MoleculeConfig
from jaqmc.app.molecule.data import MoleculeData
from jaqmc.app.molecule.workflow import MoleculeTrainWorkflow
from jaqmc.utils.checkpoint import tree_from_npz
from jaqmc.utils.cli import load_yaml
from jaqmc_contrib_lit.config import GroundStateConfig


def load_ground(
    config: GroundStateConfig,
) -> tuple[MoleculeConfig, Callable, float, int]:
    """Load a trained real NQS and its geometry from one training run.

    Returns:
        Geometry, signed weighted amplitude function, energy and checkpoint step.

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
        up != down
        or up < 1
        or any(a.pp or a.charge != a.atomic_number for a in system.atoms)
    ):
        raise ValueError(
            "LIT requires an all-electron closed-shell parent and physical charges"
        )
    wf = training.wf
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

    def amplitude(points: jax.Array, log_weight: jax.Array) -> jax.Array:
        sign, logabs = wf.phase_logpsi(params, data.merge({"electrons": points}))
        if jnp.iscomplexobj(sign):
            raise ValueError(
                "Complex ground states require a complex-source LIT functional"
            )
        return sign * jnp.exp(logabs + log_weight)

    return system, amplitude, energy, step
