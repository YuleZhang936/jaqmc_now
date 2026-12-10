# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frequency-shared, full-space molecular NQS–LIT workflow."""

import logging
from time import perf_counter
from uuid import uuid4

import jax
import numpy as np
from pydantic import Field
from upath import UPath

from jaqmc.utils.checkpoint import tree_to_npz
from jaqmc.utils.citations import Citation
from jaqmc.utils.config import configurable_dataclass
from jaqmc.workflow.base import Workflow
from jaqmc_contrib_lit import citations
from jaqmc_contrib_lit.common import _axis_indices, _lit_omega_grid
from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.training import Trainer

logger = logging.getLogger(__name__)


def _write_archive(path: UPath, data: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@configurable_dataclass
class LITWorkflow(Workflow):
    """Train real determinant heads jointly on all complex frequencies."""

    workflow_name = "lit"
    lit_config: LITConfig = Field(default_factory=LITConfig, alias="lit")

    def __post_init__(self) -> None:
        cfg = self.lit_config
        self.axes = _axis_indices(cfg.axes)
        self.omega = _lit_omega_grid(cfg)
        if self.omega.max() <= 0:
            raise ValueError(
                "A positive upper frequency is required for radial initialization"
            )
        if not cfg.ground.checkpoint_path:
            raise ValueError(
                "Set lit.ground.checkpoint_path to the frozen molecular FermiNet"
            )
        opt = cfg.response
        if any(
            n % opt.chains
            for n in (opt.monitor_samples, opt.final_samples, opt.blind_samples)
        ):
            raise ValueError(
                "Monitor, final and blind sample counts must be multiples of chains"
            )
        if min(opt.chains * opt.draws, opt.final_samples) < 3 + opt.heads:
            raise ValueError(
                "Coefficient samples must resolve all heads and three dipole sources"
            )

    @property
    def citations(self) -> set[Citation]:
        return super().citations | {citations.lit}

    def build_runtime(self) -> None:
        if jax.process_count() != 1:
            raise ValueError("Full-space LIT currently uses one process")

    def _save_monitor(self, step: int, state: dict) -> None:
        path = self.save_path / f"lit_monitor_{step:06d}.npz"
        _write_archive(path, tree_to_npz(state))

    def run(self) -> None:
        cfg = self.lit_config
        seed = (
            self.config.seed
            if self.config.seed is not None
            else int(np.random.SeedSequence().generate_state(1)[0])
        )
        start = perf_counter()
        with jax.enable_x64():
            ground = load_ground(cfg.ground)
            trainer = Trainer(ground, self.omega, cfg.eta, cfg.response, seed)
            preparation = perf_counter() - start
            stage, change = trainer.train(self._save_monitor)
            payload = trainer.finish(stage, self.axes)
        payload.update(
            method="frequency_shared_neural_galerkin",
            axes=cfg.axes.lower(),
            omega=self.omega,
            eta=cfg.eta,
            seed=seed,
            ground_energy=ground.energy,
            ground_step=ground.step,
            electrons=ground.system.electron_spins,
            preparation_seconds=preparation,
            total_seconds=perf_counter() - start,
            trunk_parameter_change=change,
            **tree_to_npz({"response_parameters": trainer.p}),
        )
        path = self.save_path / "lit_spectrum.npz"
        _write_archive(path, payload)
        logger.info(
            "Saved %d frequencies. Worst blind relative residual %.4g, "
            "all-polarization acceptance %s",
            len(self.omega),
            payload["worst_relative_residual"].max(),
            payload["protocol_passed"],
        )
