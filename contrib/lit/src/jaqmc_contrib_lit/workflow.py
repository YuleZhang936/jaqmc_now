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
from jaqmc_contrib_lit.ground import Ground, load_ground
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
    """Measure molecular response on a frozen frequency-shared space."""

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
        counts = [opt.monitor_samples, opt.final_samples, opt.blind_samples]
        if cfg.method == "orbital_tangent":
            counts.extend((opt.fit_samples, opt.refit_samples))
        if cfg.method in ("frequency_galerkin", "variational_bounds"):
            self._validate_frequency_config()
        elif any(n % opt.chains for n in counts):
            raise ValueError("Pool sample counts must be multiples of the chain count")
        if (
            cfg.method == "neural_galerkin"
            and min(opt.chains * opt.draws, opt.final_samples) < 3 + opt.heads
        ):
            raise ValueError(
                "Coefficient samples must resolve all heads and three dipole sources"
            )

    def _validate_frequency_config(self) -> None:
        cfg = self.lit_config
        if cfg.method == "variational_bounds":
            if cfg.bounds.steps == 0 and not cfg.bounds.parent_run:
                raise ValueError(
                    "Frozen bounds validation requires lit.bounds.parent_run"
                )
            if len(self.axes) != 1:
                raise ValueError(
                    "Variational bounds require one real dipole axis per run"
                )
            if (
                cfg.bounds.parent_run
                and UPath(cfg.bounds.parent_run).resolve() == self.save_path
            ):
                raise ValueError(
                    "Save the variational extension separately from its parent"
                )
        f = cfg.frequency
        if cfg.method == "frequency_galerkin" and f.network_lr_floor > f.network_lr:
            raise ValueError("The network learning rate floor exceeds its initial rate")
        if len(self.omega) < 2 or self.omega[-1] <= self.omega[0]:
            raise ValueError("Frequency training requires a band of positive width")
        if any(
            n % f.eval_chains
            for n in (f.monitor_samples, f.fit_samples, f.blind_samples)
        ):
            raise ValueError(
                "Evaluation counts must be multiples of frequency.eval_chains"
            )

    def prepare(self, dry_run: bool = False) -> None:
        if (
            self.lit_config.method == "variational_bounds"
            and not dry_run
            and self.config_path().exists()
        ):
            raise FileExistsError(
                f"Choose a new output directory for the bounds run: {self.save_path}"
            )
        super().prepare(dry_run)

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
            if cfg.method == "frequency_galerkin":
                from jaqmc_contrib_lit.frequency_run import run_frequency

                payload = run_frequency(
                    ground, cfg, self.omega, self.axes, seed, self.save_path
                )
            elif cfg.method == "variational_bounds":
                from jaqmc_contrib_lit.bounds_run import run_bounds

                payload = run_bounds(
                    ground, cfg, self.omega, self.axes, seed, self.save_path
                )
            elif cfg.method == "orbital_tangent":
                from jaqmc_contrib_lit.orbital_run import run_orbital

                payload = run_orbital(
                    ground, cfg, self.omega, self.axes, seed, self.save_path
                )
            else:
                payload = self._run_neural(ground, seed, start)
        payload.update(
            axes=cfg.axes.lower(),
            omega=self.omega,
            eta=cfg.eta,
            seed=seed,
            ground_energy=ground.energy,
            ground_step=ground.step,
            electrons=ground.system.electron_spins,
            total_seconds=perf_counter() - start,
        )
        _write_archive(self.save_path / "lit_spectrum.npz", payload)
        if cfg.method == "variational_bounds":
            logger.info(
                "Saved %s bounds measurements for %d frequencies",
                payload["validation_pool"],
                len(self.omega),
            )
            return
        logger.info(
            "Saved %d frequencies. Worst residual %.4g, acceptance %s",
            len(self.omega),
            payload["worst_relative_residual"].max(),
            payload["protocol_passed"],
        )

    def _run_neural(self, ground: Ground, seed: int, start: float) -> dict:
        cfg = self.lit_config
        trainer = Trainer(ground, self.omega, cfg.eta, cfg.response, seed)
        preparation = perf_counter() - start
        stage, change = trainer.train(self._save_monitor)
        payload = trainer.finish(stage, self.axes)
        return dict(
            **payload,
            method="frequency_shared_neural_galerkin",
            preparation_seconds=preparation,
            trunk_parameter_change=change,
            **tree_to_npz({"response_parameters": trainer.p}),
        )
