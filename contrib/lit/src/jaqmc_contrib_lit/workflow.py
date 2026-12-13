# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Frequency-shared molecular LIT workflow."""

import logging
from itertools import pairwise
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
        if cfg.method == "cisd":
            if cfg.ground.checkpoint_path or cfg.ground.energy is not None:
                raise ValueError("CISD infers the ground from lit.cisd.system")
            return
        if cfg.method in ("neural_packets", "ferminet_packets"):
            self._validate_packets()
            return
        if cfg.method == "nes_vmc":
            self._validate_nes()
            return
        self._validate_response()

    def _validate_packets(self) -> None:
        cfg = self.lit_config
        if cfg.method == "ferminet_packets":
            if not cfg.ground.checkpoint_path:
                raise ValueError("FermiNet packets require lit.ground.checkpoint_path")
        elif cfg.ground.checkpoint_path or cfg.ground.energy is not None:
            raise ValueError("Neural packets fit the ground from lit.packet.system")
        if (
            cfg.packet.ion_checkpoint or cfg.packet.ion_width
        ) and not cfg.packet.ion_modes:
            raise ValueError("Set ion_modes to enable the ionic channel")
        if (
            cfg.packet.condition_pair or cfg.packet.contact_radius
        ) and not cfg.packet.pair_checkpoint:
            raise ValueError("A conditioned pair requires a dication checkpoint")
        if (
            cfg.packet.condition_ion or cfg.packet.polarize_ion
        ) and not cfg.packet.ion_width:
            raise ValueError("Conditioning the cation requires ion_width")
        if cfg.packet.pair_checkpoint and cfg.method != "ferminet_packets":
            raise ValueError("A dication requires a neutral FermiNet")
        if (
            cfg.packet.cusp
            and cfg.method == "ferminet_packets"
            and not cfg.packet.pair_checkpoint
        ):
            raise ValueError("Cusp constraints require an active pair")
        if cfg.response.fit_samples < len(self.axes) * (
            1 + cfg.packet.packet_width + cfg.packet.ion_modes + cfg.packet.local_width
        ):
            raise ValueError("Too few fit samples for the dipole features")

    def _validate_response(self) -> None:
        cfg = self.lit_config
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
        if cfg.method == "frequency_galerkin":
            f = cfg.frequency
            if len(self.omega) < 2 or self.omega[-1] <= self.omega[0]:
                raise ValueError("Frequency training requires a band of positive width")
            if any(
                n % f.eval_chains
                for n in (f.monitor_samples, f.fit_samples, f.blind_samples)
            ):
                raise ValueError(
                    "Evaluation counts must be multiples of frequency.eval_chains"
                )
        elif any(n % opt.chains for n in counts):
            raise ValueError("Pool sample counts must be multiples of the chain count")
        if (
            cfg.method == "neural_galerkin"
            and min(opt.chains * opt.draws, opt.final_samples) < 3 + opt.heads
        ):
            raise ValueError(
                "Coefficient samples must resolve all heads and three dipole sources"
            )

    def _validate_nes(self) -> None:
        cfg = self.lit_config
        opt = cfg.response
        if cfg.ground.checkpoint_path or cfg.ground.energy is not None:
            raise ValueError("NES infers its ground state from lit.nes.system")
        nes = cfg.nes
        sizes = [opt.fit_samples, opt.blind_samples]
        levels = nes.second_order_columns
        if levels:
            ne = sum(nes.system.electron_spins)
            pairs = nes.states * nes.determinants * (ne * (ne - 1) // 2)
            count = pairs * (nes.width + 1) ** 2
            if levels[0] <= 0 or any(b <= a for a, b in pairwise(levels)):
                raise ValueError(
                    "Second-order prefix sizes must increase from a positive value"
                )
            if levels[-1] > count:
                raise ValueError(f"Only {count} second-order candidates exist")
            if nes.tail_weight <= 0:
                raise ValueError(
                    "Second-order screening requires a positive tail weight"
                )
            sizes.append(nes.pilot_samples)
        if nes.diagnostic_omega:
            if not np.isfinite(nes.diagnostic_omega).all():
                raise ValueError("Diagnostic frequencies must be finite")
            sizes.append(nes.diagnostic_samples)
        if any(n % opt.chains for n in sizes):
            raise ValueError("NES pool sizes must be multiples of response.chains")
        if opt.fit_samples < cfg.nes.states:
            raise ValueError("Insufficient samples for the NES state overlap")

    @property
    def citations(self) -> set[Citation]:
        return super().citations | {citations.lit}

    def build_runtime(self) -> None:
        if jax.process_count() != 1:
            raise ValueError("Molecular LIT currently uses one process")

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
            if cfg.method == "cisd":
                from jaqmc_contrib_lit.cisd_response import run_cisd

                payload = run_cisd(cfg.cisd, self.omega, self.axes, cfg.eta)
            elif cfg.method in ("neural_packets", "ferminet_packets"):
                from jaqmc_contrib_lit.packet_run import run_packets

                payload = run_packets(cfg, self.omega, self.axes, seed)
            elif cfg.method == "nes_vmc":
                from jaqmc_contrib_lit.nes_run import run_nes

                payload = run_nes(cfg, self.omega, self.axes, seed, self.save_path)
            else:
                ground = load_ground(cfg.ground)
                payload = self._run_from_ground(ground, seed, start)
                payload.update(
                    ground_energy=ground.energy,
                    ground_step=ground.step,
                    electrons=ground.system.electron_spins,
                )
        payload.update(
            axes=cfg.axes.lower(),
            omega=self.omega,
            eta=cfg.eta,
            seed=seed,
            total_seconds=perf_counter() - start,
        )
        _write_archive(self.save_path / "lit_spectrum.npz", payload)
        if cfg.method == "cisd":
            logger.info(
                "Saved %d frequencies in %.2fs. No real-space residual validation.",
                len(self.omega),
                payload["total_seconds"],
            )
            return
        logger.info(
            "Saved %d frequencies. Worst residual %.4g, acceptance %s",
            len(self.omega),
            payload["worst_relative_residual"].max(),
            payload["protocol_passed"],
        )

    def _run_from_ground(self, ground: Ground, seed: int, start: float) -> dict:
        cfg = self.lit_config
        if cfg.method == "frequency_galerkin":
            from jaqmc_contrib_lit.frequency_run import run_frequency

            return run_frequency(
                ground, cfg, self.omega, self.axes, seed, self.save_path
            )
        if cfg.method == "orbital_tangent":
            from jaqmc_contrib_lit.orbital_run import run_orbital

            return run_orbital(ground, cfg, self.omega, self.axes, seed, self.save_path)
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
