# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared-space NQS-LIT workflow for closed-shell atoms and molecules."""

import hashlib
import logging
from time import perf_counter
from uuid import uuid4

import jax
import numpy as np
from pydantic import Field

from jaqmc.utils.citations import Citation
from jaqmc.utils.config import configurable_dataclass
from jaqmc.workflow.base import Workflow
from jaqmc_contrib_lit import citations
from jaqmc_contrib_lit.channels import Channels
from jaqmc_contrib_lit.common import _axis_indices, _lit_omega_grid
from jaqmc_contrib_lit.compact import neural_fields
from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.inversion import lit_block_statistics
from jaqmc_contrib_lit.ion import solve_ion
from jaqmc_contrib_lit.solver import fit, make_pool, source_center, statistics

logger = logging.getLogger(__name__)


@configurable_dataclass
class LITWorkflow(Workflow):
    """Compute multiple frequencies with one antisymmetric molecular response space."""

    workflow_name = "lit"
    lit_config: LITConfig = Field(default_factory=LITConfig, alias="lit")

    def __post_init__(self) -> None:
        self.axes = _axis_indices(self.lit_config.axes)
        self.omega = _lit_omega_grid(self.lit_config)
        if not self.lit_config.ground.checkpoint_path:
            raise ValueError(
                "Set lit.ground.checkpoint_path to the trained molecular ground state"
            )

    @property
    def citations(self) -> set[Citation]:
        return super().citations | {citations.lit}

    def build_runtime(self) -> None:
        if jax.process_count() != 1:
            raise ValueError("The shared-space LIT solve requires one process")

    def run(self) -> None:
        cfg = self.lit_config
        opt = cfg.response
        seed = (
            self.config.seed
            if self.config.seed is not None
            else int(np.random.SeedSequence().generate_state(1)[0])
        )
        start = perf_counter()
        with jax.enable_x64():
            system, amplitude, e0, step = load_ground(cfg.ground)
            ch = Channels(solve_ion(system, cfg.channels), cfg.channels)
            ion = ch.ion
            fields = neural_fields(
                amplitude,
                ion.molecule.atom_coords(),
                ion.origin,
                ion.molecule.nelectron + 1,
                cfg.channels.radius,
                opt.features,
                seed,
                ion.molecule.atom_charges(),
                self.axes,
            )
            ground = jax.jit(jax.vmap(amplitude))
            k = np.sqrt(2 * (self.omega.max() + e0 - ion.energies.min() + 1j * cfg.eta))
            diffuse = max(20.0, 1 / k.imag)
            seeds = np.random.SeedSequence(seed).generate_state(
                opt.validation_groups + 1
            )
            pools = [
                make_pool(
                    ch,
                    e0,
                    self.axes,
                    opt.train_power if i == 0 else opt.validation_power,
                    int(s),
                    diffuse,
                    opt.batch_size,
                    fields,
                    ground,
                )
                for i, s in enumerate(seeds)
            ]
        center = source_center(pools[0], ch)
        preparation = perf_counter() - start
        records = []
        times = []
        for omega in self.omega:
            tick = perf_counter()
            z = complex(omega, cfg.eta)
            outer = ch.propagate(e0 + z)
            c, b = fit(pools[0], ch, outer, z, center, opt.rcond)
            records.append(
                [statistics(p, ch, outer, z, center, c, b) for p in pools[1:]]
            )
            times.append(perf_counter() - tick)
        # (observable, axis, frequency, independent scramble)
        blocks = np.transpose(records, (2, 3, 0, 1))
        gg, ss, rr, stationary, norm, exterior_err, exterior_source = blocks.sum(
            axis=-1
        )
        signed = stationary / gg
        ng = opt.validation_groups
        leave_out = (stationary[..., None] - blocks[3]) / (gg[..., None] - blocks[0])
        pseudo = ng * signed[..., None] - (ng - 1) * leave_out
        uncertainty = lit_block_statistics(pseudo)
        digest = hashlib.sha256(
            "".join(p.digest for p in pools[1:]).encode()
        ).hexdigest()
        payload = dict(
            axes=cfg.axes.lower(),
            axis_indices=self.axes,
            omega=self.omega,
            eta=cfg.eta,
            signed_lit=signed,
            broadened=cfg.eta * signed / np.pi,
            norm_lit=norm / gg,
            signed_lit_standard_error=uncertainty.standard_error,
            signed_lit_covariance=uncertainty.covariance,
            signed_lit_jackknife_blocks=pseudo,
            eval_pool_sha256=[digest] * len(self.axes),
            equation_relative_residual=np.sqrt(rr / ss),
            residual_by_group=np.sqrt(blocks[2] / blocks[1]),
            exterior_residual_squared_fraction=exterior_err / np.maximum(rr, 1e-300),
            exterior_source_squared_fraction=exterior_source / ss,
            error_bound_monitor=rr / gg / cfg.eta**2,
            error_d_valid=np.isfinite(rr / gg),
            ground_energy=e0,
            ground_step=step,
            source_centers=center,
            seed=seed,
            validation_ground_ess=[p.ground_ess for p in pools[1:]],
            electrons=system.electron_spins,
            ion_energies=ion.energies,
            one_electron_ion_defect=ion.orbital_defect,
            channel_count=ch.n,
            preparation_seconds=preparation,
            solve_seconds=times,
        )
        if not all(
            np.isfinite(payload[k]).all()
            for k in (
                "signed_lit",
                "norm_lit",
                "residual_by_group",
                "error_bound_monitor",
            )
        ):
            raise FloatingPointError("Nonfinite independent LIT estimates")
        path = self.save_path / "lit_spectrum.npz"
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with tmp.open("wb") as stream:
                np.savez(stream, **payload)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        logger.info(
            "Saved %d frequencies to %s; maximum held-out residual %.3g",
            len(self.omega),
            path,
            np.sqrt(rr / ss).max(),
        )
