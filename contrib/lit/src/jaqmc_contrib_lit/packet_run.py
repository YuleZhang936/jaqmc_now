# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Train a single scalar state and a band of neural dipole responses."""

import logging
from time import perf_counter

import numpy as np

from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.nes_packet_training import train_packets
from jaqmc_contrib_lit.nes_run import fit_response, validate
from jaqmc_contrib_lit.packet_ground import PacketFields, PacketHamiltonian, PacketPool

logger = logging.getLogger(__name__)


def run_packets(
    cfg: LITConfig, omega: np.ndarray, axes: tuple[int, ...], seed: int
) -> dict:
    """Return the single-ground response and independent validation measurements."""
    start = perf_counter()
    net = PacketHamiltonian(cfg.packet, seed)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    pilot = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    root = net.fit_ground(rng, cfg.response)
    ground_seconds = perf_counter() - start
    logger.info("Scalar packet ground energy %.9f Ha", root.energy)
    z = omega + 1j * cfg.eta
    fields = PacketFields(net, root, axes)
    result = train_packets(fields, z, pilot, cfg.response.batch_size)
    result.update(
        method="neural_packets",
        electrons=net.spins,
        ground_energy=root.energy,
        ground_coefficients=root.coefficients,
        spectator_coefficients=np.asarray(net.core),
        radial_even=np.asarray(net.radial.even),
        radial_odd=np.asarray(net.radial.odd),
        source_centers=root.center,
        integration="molecular_sobol",
        ground_seconds=ground_seconds,
        training_seconds=perf_counter() - start - ground_seconds,
        rank_tolerance=cfg.packet.rank_tolerance,
        axis_indices=axes,
    )
    pool = PacketPool(fields, cfg.response, rng)
    ends = (len(axes) * (1 + cfg.packet.packet_width),)
    models = fit_response(pool, z, ends, result)
    validate(pool, models, z, result)
    return result
