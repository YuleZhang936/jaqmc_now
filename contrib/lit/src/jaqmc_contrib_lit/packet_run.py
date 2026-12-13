# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Train a single scalar state and a band of neural dipole responses."""

import logging
from time import perf_counter

import numpy as np

from jaqmc_contrib_lit.config import GroundStateConfig, LITConfig
from jaqmc_contrib_lit.fermi_packets import FermiPacketFields, FermiPackets
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.ionic import IonicChannels
from jaqmc_contrib_lit.nes_packet_training import train_packets
from jaqmc_contrib_lit.nes_run import fit_response, validate
from jaqmc_contrib_lit.packet_bounds import packet_bounds
from jaqmc_contrib_lit.packet_ground import PacketFields, PacketHamiltonian, PacketPool
from jaqmc_contrib_lit.pair_packets import PairFields

logger = logging.getLogger(__name__)


def run_packets(
    cfg: LITConfig, omega: np.ndarray, axes: tuple[int, ...], seed: int
) -> dict:
    """Fit the response shared by the frequency grid.

    Returns:
        Single-ground response and independent validation measurements.

    Raises:
        ValueError: Fit samples cannot resolve the requested columns.
    """
    start = perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    pilot = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    z = omega + 1j * cfg.eta
    if cfg.method == "ferminet_packets":
        ground = load_ground(cfg.ground)
        parent: FermiPackets | PacketHamiltonian = FermiPackets(
            ground, cfg.packet, seed
        )
    else:
        parent = PacketHamiltonian(cfg.packet, seed)
    ion = IonicChannels(parent, cfg.packet) if cfg.packet.ion_modes else None
    width = 1 + cfg.packet.packet_width
    if ion:
        width += ion.count * (1 + int(ion.heterogeneous)) + cfg.packet.local_width
    if cfg.response.fit_samples < width * len(axes):
        raise ValueError("Too few fit samples for the response and ion channels")
    if isinstance(parent, FermiPackets):
        fermi = parent
        ground = fermi.ground
        center = fermi.dipole_center(cfg.response, rng)
        ground_seconds = perf_counter() - start
        logger.info("FermiNet ground energy %.9f Ha", ground.energy)
        response: FermiPacketFields
        if cfg.packet.pair_checkpoint:
            core = load_ground(
                GroundStateConfig(checkpoint_path=cfg.packet.pair_checkpoint)
            )
            response = PairFields(fermi, center, axes, core)
        else:
            response = FermiPacketFields(fermi, center, axes)
        result = response.train(z, pilot, cfg.response.batch_size)
        if isinstance(response, PairFields):
            result["pair_energy"] = response.spectator.energy
        result.update(
            ground_energy=ground.energy,
            ground_step=ground.step,
            response_parameters=np.asarray(fermi.params),
            source_centers=center,
        )
        frozen: FermiPacketFields | PacketFields = response
    else:
        net = parent
        root = net.fit_ground(rng, cfg.response)
        ground_seconds = perf_counter() - start
        logger.info("Scalar packet ground energy %.9f Ha", root.energy)
        fields = PacketFields(net, root, axes)
        result = train_packets(fields, z, pilot, cfg.response.batch_size)
        result.update(
            ground_energy=root.energy,
            ground_coefficients=root.coefficients,
            spectator_coefficients=np.asarray(net.core),
            radial_even=np.asarray(net.radial.even),
            radial_odd=np.asarray(net.radial.odd),
            source_centers=root.center,
        )
        frozen = fields
    training_seconds = perf_counter() - start - ground_seconds
    if ion is not None:
        ion_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3,)))
        result.update(ion.fit(cfg.response, ion_rng, seed, result["ground_energy"], z))
        logger.info(
            "Cation energy %.9f Ha, radial cutoff %.1f bohr", ion.energy, ion.radius
        )
    pool = PacketPool(frozen, cfg.response, rng, ion)
    result.update(
        method=cfg.method,
        packet_objective=cfg.packet.objective,
        pair_sampling=cfg.packet.pair_sampling,
        condition_ion=cfg.packet.condition_ion,
        polarize_ion=cfg.packet.polarize_ion,
        condition_pair=cfg.packet.condition_pair,
        perimetric=cfg.packet.perimetric,
        contact_radius=cfg.packet.contact_radius,
        cusp=cfg.packet.cusp,
        electrons=pool.fields.net.spins,
        integration="molecular_sobol",
        ground_seconds=ground_seconds,
        training_seconds=training_seconds,
        atoms=np.asarray(parent.atoms),
        charges=np.asarray(parent.charges),
        rank_tolerance=cfg.packet.rank_tolerance,
        axis_indices=axes,
    )
    ends = (len(axes) * width,)
    models = fit_response(pool, z, ends, result)
    validate(pool, models, z, result)
    result.update(packet_bounds(result, z))
    return result
