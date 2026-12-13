# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Settings for the shared molecular response space (atomic units)."""

from dataclasses import field
from typing import Literal

import numpy as np
from pydantic import Field

from jaqmc.app.molecule.config import MoleculeConfig
from jaqmc.utils.config import configurable_dataclass


@configurable_dataclass
class FrequencyGridConfig:
    """Uniform grid or ordered frequencies in Hartree.

    Args:
        minimum: First uniform grid frequency.
        maximum: Last uniform grid frequency.
        points: Number of uniform grid points, including endpoints.
        values: Ordered explicit frequencies overriding the uniform grid.
    """

    minimum: float = 0.0
    maximum: float = 1.0
    points: int = 101
    values: tuple[float, ...] = ()


@configurable_dataclass
class GroundStateConfig:
    """Frozen molecular reference.

    Args:
        checkpoint_path: Molecular checkpoint file or training directory.
        energy: Ground energy in Hartree overriding the training statistics.
    """

    checkpoint_path: str = ""
    energy: float | None = Field(default=None, allow_inf_nan=False)


@configurable_dataclass
class ResponseConfig:
    """Frequency-shared neural space and molecular training protocol.

    Args:
        fit_samples: Independent first orbital matrix-fit sample count.
        orbital_bootstrap: Chain-block resamples for final orbital validation.
        low_state_steps: Adam budget per multistate trace fit.
        correction_steps: Adam budget for each source-driven pair.
        orbital_monitor_steps: Updates between independent enrichment checks.
        refit_samples: Independent second orbital matrix-fit sample count.
        heads: Initial number of trainable shared functions.
        determinants: Initial spin-block determinant products per head.
        batch_size: Configuration chunk size for neural derivatives.
        chains: Independent chains in each Monte Carlo pool.
        draws: Retained configurations per training chain and update.
        warmup_sweeps: Adaptive sweeps when starting an independent pool.
        between_sweeps: Sweeps separating retained configurations.
        presamples: Independent guide draws for centers and initial norms.
        monitor_samples: Configurations in each independent training monitor.
        final_samples: New configurations for the final coefficient fit.
        blind_samples: New configurations in each frozen-coefficient blind group.
        blind_groups: Independent blind groups.
        bootstrap: Chain-block bootstrap resamples per group.
        segment_steps: Adam updates between full-grid monitoring checks.
        max_steps: Total accepted-segment update budget.
        learning_rate: Initial Adam step size.
        max_pool_doublings: Maximum sample growth relative to initial pool size.
        rank_tolerance: Relative numerical eigenvalue threshold of the neural overlap.
    """

    low_state_steps: int = Field(default=2000, ge=1)
    correction_steps: int = Field(default=1000, ge=1)
    orbital_monitor_steps: int = Field(default=250, ge=1)
    orbital_bootstrap: int = Field(default=2000, ge=2)
    fit_samples: int = Field(default=65536, ge=16)
    refit_samples: int = Field(default=131072, ge=16)
    heads: int = Field(default=32, ge=1)
    determinants: int = Field(default=16, ge=1)
    batch_size: int = Field(default=512, ge=1)
    chains: int = Field(default=1024, ge=2)
    draws: int = Field(default=4, ge=1)
    warmup_sweeps: int = Field(default=200, ge=1)
    between_sweeps: int = Field(default=10, ge=1)
    presamples: int = Field(default=65536, ge=16)
    monitor_samples: int = Field(default=65536, ge=16)
    final_samples: int = Field(default=262144, ge=16)
    blind_samples: int = Field(default=131072, ge=16)
    blind_groups: int = Field(default=5, ge=2)
    bootstrap: int = Field(default=128, ge=2)
    segment_steps: int = Field(default=500, ge=1)
    max_steps: int = Field(default=10000, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    max_pool_doublings: int = Field(default=3, ge=0)
    rank_tolerance: float = Field(default=1e-8, gt=0, lt=1)


@configurable_dataclass
class FrequencyTrainingConfig:
    """Joint frequency-domain training, with counts in configurations.

    Args:
        functions: Independent full FermiNet copies in addition to the sources.
        poles: Shared real frequencies of the training expansion.
        steps: Number of joint Adam updates.
        schedule_steps: Cosine decay horizon, retained for short diagnostic runs.
        monitor_every: Updates between independent full-grid evaluations.
        chains: Persistent training chains.
        draws: Retained configurations per training chain and update.
        warmup_sweeps: Adaptation sweeps per new chain.
        between_sweeps: Sweeps between retained configurations.
        batch_size: Walker chunk for Hamiltonian derivatives and backpropagation.
        presamples: Independent guide draws for column scales.
        monitor_samples: Configurations per development check.
        fit_samples: Configurations in each of the two final matrix fits.
        blind_samples: Configurations per blind group.
        blind_groups: Number of independent blind groups.
        eval_chains: Parallel chains for development, refits and blind measurements.
        network_lr: Initial Adam learning rate for the independent networks.
        mixing_lr: Initial learning rate for the real mixing matrices.
        pole_lr: Initial learning rate for pole positions in Hartree.
        rank_tolerance: Relative overlap cutoff for the neural complement.
    """

    functions: int = Field(default=24, ge=1)
    poles: int = Field(default=128, ge=2)
    steps: int = Field(default=10000, ge=1)
    schedule_steps: int = Field(default=10000, ge=1)
    monitor_every: int = Field(default=500, ge=1)
    chains: int = Field(default=64, ge=2)
    draws: int = Field(default=64, ge=1)
    warmup_sweeps: int = Field(default=100, ge=1)
    between_sweeps: int = Field(default=1, ge=1)
    batch_size: int = Field(default=32, ge=1)
    presamples: int = Field(default=65536, ge=16)
    monitor_samples: int = Field(default=8192, ge=16)
    fit_samples: int = Field(default=131072, ge=16)
    blind_samples: int = Field(default=65536, ge=16)
    blind_groups: int = Field(default=5, ge=2)
    eval_chains: int = Field(default=256, ge=2)
    network_lr: float = Field(default=1e-4, gt=0)
    mixing_lr: float = Field(default=2e-3, gt=0)
    pole_lr: float = Field(default=1e-3, gt=0)
    rank_tolerance: float = Field(default=1e-8, gt=0, lt=1)


@configurable_dataclass
class PacketConfig:
    """Single-ground real-space neural dipole response.

    Args:
        system: Geometry for a scalar readout. FermiNet uses checkpoint geometry.
        ion_modes: Additional radial frequencies for each ionic channel.
        ion_width: Short-range neural features coupled to the same ion.
        ion_checkpoint: Cation FermiNet for a many-electron residual ion.
        pair_checkpoint: Residual dication for a correlated active pair.
        pair_sampling: Sample a second valence electron opposite to the diffuse spin.
        contact_radius: Electron contact radius in bohr for ionic product features.
        perimetric: Fit positive decay rates along the three pair coordinates.
        condition_pair: Train the dependence of the residual ion on the active pair.
        condition_ion: Couple short-range cation features to the outgoing electron.
        polarize_ion: Include a cation dipole along the field of the outgoing electron.
        cusp: Enforce nuclear and opposite-spin cusp slopes on active pairs.
        objective: Maximize the correction-vector lower functional or minimize
            the log ratio of the upper and lower functionals.
        environment: Couple the active pair to signed nuclear distance moments.
        packet_width: Dipole features per axis. Two thirds seed the scalar layer.
        packet_steps: Adam updates, or zero for the frozen-feature control.
        packet_rate: Initial hidden-layer learning rate.
        packet_shifts: Uniform training shifts over the requested band.
        pilot_samples: Independent Sobol points for optimizing the hidden layer.
        rank_tolerance: Relative cutoff on normalized feature overlap eigenvalues.
    """

    system: MoleculeConfig = field(default_factory=MoleculeConfig)
    ion_modes: int = Field(default=0, ge=0)
    ion_width: int = Field(default=0, ge=0)
    ion_checkpoint: str = ""
    pair_checkpoint: str = ""
    pair_sampling: bool = False
    contact_radius: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    perimetric: bool = False
    condition_pair: bool = False
    condition_ion: bool = False
    polarize_ion: bool = False
    cusp: bool = False
    objective: Literal["lower", "ratio"] = "lower"
    environment: bool = False
    packet_width: int = Field(default=192, ge=3)
    packet_steps: int = Field(default=100, ge=0)
    packet_rate: float = Field(default=0.002, gt=0, allow_inf_nan=False)
    packet_shifts: int = Field(default=16, ge=2)
    pilot_samples: int = Field(default=8192, ge=2)
    rank_tolerance: float = Field(default=1e-11, gt=0, lt=1)

    @property
    def local_width(self) -> int:
        """Return the total number of compact cation features per axis."""
        return self.ion_width * (1 + int(self.condition_ion) + int(self.polarize_ion))


@configurable_dataclass
class NESConfig:
    """Static natural excited states and frozen last-layer response.

    Args:
        system: All-electron geometry and spin populations.
        states: Number of jointly optimized states including the ground state.
        determinants: Spin-block determinant products per state.
        layers: Number of shared interaction layers.
        width: Final single-electron feature count before the constant feature.
        pair_width: Pair feature count.
        hf_basis: PySCF basis for ordered orbital initialization.
        pretrain_steps: Orbital regression updates.
        steps: Static NES energy updates.
        walkers: Joint configurations per NES update.
        moves: Metropolis proposals per joint walker per update.
        learning_rate: Initial Adam rate for the energy trace.
        spin_penalty: Coefficient of total spin squared during training in Ha.
        projection: Symmetry of the frozen response. Two opposite-spin electrons
            support ``singlet``. For inversion-symmetric geometries,
            ``singlet_odd`` also selects even ground and odd response parity.
        integration: Frozen-state integration by Markov chains or independent
            randomized Sobol rules centered on the nuclei.
        tail_weight: Weight of the normalized diffuse proposal in the matrix density.
        rank_tolerance: Relative cutoff on the source-orthogonal correlation matrix.
        folded_spectrum: Restrict the response to the sources and low-variance
            modes within the requested frequency window before diagonalization.
        envelope_scales: Distinct positive decay multipliers below one for
            single orbital replacements in every frozen NES state.
        radial_order: Polynomial degree of correlated opposite-spin replacements.
            With no extensions the orbital derivatives apply.
        packet_width: Width of the optional real-space sine network. Its
            readouts augment the ground and the dipole-active NES space.
        packet_steps: Adam updates of the response hidden parameters on a
            separate integration pool. Zero freezes the initial features.
        packet_rate: Initial learning rate for these updates.
        packet_shifts: Uniform training shifts over the requested band.
        krylov_steps: Number of block Krylov iterations in an orthonormal
            molecular determinant basis. Zero selects the real-space method.
        response_basis: Orbital basis for Krylov expansion, defaulting to hf_basis.
        diffuse_layers: Additional even-tempered s and p shells per nucleus.
        frozen_core: Number of doubly occupied orbitals held fixed in Krylov mode.
        active_orbitals: Number of consecutive orbitals above the frozen core.
            Zero includes all remaining orbitals.
        checkpoint: Frozen NES parameters for repeating the matrix integration.
        save_steps: Intermediate energy updates at which to save frozen networks.
        second_order_columns: Increasing prefix sizes of the graph-pivoted second
            derivatives. An empty tuple keeps the first-order calculation.
        pilot_samples: Independent configurations for graph-norm selection.
        screen_tolerance: Minimum residual length for a normalized graph column.
        diagnostic_omega: Frequencies for a separate minimum-residual fit in Ha.
        diagnostic_samples: Independent configurations for the diagnostic fit.
    """

    system: MoleculeConfig = field(default_factory=MoleculeConfig)
    states: int = Field(default=5, ge=1)
    determinants: int = Field(default=1, ge=1)
    layers: int = Field(default=4, ge=1)
    width: int = Field(default=64, ge=1)
    pair_width: int = Field(default=16, ge=1)
    hf_basis: str = "aug-cc-pvtz"
    pretrain_steps: int = Field(default=10000, ge=1)
    steps: int = Field(default=50000, ge=1)
    walkers: int = Field(default=20480, ge=2)
    moves: int = Field(default=30, ge=1)
    learning_rate: float = Field(default=0.0003, gt=0)
    spin_penalty: float = Field(default=0.0, ge=0)
    projection: Literal["none", "singlet", "singlet_odd"] = "none"
    integration: Literal["mcmc", "atomic_sobol", "molecular_sobol"] = "mcmc"
    tail_weight: float = Field(default=0.05, ge=0)
    rank_tolerance: float = Field(default=1e-6, gt=0, lt=1)
    folded_spectrum: bool = False
    envelope_scales: tuple[float, ...] = ()
    radial_order: int = Field(default=0, ge=0, le=8)
    packet_width: int = Field(default=0, ge=0)
    packet_steps: int = Field(default=0, ge=0)
    packet_rate: float = Field(default=0.002, gt=0, allow_inf_nan=False)
    packet_shifts: int = Field(default=16, ge=2)
    krylov_steps: int = Field(default=0, ge=0)
    response_basis: str = ""
    diffuse_layers: int = Field(default=0, ge=0)
    frozen_core: int = Field(default=0, ge=0)
    active_orbitals: int = Field(default=0, ge=0)
    checkpoint: str = ""
    save_steps: tuple[int, ...] = ()
    second_order_columns: tuple[int, ...] = ()
    pilot_samples: int = Field(default=8192, ge=2)
    screen_tolerance: float = Field(default=1e-7, gt=0, lt=1)
    diagnostic_omega: tuple[float, ...] = ()
    diagnostic_samples: int = Field(default=8192, ge=2)

    @property
    def extended_response(self) -> bool:
        return bool(self.envelope_scales or self.radial_order or self.packet_width)

    def __post_init__(self) -> None:
        if self.projection != "none" and self.system.electron_spins != (1, 1):
            raise ValueError("Singlet projection requires one electron of each spin")
        if self.projection == "singlet_odd":
            atoms = self.system.atoms
            coords = np.array([a.coords for a in atoms])
            z = np.array([a.charge for a in atoms])
            rel = coords - np.average(coords, axis=0, weights=z)
            paired = np.linalg.norm(rel[:, None] + rel, axis=2) < 1e-10
            if not (paired & (z[:, None] == z)).any(axis=1).all():
                raise ValueError("Odd dipole projection requires inversion symmetry")
        if self.integration == "atomic_sobol" and (
            len(self.system.atoms) != 1 or sum(self.system.electron_spins) != 2
        ):
            raise ValueError("Atomic Sobol integration requires a two-electron atom")
        self._validate_orbitals()
        self._validate_packets()
        scales = self.envelope_scales
        if len(set(scales)) != len(scales) or any(not 0 < a < 1 for a in scales):
            raise ValueError(
                "Envelope scales must be distinct and between zero and one"
            )
        if self.radial_order and (
            min(self.system.electron_spins) < 1 or self.integration == "mcmc"
        ):
            raise ValueError(
                "Radial products require opposite spins and Sobol integration"
            )
        if self.extended_response and (
            self.second_order_columns or self.folded_spectrum
        ):
            raise ValueError(
                "Extended response replaces derivative screening and folding"
            )

    def _validate_packets(self) -> None:
        if self.packet_steps and not self.packet_width:
            raise ValueError("Packet optimization requires a positive packet_width")
        if 0 < self.packet_width < 3:
            raise ValueError("At least three packet neurons are required")
        if self.packet_width and (
            self.integration == "mcmc" or self.radial_order or self.envelope_scales
        ):
            raise ValueError("Packet training requires Sobol integration alone")

    def _validate_orbitals(self) -> None:
        if self.krylov_steps:
            if (
                self.integration == "mcmc"
                or self.extended_response
                or self.folded_spectrum
                or self.second_order_columns
                or self.diagnostic_omega
            ):
                raise ValueError(
                    "Krylov expansion requires Sobol sampling and a bare NES ensemble"
                )
            if self.frozen_core > min(
                self.system.electron_spins
            ) or 2 * self.frozen_core >= sum(self.system.electron_spins):
                raise ValueError("The frozen core must leave active electrons")
        elif (
            self.response_basis
            or self.frozen_core
            or self.active_orbitals
            or self.diffuse_layers
        ):
            raise ValueError("Orbital space settings require positive krylov_steps")


@configurable_dataclass
class CISDConfig:
    """Fixed excitation rank and optional continuation of the dipole resolvent.

    Args:
        system: All-electron molecule, coordinates and spin populations.
        basis: PySCF orbital basis for the primary spectrum.
        frozen_core: Number of lowest doubly occupied orbitals to hold fixed.
        uncontract: Expand contracted Gaussian shells into primitive functions.
        diffuse_layers: Extra radial shells per channel at the nuclear charge center.
        diffuse_lmax: Highest angular momentum of the additional shells.
        diffuse_ratio: Ratio of successive exponents, tightest to most diffuse.
        smaller_basis: Optional second basis for excitation energy extrapolation.
        cardinal: Cardinal number of the primary member of a consecutive basis pair.
        extrapolation_power: Power for inverse cardinal extrapolation.
        continuum: Continue the complex response around the ionization threshold.
        fit_width: Fixed scale in Hartree for pole matching and continuation.
        continuation_tolerance: Relative accuracy for adaptive rational fits.
        max_memory_mb: Approximate memory budget for integrals and dense CI blocks.
    """

    system: MoleculeConfig = field(default_factory=MoleculeConfig)
    basis: str = "aug-cc-pvdz"
    frozen_core: int = Field(default=0, ge=0)
    uncontract: bool = False
    diffuse_layers: int = Field(default=0, ge=0)
    diffuse_lmax: int = Field(default=1, ge=0)
    diffuse_ratio: float = Field(default=1.65, gt=1.0, allow_inf_nan=False)
    smaller_basis: str = ""
    cardinal: int = Field(default=0, ge=0)
    extrapolation_power: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    continuum: bool = False
    fit_width: float = Field(default=0.003, gt=0.0, allow_inf_nan=False)
    continuation_tolerance: float = Field(default=3.0e-5, gt=0.0, lt=1.0)
    max_memory_mb: int = Field(default=4000, gt=0)

    def __post_init__(self) -> None:
        if self.smaller_basis and (
            self.cardinal < 2 or self.smaller_basis == self.basis
        ):
            raise ValueError("Extrapolation requires distinct bases and cardinal >= 2")
        if (
            self.system.pp
            or min(self.system.electron_spins) < 0
            or sum(self.system.electron_spins) < 1
            or any(a.charge != a.atomic_number for a in self.system.atoms)
        ):
            raise ValueError("CISD requires a physical all-electron molecule")


@configurable_dataclass
class LITConfig:
    """Full-space dipole response in atomic units.

    Args:
        method: Molecular response solver.
        cisd: Molecular singles and doubles spectrum settings.
        packet: Single-ground neural response options.
        nes: Static multistate wavefunction and training options.
        frequency: Joint two-stage training and validation options.
        axes: Cartesian diagonal views to include in the spectrum archive.
        eta: Target Lorentz half-width in Hartree.
        omega: Frequency grid shared by training and evaluation.
        ground: Frozen signed ground state and energy.
        response: Neural representation, sampling and training controls.
    """

    method: Literal[
        "cisd",
        "neural_packets",
        "ferminet_packets",
        "nes_vmc",
        "frequency_galerkin",
        "orbital_tangent",
        "neural_galerkin",
    ] = "frequency_galerkin"
    cisd: CISDConfig = field(default_factory=CISDConfig)
    packet: PacketConfig = field(default_factory=PacketConfig)
    nes: NESConfig = field(default_factory=NESConfig)
    frequency: FrequencyTrainingConfig = field(default_factory=FrequencyTrainingConfig)
    axes: str = "xyz"
    eta: float = Field(default=0.003, gt=0, allow_inf_nan=False)
    omega: FrequencyGridConfig = field(default_factory=FrequencyGridConfig)
    ground: GroundStateConfig = field(default_factory=GroundStateConfig)
    response: ResponseConfig = field(default_factory=ResponseConfig)
