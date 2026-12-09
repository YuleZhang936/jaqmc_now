# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Settings for the shared molecular response space (atomic units)."""

from dataclasses import field

from pydantic import Field

from jaqmc.utils.config import configurable_dataclass


@configurable_dataclass
class FrequencyGridConfig:
    """Uniform grid or explicit ordered frequencies in Hartree."""

    minimum: float = 0.0
    maximum: float = 1.0
    points: int = 101
    values: tuple[float, ...] = ()


@configurable_dataclass
class GroundStateConfig:
    """Checkpoint file or training directory and optional energy override."""

    checkpoint_path: str = ""
    energy: float | None = Field(default=None, allow_inf_nan=False)


@configurable_dataclass
class ChannelConfig:
    """Single-ionization close-coupling basis and radial mesh.

    Args:
        basis: Gaussian basis for residual-ion orbitals.
        active_orbitals: Number of lowest ionic orbitals in the CI expansion.
        roots: Number of doublet ionic states.
        lmax: Largest outgoing-electron angular momentum.
        radius: Matching radius about the center of nuclear charge in bohr.
        inner_step: Maximum inner spline knot spacing in bohr.
        outer_step: Numerov grid spacing in bohr.
    """

    basis: str = "cc-pvtz"
    active_orbitals: int = Field(default=8, ge=1)
    roots: int = Field(default=1, ge=1)
    lmax: int = Field(default=1, ge=1, le=4)
    radius: float = Field(default=12.0, gt=0, allow_inf_nan=False)
    inner_step: float = Field(default=0.8, gt=0, allow_inf_nan=False)
    outer_step: float = Field(default=0.16, gt=0, allow_inf_nan=False)


@configurable_dataclass
class ResponseConfig:
    """Shared compact features and independent randomized quadrature.

    Args:
        features: Number of compact correlation features per dipole component.
        train_power: Base-two log of the training sample count.
        validation_power: Base-two log of samples in each validation scramble.
        validation_groups: Independent scrambles for integration errors.
        batch_size: Number of configurations per neural evaluation.
        rcond: Singular-value cutoff on column-normalized least squares.
    """

    features: int = Field(default=48, ge=1)
    train_power: int = Field(default=14, ge=5, le=24)
    validation_power: int = Field(default=13, ge=5, le=24)
    validation_groups: int = Field(default=3, ge=2)
    batch_size: int = Field(default=128, ge=1)
    rcond: float = Field(default=1e-8, gt=0, lt=1)


@configurable_dataclass
class LITConfig:
    """Centered electric dipole response for a real closed-shell NQS ground state."""

    axes: str = "z"
    eta: float = Field(default=0.003, gt=0, allow_inf_nan=False)
    omega: FrequencyGridConfig = field(default_factory=FrequencyGridConfig)
    ground: GroundStateConfig = field(default_factory=GroundStateConfig)
    channels: ChannelConfig = field(default_factory=ChannelConfig)
    response: ResponseConfig = field(default_factory=ResponseConfig)
