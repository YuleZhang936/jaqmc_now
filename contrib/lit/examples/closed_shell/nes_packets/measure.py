# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure raw ten-state spectra on matched configurations for each initialization."""

from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_lit.config import NESConfig
from jaqmc_contrib_lit.nes import NESNetwork
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.nes_training import frozen_parameters
from jaqmc_contrib_lit.sampling import batched
from upath import UPath

HERE = Path(__file__).resolve().parent


def measure(label: str) -> None:
    """Save three independent sets of real-space moments for the raw states."""
    opt = NESConfig(states=10, checkpoint=str(HERE / "checkpoints" / f"{label}.npz"))
    net = NESNetwork(opt)
    p, _ = frozen_parameters(net, 3842, UPath(HERE))

    @jax.jit
    def fields(params: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return jax.vmap(lambda y: net.action(lambda r: net.states(params, r), y))(x)

    rng = np.random.default_rng(912342)
    molecular_sobol(net, rng, 32768)  # Reserve the pilot scramble.
    moments = []
    for _ in range(3):
        x, logq = molecular_sobol(net, rng, 65536)
        v, h = batched(lambda y: fields(p, y), x, 2048)
        weight = np.exp(-logq[:, None] / 2) / np.sqrt(len(x))
        v *= weight
        h *= weight
        d = -x[:, :, 2].sum(1)
        moments.append(np.stack((v.T @ v, v.T @ h, h.T @ h, v.T @ (d[:, None] * v))))
    np.savez_compressed(HERE / "results" / f"{label}_raw.npz", moments=moments)


if __name__ == "__main__":
    with jax.enable_x64():
        for name in ("dz", "tz"):
            measure(name)
