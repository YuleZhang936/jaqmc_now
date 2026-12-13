# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compute validation curves separately from the real-space training runs."""

import sys
from pathlib import Path

import numpy as np
import yaml
from jaqmc_contrib_lit.cisd import dipole_measure
from jaqmc_contrib_lit.config import CISDConfig, LITConfig
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "cisd"))


def reference(name: str) -> None:
    """Save independent molecular controls at the solver's grid and width."""
    from prolate import parallel_response

    cfg = LITConfig(**yaml.safe_load((HERE / f"{name}.yml").read_text())["lit"])
    grid = cfg.omega
    omega = np.linspace(grid.minimum, grid.maximum, grid.points)
    results: dict = {}
    if name == "h2plus":
        for n, lmax in ((90, 12), (110, 14)):
            y = parallel_response(omega, cfg.eta, 2.0, n, lmax, 0.48, 1.5)
            results[f"prolate_{n}"] = y
    else:
        for basis in ("aug-cc-pvdz", "aug-cc-pvtz"):
            opt = CISDConfig(
                system=cfg.packet.system,
                frozen_core=int(name == "lih"),
                diffuse_layers=2,
            )
            ref = dipole_measure(opt, (2,), basis)
            y = np.zeros_like(omega)
            for i in range(0, len(ref.energy), 256):
                sl = slice(i, i + 256)
                y += ref.strength[sl, 0] @ (
                    1 / ((ref.energy[sl, None] - omega) ** 2 + cfg.eta**2)
                )
            results[basis] = y
            peaks = find_peaks(y, prominence=10)[0][:3]
            print(name, basis, ref.ground, np.c_[omega[peaks], y[peaks]])
    np.savez_compressed(HERE / "results" / f"{name}_ref.npz", omega=omega, **results)


if __name__ == "__main__":
    for label in ("hehplus", "h3plus", "h2plus", "lih", "h2"):
        reference(label)
