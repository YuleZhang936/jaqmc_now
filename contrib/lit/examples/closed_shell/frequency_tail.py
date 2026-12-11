# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Integrate a saved response with independently scaled radial proposals."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_lit.frequency import FrequencyBank
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.sampling import Guide, batched
from jaqmc_contrib_lit.workflow import LITWorkflow

from jaqmc.utils.checkpoint import tree_from_npz
from jaqmc.utils.cli import load_yaml


def integrate(directory: Path, groups: int, count: int, seed: int) -> dict:
    """Integrate each fixed response on independent normalized guide draws.

    Returns:
        Per-group norms and cumulative tail mass on the original frequency grid.
    """
    with (directory / "lit_config.yaml").open() as f:
        wf = LITWorkflow.from_config([load_yaml(f)])
    cfg = wf.lit_config
    rng = np.random.default_rng(seed)
    ground = load_ground(cfg.ground)
    bank = FrequencyBank(ground, wf.axes)
    with np.load(directory / "frequency_best.npz") as saved:
        params = tree_from_npz(
            saved, {"networks": bank.initialize(cfg.frequency.functions, rng)}
        )["networks"]
        gains, center = saved["gains"], saved["center"]
    with np.load(directory / "lit_spectrum.npz") as fitted:
        omega = fitted["omega"]
        coefficients = fitted["refit_coefficients"]
    batch = cfg.frequency.batch_size
    axes = np.asarray(wf.axes)
    radii = (5.0, 15.0, 40.0)
    lengths = (128.0, 512.0, 2048.0)
    observed = []
    for last in lengths:
        guide = Guide(bank.atoms, bank.charges, bank.ne, np.geomspace(1, last, 4))
        for group in range(groups):
            x = guide.sample(rng, count)
            importance = np.exp(-guide.logpdf(x) / 2)
            (g,) = batched(bank.batched_ground, x, batch)
            (heads,) = batched(bank.batched_values, x, batch, params)
            source = g[:, None] * (center - x.sum(1))[:, axes]
            v = np.column_stack((source, heads * gains)) * importance[:, None]
            den = np.sum((g * importance) ** 2)
            radius = (
                np.linalg.norm(x[:, :, None, :] - np.asarray(bank.atoms), axis=-1)
                .min(2)
                .max(1)
            )
            masses = []
            for use in (np.ones(count, dtype=bool), *(radius > r for r in radii)):
                vr = np.linalg.qr(v[use], mode="r")
                masses.append((abs(vr @ coefficients) ** 2).sum(1) / den)
            observed.append(masses)
    return dict(
        omega=omega,
        guide_max_length=lengths,
        tail_radii=radii,
        seed=seed,
        samples_per_group=count,
        norm_by_group=np.asarray(observed).reshape(
            len(lengths), groups, 1 + len(radii), len(omega), len(axes)
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--count", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=16439)
    args = ap.parse_args()
    with jax.enable_x64():
        result = integrate(args.run, args.groups, args.count, args.seed)
    np.savez_compressed(args.output, **result)
