# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent weighted-field samples from a frozen frequency checkpoint."""

import logging
from pathlib import Path

import jax
import numpy as np
from upath import UPath

from jaqmc.utils.checkpoint import tree_from_npz
from jaqmc.utils.cli import load_yaml
from jaqmc_contrib_lit.frequency_run import FrequencyExperiment, FrequencySampler
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.sampling import Density
from jaqmc_contrib_lit.workflow import LITWorkflow, _write_archive

logger = logging.getLogger(__name__)


def restore(directory: Path, seed: int) -> tuple[FrequencyExperiment, int]:
    """Load the selected response and its sampling density.

    Returns:
        Frozen experiment and the selected training step.

    Raises:
        ValueError: The checkpoint, spectrum or physical parent disagree.
    """
    with (directory / "lit_config.yaml").open() as stream:
        wf = LITWorkflow.from_config([load_yaml(stream)])
    wf.logging.apply()
    cfg = wf.lit_config
    if cfg.method != "frequency_galerkin":
        raise ValueError("A frequency_galerkin checkpoint is required")
    with np.load(directory / "lit_spectrum.npz") as result:
        ground_path = UPath(cfg.ground.checkpoint_path)
        if ground_path.is_dir():
            cfg.ground.checkpoint_path = str(
                ground_path / f"train_ckpt_{int(result['ground_step']):06d}.npz"
            )
        ground = load_ground(cfg.ground)
        if ground.step != int(result["ground_step"]) or not np.isclose(
            ground.energy, result["ground_energy"], rtol=0, atol=1e-12
        ):
            raise ValueError("Ground checkpoint does not match the saved spectrum")
        exp = FrequencyExperiment(ground, cfg, wf.omega, wf.axes, seed)
        with np.load(directory / "frequency_best.npz") as ckpt:
            step = int(ckpt["step"])
            if (
                step != int(result["selected_step"])
                or not np.array_equal(ckpt["axes"], exp.axes)
                or not np.array_equal(ckpt["gamma"], result["mixing"])
                or not np.array_equal(ckpt["poles"], result["training_poles"])
                or not np.array_equal(exp.z, result["omega"] + 1j * result["eta"])
            ):
                raise ValueError("Selected checkpoint and spectrum disagree")
            exp.p = jax.tree.map(
                jax.numpy.asarray, tree_from_npz(ckpt, {"networks": exp.p})["networks"]
            )
            exp.gains = ckpt["gains"]
            exp.gamma, exp.poles = ckpt["gamma"], ckpt["poles"]
            exp.density = Density(ckpt["center"], ckpt["norms"])
    return exp, step


def sample_factor(exp: FrequencySampler, count: int) -> tuple[np.ndarray, float]:
    """Return a compact joint [AB,B] factor and ground norm on fresh chains."""
    opt = exp.opt
    chain = exp.chain(opt.eval_chains)
    blocks = []
    g2 = 0.0
    while count:
        chunk = min(count, opt.fit_samples)
        v, w, g, _, _ = exp.fields(chunk, chain)
        blocks.append(np.linalg.qr(np.column_stack((w, v)), mode="r"))
        g2 += g @ g
        count -= chunk
    return np.asarray(np.linalg.qr(np.vstack(blocks), mode="r")), g2


def collect(run: Path, output: Path, seed: int, repeats: int, gradients: int) -> None:
    """Save independent fit/blind QR factors and fixed-parameter gradient cosines."""
    exp, step = restore(run, seed)
    opt = exp.opt
    output.mkdir(parents=True, exist_ok=True)

    fit, denominators = [], []
    sizes = [opt.fit_samples, 4 * opt.fit_samples]
    for size in sizes:
        row, ground_norms = [], []
        for i in range(repeats):
            r, den = sample_factor(exp, size)
            row.append(r)
            ground_norms.append(den)
            logger.info(
                "Frozen-space fit samples %d, replicate %d/%d", size, i + 1, repeats
            )
        fit.append(row)
        denominators.append(ground_norms)
    blind = [sample_factor(exp, opt.blind_samples) for _ in range(opt.blind_groups)]
    _write_archive(
        UPath(output / "fields.npz"),
        dict(
            fit=fit,
            fit_g2=denominators,
            fit_sizes=sizes,
            blind=[b[0] for b in blind],
            blind_g2=[b[1] for b in blind],
            blind_samples=opt.blind_samples,
            axes=exp.axes,
            gamma=exp.gamma,
            poles=exp.poles,
            z=exp.z,
            train_z=exp.train_z,
            weight=exp.quad,
            rank_tolerance=opt.rank_tolerance,
            seed=seed,
            step=step,
        ),
    )
    if gradients:
        cosines, norms, losses = [], [], []
        layouts = [(opt.chains, opt.draws)]
        if opt.draws % 4 == 0:
            layouts.append((4 * opt.chains, opt.draws // 4))
        layouts.append((4 * opt.chains, opt.draws))
        for chains, draws in layouts:
            group, loss = [], []
            for _ in range(gradients):
                val, parts = exp.gradient(exp.chain(chains), chains * draws)
                group.append(
                    [
                        np.concatenate(
                            [np.asarray(p).ravel() for p in jax.tree.leaves(part)]
                        )
                        for part in parts
                    ]
                )
                loss.append(float(val))
            blocks = [np.stack(x) for x in zip(*group, strict=True)]
            norm = [np.linalg.norm(x, axis=1) for x in blocks]
            unit = [
                x / np.where(n[:, None] > 0, n[:, None], 1.0)
                for x, n in zip(blocks, norm, strict=True)
            ]
            cosines.append([u @ u.T for u in unit])
            norms.append(norm)
            losses.append(loss)
        _write_archive(
            UPath(output / "gradients.npz"),
            dict(
                layouts=layouts,
                seed=seed,
                step=step,
                names=["networks", "mixing", "poles"],
                cosine=cosines,
                norms=norms,
                losses=losses,
            ),
        )
