# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure coefficient-pool sensitivity with the trained response space frozen."""

import argparse
from pathlib import Path

import jax
import numpy as np
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.sampling import calibrate
from jaqmc_contrib_lit.training import Trainer
from jaqmc_contrib_lit.workflow import LITWorkflow

from jaqmc.utils.checkpoint import tree_from_npz
from jaqmc.utils.cli import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=91047)
    parser.add_argument("--counts", type=int, nargs="+", default=[65536, 65536, 262144])
    parser.add_argument("--validation", type=int, default=65536)
    args = parser.parse_args()
    with (args.directory / "lit_config.yaml").open() as stream:
        workflow = LITWorkflow.from_config([load_yaml(stream)])
    cfg = workflow.lit_config
    for count in [*args.counts, args.validation]:
        if count < cfg.response.chains or count % cfg.response.chains:
            parser.error("Sample counts must be positive multiples of the chain count")
    with (
        jax.enable_x64(),
        np.load(args.directory / "lit_spectrum.npz", allow_pickle=False) as archive,
    ):
        ground = load_ground(cfg.ground)
        if ground.step != int(archive["ground_step"]) or not np.isclose(
            ground.energy, float(archive["ground_energy"]), rtol=0, atol=1e-12
        ):
            parser.error("The ground checkpoint or energy changed since training")
        omega = archive["omega"]
        eta = float(archive["eta"])
        trainer = Trainer(ground, omega, eta, cfg.response, args.seed)
        trainer.p = tree_from_npz(archive, {"response_parameters": trainer.p})[
            "response_parameters"
        ]
        trainer.density = calibrate(
            trainer.net,
            trainer.p,
            trainer.guide,
            trainer.rng,
            cfg.response.presamples,
            cfg.response.batch_size,
            center=archive["source_centers"],
        )
        z = omega + 1j * eta
        spectra, norms, residuals, ritz = [], [], [], []
        for count in args.counts:
            _, c, _, e, _ = trainer.fit_fresh(z, count, count)
            _, _, measured = trainer.inspect(c, z, args.validation)
            spectra.append(measured["stationary"])
            norms.append(measured["norm"])
            residuals.append(measured["worst"])
            ritz.append(e)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(
                stream,
                allow_pickle=False,
                omega=omega,
                eta=eta,
                seed=args.seed,
                counts=args.counts,
                validation=args.validation,
                stationary=spectra,
                norm=norms,
                worst_relative_residual=residuals,
                **{f"ritz_{i}": e for i, e in enumerate(ritz)},
            )


if __name__ == "__main__":
    main()
