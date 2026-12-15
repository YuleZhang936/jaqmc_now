# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refine the ground and excited networks of a saved atomic window separately."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from jaqmc_contrib_excited.refinement import refine
from jaqmc_contrib_excited.singlet import Hidden, integrate, validate
from jaqmc_contrib_excited.subspace import diagonalize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--pilot-order", type=int, default=30)
    parser.add_argument("--validation-order", type=int, default=36)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for file in args.inputs:
        start = perf_counter()
        with np.load(file, allow_pickle=False) as data:
            seed = int(data["seed"])
            if args.validation_order <= max(
                args.order, args.pilot_order, int(data["order"])
            ):
                parser.error("Validation requires a finer grid than all training grids")
            m = Hidden(
                float(data["charge"]),
                data["decay"],
                data["kernel"],
                data["bias"],
                data["frequency"],
            )
            cg, cp = data["ground_weights"], data["state_weights"]
            shift = float(data["shift"])
        pilot = integrate(m, args.pilot_order, (cg, cp))
        eg = pilot.hg.item() / pilot.sg.item()
        e = np.diag(pilot.hp) / np.diag(pilot.sp)
        print("pilot energies", eg, e, flush=True)
        opts = dict(seed=seed, steps=args.steps, order=args.order)
        ground, gs_loss = refine(m, cg, np.array([eg]), "s", **opts)
        excited, p_loss = refine(m, cp, e, "p", **opts)
        print("initial/final objectives", gs_loss[[0, -1]], p_loss[[0, -1]], flush=True)
        fit = integrate(excited, args.pilot_order, (cg, cp), ground_model=ground)
        # Reorthogonalize and rotate within the optimized block alone.
        ritz = diagonalize(fit.sp, fit.hp)
        if len(ritz.energies) != len(e):
            raise ValueError("Refinement lost a state")
        cp = cp @ ritz.vectors
        val = integrate(excited, args.validation_order, (cg, cp), ground_model=ground)
        result = validate(val, fit.hg.item() / fit.sg.item(), ritz.energies)
        elapsed = perf_counter() - start
        print(seed, elapsed, result, flush=True)
        np.savez_compressed(
            args.output / file.name,
            allow_pickle=False,
            seed=seed,
            shift=shift,
            elapsed=elapsed,
            steps=args.steps,
            order=args.order,
            pilot_order=args.pilot_order,
            validation_order=args.validation_order,
            ground_weights=cg,
            state_weights=cp,
            gs_loss=gs_loss,
            p_loss=p_loss,
            initial_ground=eg,
            initial_energies=e,
            ground_decay=ground.decay,
            ground_kernel=ground.kernel,
            ground_bias=ground.bias,
            **asdict(excited),
            **asdict(result),
        )


if __name__ == "__main__":
    main()
