# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Train one fresh joint NES block using JaQMC's VMC stage and checkpoints."""

import argparse
from pathlib import Path

from jaqmc_contrib_excited.geminal import PairedStates
from jaqmc_contrib_excited.nes import PairedTraining


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--nucleus",
        type=float,
        nargs=4,
        action="append",
        required=True,
        metavar=("Z", "X", "Y", "ZPOS"),
        help="Repeat for each center, in bohr",
    )
    parser.add_argument("--electrons", type=int)
    parser.add_argument("--sector", choices=["s", "p", "all"], required=True)
    parser.add_argument("--states", type=int, default=1)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--pair-slope", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if any(not row[0].is_integer() for row in args.nucleus):
        parser.error("Nuclear charges must be integers")
    if any(args.output.glob("train_ckpt_*.npz")):
        parser.error("Use a fresh output directory for each independent block")
    charges = tuple(int(row[0]) for row in args.nucleus)
    atoms = tuple((x, y, z) for _, x, y, z in args.nucleus)
    model = PairedStates(
        charges=charges,
        atoms=atoms,
        electrons=sum(charges) if args.electrons is None else args.electrons,
        states=args.states,
        sector=args.sector,
        width=args.width,
        pair_slope=args.pair_slope,
    )
    run = PairedTraining(model=model)
    run.jax.enable_x64 = True
    run.config.save_path = str(args.output)
    run.config.seed = args.seed
    run.train.run.burn_in = 60
    run.train.run.iterations = args.steps
    run.train.run.stop_on_nan = True
    run.train.grads.clip_scale = 6.0
    run.config.batch_size = args.batch
    run.initialize_runtime()
    run()


if __name__ == "__main__":
    main()
