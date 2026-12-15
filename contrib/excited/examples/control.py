# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check the high-state selection against seven ordered roots and feature ablations."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from jaqmc_contrib_excited.singlet import Hidden, Integrals, integrate, validate
from jaqmc_contrib_excited.subspace import diagonalize, interior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--charge", type=float, default=2.0)
    parser.add_argument("--shift", type=float, required=True)
    parser.add_argument("--order", type=int, default=36)
    parser.add_argument("--validation-order", type=int, default=42)
    args = parser.parse_args()
    if args.order >= args.validation_order:
        parser.error("Validation requires a finer grid")
    args.output.mkdir(parents=True, exist_ok=True)
    hidden = Hidden.initialize(args.charge, 96, args.seed)
    data = integrate(hidden, args.order)
    gs = diagonalize(data.sg, data.hg, 1e-9, lowest=1)
    ordered = diagonalize(data.sp, data.hp, 1e-9, lowest=7)
    window = interior(data.sp, data.hp, args.shift, 3, seed=args.seed, cutoff=1e-9)
    matches = np.abs(ordered.vectors.T @ data.sp @ window.vectors) ** 2
    print("Squared projections onto the lowest seven P states", matches, flush=True)
    # The ablations use the same S ground state and the same shift.
    width = hidden.bias.size
    columns = [ordered.vectors, window.vectors]
    energies = [ordered.energies, window.energies]
    for sel in (slice(width), slice(width, None)):
        reduced = diagonalize(data.sp[sel, sel], data.hp[sel, sel], 1e-9)
        nearest = np.sort(np.argsort(np.abs(reduced.energies - args.shift))[:3])
        weights = np.zeros_like(window.vectors)
        weights[sel] = reduced.vectors[:, nearest]
        columns.append(weights)
        energies.append(reduced.energies[nearest])
    check = integrate(
        hidden, args.validation_order, (gs.vectors, np.column_stack(columns))
    )
    # Blocks intentionally overlap. Within-block orthogonality is checked separately.
    for label, section, e in zip(
        ("ordered", "window", "tanh", "radial"),
        (slice(7), slice(7, 10), slice(10, 13), slice(13, 16)),
        energies,
        strict=True,
    ):
        sub = Integrals(
            check.sg,
            check.hg,
            check.sp[section, section],
            check.hp[section, section],
            check.dipole[:, section],
            check.derivative[:, section],
            check.norm_g,
            check.norm_p[section, section],
        )
        result = validate(sub, gs.energies[0], e)
        print(label, result, flush=True)
        np.savez(
            args.output / f"{label}.npz",
            allow_pickle=False,
            seed=args.seed,
            shift=args.shift,
            charge=args.charge,
            order=args.order,
            validation_order=args.validation_order,
            matches=matches,
            **asdict(result),
        )


if __name__ == "__main__":
    main()
