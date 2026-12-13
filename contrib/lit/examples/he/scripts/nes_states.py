# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recompute the He state-only control on the derivative run's exact samples."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.nes_projection import nes_projection


def state_control(checkpoint: Path, spectrum: Path, output: Path) -> None:
    """Contract orbital derivatives to recover the projected states and sources.

    Args:
        checkpoint: The network used to generate the spectrum.
        spectrum: A z-polarized NES spectrum including blind Gram matrices.
        output: CSV destination for both independently fitted spectra.

    Raises:
        ValueError: The input is not a compatible z-polarized He calculation.
    """
    with np.load(checkpoint) as network, np.load(spectrum) as data:
        if (
            data["axes"].item() != "z"
            or not np.array_equal(network["spins"], [1, 1])
            or not np.array_equal(network["history"], data["training_history"])
        ):
            raise ValueError("Expected matching two-electron checkpoint and z spectrum")

        # Each of the two orbital rows recovers its determinant by Euler's
        # identity. Average the two reconstructions, summing over determinants.
        weights = network["params/weight"]
        count = len(weights)
        transform = np.zeros((1 + weights.size, 1 + count))
        transform[0, 0] = 1
        for j, row in enumerate(weights):
            start = 1 + j * row.size
            transform[start : start + row.size, j + 1] = row.ravel() / 2

        def reduced(key: str) -> np.ndarray:
            n = len(transform)
            return transform.T @ data[key][:n, :n] @ transform

        groups = len(data["source_strength_by_group"])
        overlap, action, squared = (
            np.stack([reduced(f"blind_{i}_{key}") for i in range(groups)])
            for key in ("overlap", "action", "squared")
        )
        z = data["omega"] + 1j * data["eta"]
        columns = {"omega_Ha": z.real}
        for fit in ("fit", "refit"):
            model = nes_projection(
                reduced(f"{fit}_overlap"),
                reduced(f"{fit}_action"),
                1,
                float(data["rank_tolerance"]),
            )
            c = model.vectors @ model.amplitudes(z)[:, :, 0].T
            rhs = c * z
            rhs[0] += 1
            norm = (c.conj() * (overlap @ c)).sum(1).real
            error = (
                (
                    c.conj() * (squared @ c)
                    + rhs.conj() * (overlap @ rhs - 2 * (action @ c))
                )
                .sum(1)
                .real
            )
            columns[f"{fit}_L"] = norm.mean(0)
            columns[f"{fit}_rho"] = np.sqrt(error.sum(0) / overlap[:, 0, 0].sum())

    np.savetxt(
        output,
        np.column_stack(list(columns.values())),
        header=",".join(columns),
        delimiter=",",
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--spectrum", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state_control(args.checkpoint, args.spectrum, args.output)
