# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Fit a neutral-state correction on independent scalar moments."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.residual_growth import ground_corrections


def run(folder: Path, output: Path) -> None:
    """Compare scalar residuals and frozen transition strengths without refitting."""
    with np.load(folder / "0.npz") as a, np.load(folder / "1.npz") as b:
        tag = str(a["tag"])
        seed = int(a["seed"])
        e = a["energies"]
        zero = float(a["zero"])
        fit = np.array([(a[key] + b[key]) / 2 for key in "stk"])
        np.testing.assert_equal(a["d"].shape[1], 0)
        np.testing.assert_equal(b["d"].shape[1], 0)
    updates, rank = ground_corrections(*fit)
    controls = np.eye(len(fit[0]), 2)[:, ::-1]
    controls /= np.sqrt(np.diag(controls.T @ fit[0] @ controls))
    c = np.column_stack((controls, updates))
    names = ("short", "long", "projected", "least_squares")
    data = []
    for i in range(2, 7):
        with np.load(folder / f"{i}.npz") as group:
            np.testing.assert_equal(str(group["tag"]), tag)
            np.testing.assert_equal(int(group["seed"]), seed)
            digest = str(group["digest"])
            norm, action, squared = [np.diag(c.T @ group[key] @ c) for key in "stk"]
            dipoles = c.T @ group["d"]
            source_error = c.T @ group["da"]
            data.append(
                np.column_stack(
                    (
                        norm,
                        action,
                        squared,
                        dipoles,
                        source_error,
                        np.broadcast_to(group["mass"], dipoles.shape),
                    )
                )
            )
    groups = np.stack(data)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        names=names,
        rank=rank,
        energies=e,
        zero=zero,
        coefficients=c,
        fit=np.stack([c.T @ m @ c for m in fit]),
        by_group=groups,
        eval_pool_sha256=digest,
    )
    report(output)


def report(path: Path) -> None:
    """Report the two physical lines and two secondary snapshot controls."""
    with np.load(path) as d:
        groups = d["by_group"]
        pooled = groups.mean(0)
        energy = d["energies"]
        norm, action, square = pooled[:, :3].T
        mean = action / norm
        spread = np.sqrt(square / norm - mean**2)

        def strengths(a: np.ndarray) -> np.ndarray:
            return 2 * energy * a[:, 3:7] ** 2 / (a[:, 0:1] * a[:, 11:15])

        strength = strengths(pooled)
        all_f = np.stack([strengths(group) for group in groups])
        se = (all_f - all_f[:, 1:2]).std(0, ddof=1) / np.sqrt(len(groups))
        ground = (
            -np.sign(pooled[:, 3:7])
            * (pooled[:, 7:11] - mean[:, None] * pooled[:, 3:7])
            / (energy * np.sqrt(norm[:, None] * pooled[:, 11:15]))
        )
        print(d["tag"], "rank", d["rank"], "ground zero", d["zero"])
        for j, name in enumerate(d["names"]):
            print(
                name,
                "energy",
                mean[j] + d["zero"],
                "spread",
                spread[j],
                "f",
                strength[j],
                "change SE",
                se[j, :2],
                "ground",
                ground[j, :2],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.output)
