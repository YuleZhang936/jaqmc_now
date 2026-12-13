# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolve the two complex peak defects into commuting symmetry sectors."""

import argparse
import csv
from pathlib import Path

import numpy as np
from audit import DATA
from audit_local import means, se


def sectors(grams: np.ndarray) -> np.ndarray:
    """Transform orbit Grams into even and odd spin and rotation sectors.

    Returns:
        Individual sector Grams in ++, -+, +-, -- order. The first sign
        labels the spin block exchange. The second labels the axial turn.
    """
    character = (
        np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 4
    )
    orbit = grams.reshape(len(grams), 4, 16, 4, 16)
    pieces = np.einsum("ka,gaibj,kb->gkij", character, orbit, character)
    np.testing.assert_allclose(
        pieces.sum(1), np.einsum("gaiaj->gij", orbit) / 4, rtol=1e-9, atol=1e-10
    )
    return pieces


def audit(folder: Path, tag: str) -> list[dict[str, float | str]]:
    """Return peak results for the same frozen responses in each projection."""
    with (
        np.load(folder / f"{tag}_symmetry.npz") as d,
        np.load(folder / f"{tag}_local.npz") as parent,
    ):
        np.testing.assert_equal(str(d["tag"]), tag)
        np.testing.assert_equal(d["seed"], parent["seed"])
        np.testing.assert_equal(d["stream"], 373)
        np.testing.assert_equal(d["groups"].shape, (8, 64, 64))
        np.testing.assert_(str(d["eval_pool_sha256"]) not in set(parent["digests"]))
        np.testing.assert_allclose(
            d["zero"], parent["zeros"][1] + parent["shift"], atol=1e-12, rtol=0
        )
        z = d["z"]
        np.testing.assert_equal(
            z, parent["omega"][parent["directional_peaks"]] + 1j * parent["eta"]
        )
        blocks = sectors(d["groups"])
    identity = np.eye(16)
    c = identity[:, 4:6] + 1j * identity[:, 6:8]
    a = identity[:, 12:14] + 1j * identity[:, 14:16]
    residual = a - c * z - identity[:, 1:2]

    def quadratic(coef: np.ndarray) -> np.ndarray:
        return np.einsum("ia,gkij,ja->gka", coef.conj(), blocks, coef).real

    norm = quadratic(c)
    defect = quadratic(residual)
    mass = blocks[:, :, 1, 1]
    full = means(defect.sum(1))
    results = []
    for name, indices in (
        ("full", [0, 1, 2, 3]),
        ("spin", [0, 2]),
        ("turn", [0, 1]),
        ("both", [0]),
    ):
        r = means(defect[:, indices].sum(1))
        u = means(norm[:, indices].sum(1))
        m = means(mass[:, indices].sum(1))
        g = means(blocks[:, indices, 0, 0].sum(1))
        rho = np.sqrt(r / m[:, None])
        change = rho - np.sqrt(full / means(mass.sum(1))[:, None])
        height = u / g[:, None]
        removed = 100 * (1 - r / full)
        lost = 100 * (1 - u / means(norm.sum(1)))
        print(
            tag,
            name,
            "rho",
            rho[0],
            se(rho),
            "change",
            change[0],
            se(change),
            "defect removed %",
            removed[0],
            "response removed %",
            lost[0],
        )
        for j, freq in enumerate(z.real):
            results.append(
                dict(
                    tag=tag,
                    method=name,
                    peak=j + 1,
                    omega_ha=freq,
                    height=height[0, j],
                    height_se=se(height)[j],
                    rho=rho[0, j],
                    rho_se=se(rho)[j],
                    change=change[0, j],
                    change_se=se(change)[j],
                    removed_pct=removed[0, j],
                    removed_se=se(removed)[j],
                    lost_pct=lost[0, j],
                    source_removed_pct=100 * (1 - m[0] / mass.sum(1).mean()),
                )
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    rows = [
        row
        for name in args.tags or ("be", "be_repeat")
        for row in audit(args.source, name)
    ]
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
