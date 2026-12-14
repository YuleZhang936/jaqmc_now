# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check frozen peak predictions with independently differentiated wavefunctions."""

import argparse
from pathlib import Path

import numpy as np
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA
from audit_local import means, se


def audit(folder: Path, tag: str) -> None:
    """Recompute both gaps, dipoles, heights and complete equation residuals."""
    with (
        np.load(folder / f"{tag}_confirmation.npz") as d,
        np.load(folder / f"{tag}_dipole_local.npz") as local,
    ):
        np.testing.assert_equal(str(d["tag"]), tag)
        np.testing.assert_equal(d["seed"], local["seed"])
        np.testing.assert_equal(d["stream"], 379)
        np.testing.assert_equal(d["count"], 131072)
        np.testing.assert_equal(d["groups"].shape, (16, 22, 22))
        np.testing.assert_(str(d["eval_pool_sha256"]) not in set(local["digests"]))
        np.testing.assert_allclose(
            d["zero"], local["zeros"][1] + local["shift"], rtol=0, atol=1e-12
        )
        z = d["z"]
        np.testing.assert_equal(
            z, local["omega"][local["controlled_peaks"]] + 1j * local["eta"]
        )
        low = np.flatnonzero(local["controlled_energies"] >= local["omega"][0])[:2]
        orientation = np.sign(local["controlled_dipoles"][low])
        gram = means(d["groups"])
        correction = means(d["controls"]) / gram[:, 0, 0, None]
        worst = d["worst"][:, :, -22:]
    # Columns 0:3 are old anchors. 3:7 hold g, Phi and two current poles.
    norms = np.diagonal(gram, axis1=1, axis2=2)
    poles = norms[:, 5:7]
    g = norms[:, 3:4]
    gap = (
        np.diagonal(gram[:, 5:7, 16:18], axis1=1, axis2=2) / poles
        - gram[:, 3, 14, None] / g
    )
    dipole = orientation * gram[:, 4, 5:7] / np.sqrt(g * poles)
    bare = 2 * gap * dipole**2
    strength = 2 * gap * (dipole - correction) ** 2
    identity = np.eye(22)
    x = identity[:, 7:9] + 1j * identity[:, 9:11]
    r = identity[:, 18:20] + 1j * identity[:, 20:22] - z * x - identity[:, 4:5]
    height = np.einsum("ia,gij,ja->ga", x.conj(), gram, x).real / g
    squared = np.einsum("ia,gij,ja->ga", r.conj(), gram, r).real
    rho = np.sqrt(squared / norms[:, 4:5])
    energy = np.diagonal(gram[:, 5:7, 16:18], axis1=1, axis2=2) / poles
    leakage = identity[None, :, 16:18] - identity[None, :, 5:7] * energy[:, None, :]
    variance = np.einsum("gia,gij,gja->ga", leakage, gram, leakage)
    cross = np.einsum("gia,gij,ja->ga", leakage, gram, r)
    alignment = abs(cross) / np.sqrt(variance * squared)
    largest = (abs(worst @ r[:, 0]) ** 2).sum(1).mean() / squared[0, 0]
    np.testing.assert_(0 <= largest <= 1)
    print(tag, "grid", z.real, "fraction in top 64", largest)
    for name, values in (
        ("gap", gap),
        ("bare f", bare),
        ("controlled f", strength),
        ("height", height),
        ("rho", rho),
        ("pole defect alignment", alignment),
    ):
        print(name, values[0], "SE", se(values))
    if tag.startswith("be"):
        print("error mHa", (gap[0] - LEVELS["be"]) * 1e3, "SE", se(gap) * 1e3)
        print(
            "error %",
            100 * (strength[0] / BE_STRENGTH - 1),
            "SE",
            100 * se(strength) / BE_STRENGTH,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    for tag in args.tags or ("be", "be_repeat"):
        audit(args.source, tag)
