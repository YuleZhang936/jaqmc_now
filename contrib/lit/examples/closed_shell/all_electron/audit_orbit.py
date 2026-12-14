# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check axial and spin invariance of the frozen responses using orbit pairs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from audit import DATA
from audit_local import TAGS, means, se


def reduce_pairs(folder: Path, tag: str, output: Path) -> None:
    """Pool unnormalized moments of independent observations of each orbit."""
    groups = []
    digests = []
    with np.load(DATA / f"{tag}_dipole_local.npz") as local:
        z = local["omega"][local["controlled_peaks"]] + 1j * local["eta"]
        seed = int(local["seed"])
        zero = local["zeros"][1] + local["shift"]
    for i in range(2, 10):
        with np.load(folder / tag / f"{i}.npz") as d:
            np.testing.assert_equal(str(d["tag"]), tag)
            np.testing.assert_equal(d["seed"], seed)
            np.testing.assert_equal(d["index"], i)
            np.testing.assert_equal(d["stream"], 389)
            np.testing.assert_equal(d["z"], z)
            np.testing.assert_allclose(d["zero"], zero, rtol=0, atol=1e-12)
            digest = hashlib.sha256(d["x"].tobytes()).hexdigest()
            np.testing.assert_equal(digest, str(d["digest"]))
            digests.append(digest)
            y = np.concatenate((d["v"], d["w"]), axis=-1)
            np.testing.assert_equal(y.shape, (2, 32768, 22))
            rows = np.column_stack((y[0], y[1]))
            groups.append(rows.T @ rows)
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / f"{tag}_orbit.npz",
        tag=tag,
        seed=seed,
        stream=389,
        digests=digests,
        z=z,
        zero=zero,
        groups=groups,
        count=32768,
    )


def audit(folder: Path, tag: str) -> None:
    """Estimate projected norms with cross terms and paired jackknife errors."""
    with (
        np.load(folder / f"{tag}_orbit.npz") as d,
        np.load(DATA / f"{tag}_dipole_local.npz") as local,
    ):
        np.testing.assert_equal(str(d["tag"]), tag)
        np.testing.assert_equal(d["seed"], local["seed"])
        np.testing.assert_equal(d["stream"], 389)
        np.testing.assert_equal(d["count"], 32768)
        np.testing.assert_equal(d["groups"].shape, (8, 44, 44))
        np.testing.assert_equal(len(set(d["digests"])), 8)
        np.testing.assert_allclose(
            d["zero"], local["zeros"][1] + local["shift"], rtol=0, atol=1e-12
        )
        z = d["z"]
        np.testing.assert_equal(
            z, local["omega"][local["controlled_peaks"]] + 1j * local["eta"]
        )
        gram = means(d["groups"])
    same = (gram[:, :22, :22] + gram[:, 22:, 22:]) / 2
    cross = (gram[:, :22, 22:] + gram[:, 22:, :22]) / 2
    # With an invariant proposal, same - cross is half the squared difference.
    delta = np.vstack((np.eye(22), -np.eye(22)))
    np.testing.assert_allclose(same - cross, delta.T @ gram @ delta / 2, atol=1e-9)
    eye = np.eye(22)
    x = eye[:, 7:9] + 1j * eye[:, 9:11]
    r = eye[:, 18:20] + 1j * eye[:, 20:22] - z * x - eye[:, 4:5]

    def square(c: np.ndarray, g: np.ndarray) -> np.ndarray:
        return np.einsum("ia,gij,ja->ga", c.conj(), g, c).real

    mass = same[:, 4, 4, None]
    projected = cross[:, 4, 4, None]
    full = square(r, same)
    kept = square(r, cross)
    rho = np.sqrt(full / mass)
    paired = np.sqrt(kept / projected)
    # Orthogonality separates the original source's noninvariant component.
    original = np.sqrt((kept + mass - projected) / mass)
    print(tag, z.real)
    for label, value in (
        ("full", rho),
        ("projected", paired),
        ("fixed source", original),
        ("change", paired - rho),
        ("defect removed %", 100 * (1 - kept / full)),
        ("response removed %", 100 * (1 - square(x, cross) / square(x, same))),
        ("source removed %", 100 * (1 - projected / mass)),
    ):
        np.testing.assert_(np.isfinite(value).all())
        print(label, value[0], "SE", se(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    for tag in TAGS:
        if args.cache:
            reduce_pairs(args.cache, tag, args.source)
        audit(args.source, tag)
