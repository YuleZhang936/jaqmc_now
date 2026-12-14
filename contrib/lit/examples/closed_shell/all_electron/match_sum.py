# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the zeroth and energy-weighted source moments without a pole fit."""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def measure(tag: str, folder: Path, output: Path) -> None:
    """Measure source mass and energy in the same two angular estimators."""
    history = []
    hashes = []
    for i in range(8):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["stream"], 631)
            digest = hashlib.sha256(d["x"].tobytes()).hexdigest()
            np.testing.assert_equal(d["digest"], digest)
            hashes.append(digest)
            v = d["v"][:, :2]
            w = d["w"][:, 1]
            angular = d["angular"]
            seed = int(d["seed"])
        phi = v[:, 1]
        other = np.column_stack((phi, 2 * w))
        a, b = np.split(phi, 2)
        u, h = np.vsplit(other, 2)
        history.append(
            np.stack((phi @ other / 2, ((a * angular) @ h + (b * angular) @ u) / 2))
        )
    np.savez_compressed(output, tag=tag, seed=seed, digests=hashes, history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.tag, args.input, args.output)
