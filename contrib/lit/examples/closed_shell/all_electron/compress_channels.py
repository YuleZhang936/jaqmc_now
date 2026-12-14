# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure how many shared directions reproduce a fitted Hermitian spectrum."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from audit_local import TAGS
from scipy import linalg


def reduce_band(
    energy: np.ndarray, dipole: np.ndarray, z: np.ndarray, locked: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Add real and imaginary corrections at the worst reduced residual.

    Returns:
        The real orthonormal span, projected response, in-model residual
        ratios and the chosen shift indices.
    """
    n = len(energy)
    q = linalg.orth(np.column_stack((np.eye(n, locked), dipole)))
    indices = []
    # Leave the odd points out of selection. The projected solution is
    # measured on both subgrids, including any unseen narrow features.
    while True:
        hq = energy[:, None] * q
        block = q.T @ hq
        poles, rotation = linalg.eigh((block + block.T) / 2)
        rhs = rotation.T @ (q.T @ dipole)
        c = rotation @ (rhs[:, None] / (poles[:, None] - z))
        residual = hq - q @ block
        # A thin QR avoids squaring the conditioning of the defect.
        r = linalg.qr(residual, mode="economic")[1]
        score = np.linalg.norm(r @ c, axis=0) / (z.imag * np.linalg.norm(c, axis=0))
        i = 2 * int(np.argmax(score[::2]))
        if score[i] <= 1 - 1 / np.sqrt(1.02) or q.shape[1] >= n:
            break
        step = -(residual @ c[:, i]) / (energy - z[i])
        pair = np.column_stack((step.real, step.imag))
        for _ in range(2):
            pair -= q @ (q.T @ pair)
        extra = linalg.orth(pair, rcond=1e-10)
        if not extra.shape[1]:
            break
        indices.append(i)
        q = np.column_stack((q, extra[:, : n - q.shape[1]]))
    return q, c, score, np.array(indices, dtype=int)


def audit(folder: Path, tag: str) -> dict[str, np.ndarray]:
    """Return correction frequencies and errors against the uncompressed model."""
    start = perf_counter()
    with np.load(folder / f"{tag}_channels.npz") as d:
        e = d["complete_energies"]
        b = d["complete_dipoles"]
        z = d["omega"] + 1j * d["eta"]
        locked = int(d["locked_count"])
        y = d["complete_fit"][0]
    q, c, score, indices = reduce_band(e, b, z, locked)
    np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-9)
    np.testing.assert_(np.all(indices % 2 == 0))
    x = q @ c
    full = b[:, None] / (e[:, None] - z)
    true_norm = np.linalg.norm(full, axis=0)
    np.testing.assert_allclose(true_norm**2, y, rtol=2e-6)
    norm = np.linalg.norm(x, axis=0)
    direct = np.linalg.norm((e[:, None] - z) * x - b[:, None], axis=0) / (z.imag * norm)
    np.testing.assert_allclose(direct, score, atol=1e-8)
    rel = np.abs((norm / true_norm) ** 2 - 1)
    np.testing.assert_array_less(np.linalg.norm(x - full, axis=0) / norm, score + 1e-8)
    np.testing.assert_(rel[::2].max() <= 0.02)
    print(
        tag,
        len(e),
        q.shape[1],
        len(indices),
        "max residual ratio",
        score[::2].max(),
        score[1::2].max(),
        "relative errors",
        rel[::2].max(),
        rel[1::2].max(),
        "seconds",
        perf_counter() - start,
        flush=True,
    )
    return {
        f"{tag}_{k}": v
        for k, v in dict(
            rank=np.asarray(q.shape[1]), indices=indices, score=direct, error=rel
        ).items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("tags", nargs="*")
    args = parser.parse_args()
    results: dict[str, Any] = {}
    for tag in args.tags or TAGS:
        results.update(audit(args.source, tag))
    np.savez_compressed(args.output, **results)
