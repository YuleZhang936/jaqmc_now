# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Spatial decomposition of the response defect on held-out configurations."""

import numpy as np

EDGES = np.array(
    [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, np.inf]
)


def residual_regions(
    x: np.ndarray,
    atoms: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    c: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Bin weighted amplitudes and squared defects at frozen frequencies.

    Returns:
        Sums indexed by source, distance observable, bin and quantity.
        The first column of the fields is the ground state.
    """
    ns = len(z)
    distance = np.linalg.norm(x[:, :, None] - atoms, axis=-1).min(axis=-1)
    i, j = np.tril_indices(x.shape[1], -1)
    closest = np.linalg.norm(x[:, i] - x[:, j], axis=-1).min(axis=1, initial=np.inf)
    ranges = (distance.min(1), closest, distance.max(1))
    amp = v[:, 1:] @ c
    defect = w[:, 1:] @ c - z * amp - v[:, 1 : ns + 1]
    measures = np.stack(
        (
            abs(amp) ** 2,
            abs(defect) ** 2,
            np.broadcast_to(w[:, :1] ** 2, amp.shape),
            v[:, 1 : ns + 1] ** 2,
        ),
        axis=-1,
    )
    bins = np.empty((ns, len(ranges), len(EDGES) - 1, measures.shape[-1]))
    for idx, r in enumerate(ranges):
        b = np.searchsorted(EDGES[1:-1], r, side="right")
        for axis in range(ns):
            for k in range(measures.shape[-1]):
                bins[axis, idx, :, k] = np.bincount(
                    b, weights=measures[:, axis, k], minlength=len(EDGES) - 1
                )
    return bins
