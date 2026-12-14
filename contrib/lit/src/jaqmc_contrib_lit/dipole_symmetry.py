# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Stochastic angular projection of an axial dipole response."""

import numpy as np


def dipole_image(
    x: np.ndarray, atoms: np.ndarray, spins: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    r"""Sample the axial dipole projector and even spin reversal.

    For an atom the matrix element projector on the polar vector z
    component integrates :math:`3R_{zz}` over O(3). Drawing rotations with
    density :math:`2|R_{zz}|` relative to Haar bounds the absolute weight
    by 1.5. On a linear molecule with the axis along z the measure is
    uniform on the subgroup preserving z.

    Returns:
        Transformed configurations and one signed integration weight per row.

    Raises:
        ValueError: Unsupported geometry or spin blocks.
    """
    if spins[0] != spins[1] or x.shape[1:] != (sum(spins), 3):
        raise ValueError("Expected equal spin blocks with three coordinates")
    if np.any(atoms[:, :2] != atoms[0, :2]):
        raise ValueError("Expected a single center or an axis parallel to z")

    def axial(y: np.ndarray) -> np.ndarray:
        phi = rng.uniform(0, 2 * np.pi, (len(y), 1))
        c, s = np.cos(phi), np.sin(phi)
        sign = rng.choice([-1.0, 1.0], size=(len(y), 1))
        a, b, z = np.moveaxis(y, -1, 0)
        return np.stack((c * a - s * b, sign * (s * a + c * b), z), axis=-1)

    y = axial(x - atoms[0])
    weights = np.ones(len(y))
    if len(atoms) == 1:
        # Two independent axial frames give a uniform azimuth on either
        # side of the tilt. Reflections include both parities of O(3).
        sign = rng.choice([-1.0, 1.0], size=(len(y), 1))
        c = sign * np.sqrt(rng.random((len(y), 1)))
        s = np.sqrt(1.0 - c * c)
        a, b, z = np.moveaxis(y, -1, 0)
        y = axial(np.stack((c * a + s * z, b, -s * a + c * z), axis=-1))
        weights = 1.5 * sign[:, 0]
    swap = rng.random(len(y)) < 0.5
    y[swap] = np.roll(y[swap], spins[0], axis=1)
    return y + atoms[0], weights


def angular_moments(
    rows: np.ndarray, radius: np.ndarray, weights: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Return ordinary and projected Grams on disjoint rotation-invariant regions."""
    a, b = np.split(rows, 2)
    m = rows.shape[1] // 2
    bins = np.searchsorted(edges, radius)
    ordinary: list[np.ndarray] = []
    projected: list[np.ndarray] = []
    for i in range(len(edges) + 1):
        subset = bins == i
        left, right = a[subset], b[subset]
        gram = (left.T @ left + right.T @ right) / 2
        cross = (left.T * weights[subset]) @ right
        for matrix, store in ((gram, ordinary), ((cross + cross.T) / 2, projected)):
            store.append(np.stack((matrix[:m, :m], matrix[:m, m:], matrix[m:, m:])))
    return np.stack((ordinary, projected))
