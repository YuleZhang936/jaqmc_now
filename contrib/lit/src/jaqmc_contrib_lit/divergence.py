# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Divergence control variates for real, signed neural wavefunctions."""

import numpy as np


def divergences(
    x: np.ndarray,
    atoms: np.ndarray,
    charges: np.ndarray,
    v: np.ndarray,
    grad: np.ndarray,
    axis: int,
) -> np.ndarray:
    """Return zero-integral fields for transition matrix elements.

    Each column is the divergence of a product of two wavefunctions and
    a smooth-away-from-contact vector field. Values and *unweighted*
    coordinate derivatives must both contain the same square root of the
    quadrature weight. No derivative acts on the sampling distribution.

    Raises:
        ValueError: Dimensions are inconsistent or the axis is invalid.
    """
    rows, n, dim = x.shape
    if (
        not 0 <= axis < dim
        or len(v) != rows
        or grad.shape != (rows, n * dim, v.shape[1])
        or not len(atoms)
    ):
        raise ValueError("Expected signed fields, derivatives and nuclear coordinates")
    i, j = np.tril_indices(v.shape[1])
    products = v[:, i] * v[:, j]
    deriv = grad[:, :, i] * v[:, None, j] + grad[:, :, j] * v[:, None, i]
    deriv = deriv.reshape(rows, n, dim, -1)
    axial = deriv[:, :, axis]
    blocks = []
    for a, (atom, charge) in enumerate(zip(atoms, charges, strict=True)):
        rates = charge * 2.0 ** np.arange(-4, 4)
        if a == 0:
            rates = np.r_[0.0, rates]
        q = x - atom
        z = q[:, :, axis]
        r = np.linalg.norm(q, axis=2)
        radial = np.einsum("bij,bijk->bik", q, deriv)
        e = np.exp(-r[:, :, None] * rates)
        for derivative, div, slope in (
            (axial, 0, z / r),
            (radial, dim, r),
        ):
            for power in range(2):
                f = e if not power else e * z[:, :, None]
                # div(z b) = z div(b) + b_z.
                scalar = f * (div - slope[:, :, None] * rates)
                if power:
                    scalar += e if div == 0 else f
                value = np.einsum("bir,bik->brk", f, derivative)
                value += scalar.sum(1)[:, :, None] * products[:, None]
                blocks.append(value.reshape(rows, -1))
    return np.column_stack(blocks)
