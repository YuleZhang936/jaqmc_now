# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Local electron-pair products of scalar and directional neural anchors."""

import numpy as np


def pair_exponents(charge: float, same_spin: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return exponent triples and the independent scalar subset.

    A vector on the first electron distinguishes ordered pairs. In a scalar
    sum only one ordering of the two nuclear exponents is independent. Pure
    one-electron vector terms need only one of the two spin sums.
    """
    rates = np.array([0.0, 0.125, 0.5, 2.0])
    grid = np.array(np.meshgrid(rates, rates, rates, indexing="ij")).reshape(3, -1)
    a, b, c = grid * np.array([charge, charge, 2.0])[:, None]
    keep = (b + c > 0) | ((a > 0) & (not same_spin))
    rates3 = np.stack((a[keep], b[keep], c[keep]))
    a, b, c = rates3
    # A sole pair distance or sole nuclear distance already occurs in
    # the pooled radial features. Require two distances for a scalar.
    return rates3, (a >= b) & (a > 0) & (b + c > 0)


def local_products(
    x: np.ndarray,
    atoms: np.ndarray,
    charges: np.ndarray,
    up: int,
    v: np.ndarray,
    w: np.ndarray,
    grad: np.ndarray,
    axis: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Couple a dipole component to the same electron as a local correlation.

    The first input field is a signed neutral. Other fields already have
    the requested polarization. All values, actions and gradients carry
    the same integration factor. The Hamiltonian acts before weighting.

    Returns:
        Product values, corresponding actions and the number of scalar
        product columns preceding the directional block.

    Raises:
        ValueError: The inputs do not supply both spin sectors or matching
            signed fields and coordinate gradients.
    """
    rows, n, dim = x.shape
    if (
        not 0 < up < n
        or not 0 <= axis < dim
        or v.shape != w.shape
        or len(v) != rows
        or v.shape[1] < 2
        or grad.shape != (rows, n * dim, v.shape[1])
    ):
        raise ValueError("Expected a neutral, polarized fields and matching gradients")
    g = grad.reshape(rows, n, dim, -1)
    first, second = np.where(~np.eye(n, dtype=bool))
    blocks = []
    for atom, charge in zip(atoms, charges, strict=True):
        q = x - atom
        r = np.linalg.norm(q, axis=-1)
        unit = q / r[:, :, None]
        for same in (False, True):
            keep = ((first < up) == (second < up)) == same
            if not keep.any():
                continue
            rates, scalar = pair_exponents(float(charge), same)
            a, b, c = rates
            quadratic = 0.5 * (a * a + b * b) + c * c
            cross = np.stack((a, b, c, a * c, b * c))
            columns = np.zeros((2, v.shape[1], rows, len(a)))
            for i, j in zip(first[keep], second[keep], strict=True):
                delta = x[:, i] - x[:, j]
                distance = np.linalg.norm(delta, axis=1)
                direction = delta / distance[:, None]
                ri, rj = r[:, i], r[:, j]
                ei, ej = unit[:, i], unit[:, j]
                value = np.exp(-np.column_stack((ri, rj, distance)) @ rates)
                kinetic = (
                    np.column_stack(
                        (
                            1 / ri,
                            1 / rj,
                            2 / distance,
                            -(ei * direction).sum(1),
                            (ej * direction).sum(1),
                        )
                    )
                    @ cross
                    - quadratic
                )
                gi, gj = g[:, i], g[:, j]
                derivatives = np.stack(
                    (
                        np.einsum("ni,nij->jn", ei, gi),
                        np.einsum("ni,nij->jn", ej, gj),
                        np.einsum("ni,nij->jn", direction, gi - gj),
                    ),
                    axis=-1,
                )
                for k in range(v.shape[1]):
                    u = v[:, k : k + 1]
                    h = w[:, k : k + 1] + u * kinetic + derivatives[k] @ rates
                    if k == 0:
                        # -d/dx_i of the whole product accompanies x_i.
                        z = q[:, i, axis : axis + 1]
                        h = (
                            h * z
                            + u
                            * (
                                ei[:, axis : axis + 1] * a
                                + direction[:, axis : axis + 1] * c
                            )
                            - gi[:, axis, :1]
                        )
                        u = u * z
                    columns[0, k] += value * u
                    columns[1, k] += value * h
            blocks.append((columns, scalar))
    parts = [p[:, k][:, :, mask] for p, mask in blocks for k in range(1, v.shape[1])]
    split = sum(b.shape[2] for b in parts)
    parts.extend(p[:, 0] for p, _ in blocks)
    values, actions = np.concatenate(parts, axis=2)
    return values, actions, split
