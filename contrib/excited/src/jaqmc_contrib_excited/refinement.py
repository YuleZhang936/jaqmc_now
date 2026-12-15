# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Joint nonlinear refinement of the short-range part of a bound-state block."""

from dataclasses import replace
from typing import Literal

import numpy as np

from jaqmc_contrib_excited.singlet import Hidden, quadrature


def _design(
    model: Hidden, grid: np.ndarray, sector: Literal["s", "p"]
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve weighted features and actions along two orthogonal axes.

    Returns:
        Matrices with quadrature weights absorbed as square roots.
    """
    r, s, u, w = grid.T[:, :, None]
    f, h, v, a, b, _ = model.fields(r, s, u)
    g, j, q, d, t, _ = model.fields(s, r, u)
    if sector == "s":
        return np.sqrt(w) * (f + g), np.sqrt(w) * (h + j)
    z = (r * r + s * s - u * u) / (2 * r)
    x = np.sqrt(np.maximum(s * s - z * z, 0))

    def stack(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        return np.vstack(
            ((r * left + z * right) * np.sqrt(w / 3), x * right * np.sqrt(w / 3))
        )

    return stack(v, q), stack(a + t, b + d)


def refine(
    model: Hidden,
    coefficients: np.ndarray,
    energies: np.ndarray,
    sector: Literal["s", "p"],
    *,
    seed: int,
    steps: int = 20,
    order: int = 16,
) -> tuple[Hidden, np.ndarray]:
    """Fit all hidden gates to the joint eigen-equation residual.

    Hold readout weights and initial Ritz energies fixed. A unit-weight
    overlap penalty anchors each column to its initial normalization. Each
    Gauss-Newton step chooses a random direction per hidden unit and fits
    their amplitudes jointly across all targeted states.

    Returns:
        Updated hidden layers and the training objective including the anchor.

    Raises:
        ValueError: Invalid refinement size or energy count.
    """
    if steps < 1 or energies.shape != (coefficients.shape[1],):
        raise ValueError("Need positive steps and one energy per column")
    grid = quadrature(model.charge, order)
    # Only compact gates move. The diffuse Fourier tail remains fixed.
    grid = grid[(grid[:, 0] * model.charge < 44) & (grid[:, 1] * model.charge < 18)]
    if sector == "s":
        model = replace(model, frequency=np.empty(0))
    rng = np.random.default_rng(seed)
    params = np.vstack((model.decay, model.kernel, model.bias))
    readout = coefficients[: len(model.bias)]

    def build(p: np.ndarray) -> Hidden:
        return replace(model, decay=p[:2], kernel=p[2:5], bias=p[5])

    anchor = _design(model, grid, sector)[0] @ coefficients

    def errors(
        values: np.ndarray, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        psi = values.real @ coefficients
        return actions.real @ coefficients - psi * energies, (
            anchor * (psi - anchor)
        ).sum(0)

    history: list[float] = []
    for _ in range(steps):
        direction = rng.normal(size=params.shape)
        direction[:2] *= params[:2] * 0.5
        direction[2:5] *= 0.4
        # Complex-step derivatives of all gates in one pass. The tanh gates
        # are independent before the real readout contracts their columns.
        eps = 1e-20
        values, actions = _design(build(params + direction * (1j * eps)), grid, sector)
        residual, defect = errors(values, actions)
        psi = values.imag[:, : len(readout)] / eps
        h = actions.imag[:, : len(readout)] / eps
        penalty = (psi.T @ anchor) * readout
        gram = penalty @ penalty.T
        gradient = penalty @ defect
        for k, energy in enumerate(energies):
            jac = (h - energy * psi) * readout[:, k]
            gram += jac.T @ jac
            gradient += jac.T @ residual[:, k]
        scale = np.diag(1e-9 + 1e-6 * gram.diagonal())
        step = direction * np.linalg.solve(gram + scale, -gradient)
        step /= max(
            1.0, np.max(np.abs(step)) / 0.04, 2 * np.max(np.abs(step[:2]) / params[:2])
        )
        base = np.sum(residual**2) + defect @ defect
        if not history:
            history.append(base)
        for _ in range(6):
            candidate = build(params + step)
            r, d = errors(*_design(candidate, grid, sector))
            loss = np.sum(r * r) + d @ d
            if loss < base:
                params += step
                base = loss
                break
            step *= 0.5
        history.append(base)
    return build(params), np.asarray(history)
