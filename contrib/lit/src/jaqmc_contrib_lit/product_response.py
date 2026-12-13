# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Cache signed neural fields for coordinate-dependent response corrections."""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.network import CoulombHamiltonian


def action_with_gradients(
    hamiltonian: CoulombHamiltonian,
    fields: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    count: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reuse the first derivatives from the directional kinetic-energy loop.

    Returns:
        Values, shifted actions and coordinate gradients of a leading subset
        indexed by flattened coordinate and field.
    """
    values = fields(x)
    directions = jnp.eye(x.size, dtype=x.dtype).reshape(x.size, *x.shape)

    def update(
        i: int, state: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        lap, grad = state
        dx = directions[i]

        def first(y: jax.Array) -> jax.Array:
            return jax.jvp(fields, (y,), (dx,))[1]

        g, second = jax.jvp(first, (x,), (dx,))
        return lap + second, grad.at[i].set(g[:count])

    initial = jnp.zeros_like(values), jnp.zeros((x.size, count), dtype=values.dtype)
    lap, grad = jax.lax.fori_loop(0, x.size, update, initial)
    return values, hamiltonian.potential(x) * values - 0.5 * lap, grad


@dataclass
class Correlations:
    """Invariant coordinates, their gradients and negative half Laplacians."""

    value: np.ndarray
    gradient: np.ndarray
    kinetic: np.ndarray

    @classmethod
    def radial(
        cls, x: np.ndarray, atoms: np.ndarray, charges: np.ndarray, up: int
    ) -> "Correlations":
        """Sum short-range exponentials within nuclei and pair spin sectors.

        Returns:
            One set of electron-nucleus features per nucleus, one for
            each populated pair type and a constant phase column.
        """
        count, n, _ = x.shape
        rates = 2.0 ** np.arange(-3, 3)
        i, j = np.tril_indices(n, -1)
        unlike = (i < up) != (j < up)
        blocks = len(atoms) + 1 + int(unlike.any()) + int((~unlike).any())
        size = (blocks - 1) * len(rates) + 1
        v = np.zeros((count, size))
        k = np.zeros_like(v)
        g = np.zeros((count, n, 3, size))
        v[:, -1] = 1.0

        def accumulate(
            block: int, a: int, b: int | None, delta: np.ndarray, scale: float
        ) -> None:
            sl = slice(block * len(rates), (block + 1) * len(rates))
            r = np.linalg.norm(delta, axis=1)[:, None]
            exponents = scale * rates
            f = np.exp(-exponents * r)
            first = -exponents * f / r
            df = delta[:, :, None] * first[:, None]
            v[:, sl] += f
            k[:, sl] -= (0.5 if b is None else 1.0) * (2 * first + exponents**2 * f)
            g[:, a, :, sl] += df
            if b is not None:
                g[:, b, :, sl] -= df

        for block, atom in enumerate(atoms):
            for a in range(n):
                accumulate(block, a, None, x[:, a] - atom, charges[block])
        block = len(atoms)
        for mask in (unlike, ~unlike):
            for a, b in zip(i[mask].tolist(), j[mask].tolist(), strict=True):
                accumulate(block, a, b, x[:, a] - x[:, b], 2.0)
            block += int(mask.any())
        return cls(v, g.reshape(count, -1, size), k)

    def products(
        self, u: np.ndarray, action: np.ndarray, grad: np.ndarray, weights: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Multiply a signed anchor by linear and nonlinear correlations.

        Returns:
            Weighted field and action rows, with each nonlinear hidden
            unit following the linear block. The quadrature factor must
            already multiply the anchor and its derivatives.
        """
        drift = u[:, None] * self.kinetic - np.einsum("nd,ndf->nf", grad, self.gradient)
        phase = self.value @ weights
        slope = self.gradient @ weights
        square = np.einsum("ndh,ndh->nh", slope, slope)
        value = np.column_stack((self.value[:, :-1], np.sin(phase)))
        correction = np.column_stack(
            (
                drift[:, :-1],
                np.cos(phase) * (drift @ weights)
                + 0.5 * u[:, None] * np.sin(phase) * square,
            )
        )
        return u[:, None] * value, action[:, None] * value + correction


class ProductFit:
    """Minimize a shifted action at fixed overlap with a neural anchor."""

    def __init__(
        self,
        coordinates: Correlations,
        u: np.ndarray,
        action: np.ndarray,
        grad: np.ndarray,
        energy: float,
        ridge: float = 1e-4,
    ) -> None:
        if ridge <= 0 or not np.linalg.norm(u):
            raise ValueError("Expected positive regularization and nonzero anchor")
        self.ridge = ridge
        scale = np.linalg.norm(u)
        self.u = u / scale
        self.r = (action - energy * u) / scale
        self.x = coordinates.value
        self.g = coordinates.gradient
        self.d = self.u[:, None] * coordinates.kinetic - np.einsum(
            "nd,ndf->nf", grad / scale, self.g
        )
        self.linear = self.d[:, :-1] + self.r[:, None] * (
            self.x[:, :-1] - (self.u**2 @ self.x[:, :-1])
        )
        self.norm2 = float(self.r @ self.r)

    def objective(self, flat: np.ndarray) -> tuple[float, np.ndarray]:
        """Differentiate the optimized regularized residual by stationarity.

        Returns:
            Squared defect relative to the uncorrected anchor, including
            the readout penalty, and its gradient in hidden weights. An
            exact eigenfunction has zero loss for every hidden layer.
        """
        if self.norm2 == 0:
            return 0.0, np.zeros_like(flat)
        p = flat.reshape(self.x.shape[1], -1)
        phase = self.x @ p
        sine, cosine = np.sin(phase), np.cos(phase)
        drift = self.d @ p
        slope = self.g @ p
        square = np.einsum("ndh,ndh->nh", slope, slope)
        centered = sine - self.u**2 @ sine
        hidden = (
            self.r[:, None] * centered
            + cosine * drift
            + 0.5 * (self.u[:, None] * sine * square)
        )
        a = np.column_stack((self.linear, hidden))
        c = linalg.solve(
            a.T @ a + self.ridge * np.eye(a.shape[1]), -(a.T @ self.r), assume_a="pos"
        )
        residual = self.r + a @ c
        loss = (residual @ residual + self.ridge * (c @ c)) / self.norm2
        adj = 2 * residual[:, None] * c[None, self.linear.shape[1] :] / self.norm2
        # Include the derivative of the overlap constraint on every unit.
        ds = adj * (self.r[:, None] + 0.5 * self.u[:, None] * square) - (
            self.u[:, None] ** 2 * (self.r @ adj)
        )
        dp = self.x.T @ (cosine * ds - sine * adj * drift)
        dp += self.d.T @ (adj * cosine)
        slope *= (adj * self.u[:, None] * sine)[:, None]
        dp += self.g.reshape(-1, self.g.shape[-1]).T @ slope.reshape(-1, p.shape[1])
        return float(loss), dp.ravel()
