# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Nonlinear optimization of signed pair features against a complex residual."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize

from jaqmc_contrib_lit.exchange import apply_units, environments, spatial_inputs
from jaqmc_contrib_lit.network import CoulombHamiltonian


def projected_loss(
    v: jax.Array,
    w: jax.Array,
    z: jax.Array,
    residual: jax.Array,
    *,
    penalty: float,
    ridge: float,
) -> jax.Array:
    r"""Return the minimum squared defect per shift after eliminating the readout.

    The weighted residual is that of the frozen solution. Minimize
    :math:`\|R+(W-zV)c\|^2+\lambda^2\|Vc\|^2` with a diagonal
    regularizer proportional to the column costs at each shift.
    Real features share complex readouts over the same configurations.
    This form avoids materializing a design matrix per frequency.
    """
    s = v.T @ v
    t = v.T @ w
    k = w.T @ w
    shift = z[:, None, None]
    gram = k - shift * t.T - shift.conj() * t + (abs(shift) ** 2 + penalty**2) * s
    gram = (gram + gram.conj().swapaxes(1, 2)) / 2
    scale = jnp.maximum(gram.diagonal(axis1=1, axis2=2).real, jnp.finfo(v.dtype).tiny)
    gram += ridge * scale[:, :, None] * jnp.eye(len(s), dtype=v.dtype)
    rhs = (w.T @ residual - z.conj() * (v.T @ residual)).T
    sol = jnp.linalg.solve(gram, rhs[..., None])[..., 0]
    return (abs(residual) ** 2).sum(0) - (rhs.conj() * sol).sum(1).real


def train(
    net: CoulombHamiltonian,
    axis: int,
    initial: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    residual: np.ndarray,
    z: np.ndarray,
    importance: np.ndarray,
    *,
    penalty: float,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Optimize the signed exponential pair layer by variable projection.

    The residual already includes the integration weights applied separately
    to each candidate field. The optimizer uses relative squared errors and
    nonnegative frequency weights. The first radial block is bounded away
    from growth at infinity. Real shifts target bound modes. All spatial
    derivatives include the adjustable contact slopes.

    Returns:
        Learned weights and objective values at each evaluation.

    Raises:
        ValueError: Incompatible samples, shifts or optimization controls.
    """
    m = 4 * len(net.atoms)
    if (
        x.ndim != 3
        or x.shape[1:] != (net.ne, 3)
        or weight.shape != (len(x),)
        or residual.shape != (len(x), len(z))
        or z.ndim != 1
        or not np.all(np.isfinite(z) & (z.imag >= 0))
        or importance.shape != z.shape
        or not np.all(importance >= 0)
        or importance.sum() <= 0
        or not np.all(np.linalg.norm(residual, axis=0) > 0)
        or penalty <= 0
        or steps < 1
        or initial.ndim != 2
        or initial.shape[0] != 3 * m + 12
        or not np.all(initial[:m] < 0)
    ):
        raise ValueError("Expected decaying units, nonzero defects and positive shifts")
    env = environments(net, axis, tangent=False, learn_slopes=True)

    def features(y: jax.Array) -> tuple[jax.Array, jax.Array]:
        return spatial_inputs(env, y), net.potential(y)

    jets, potential = jax.jit(jax.vmap(features))(jnp.asarray(x))
    target = jnp.asarray(residual / np.linalg.norm(residual, axis=0))
    freq = jnp.asarray(z)
    alpha = jnp.asarray(importance / importance.sum())
    weights = jnp.asarray(weight[:, None])

    def loss(param: jax.Array) -> jax.Array:
        v, w = jax.vmap(apply_units, in_axes=(0, 0, None))(jets, potential, param)
        values = projected_loss(
            v * weights, w * weights, freq, target, penalty=penalty, ridge=1e-7
        )
        return alpha @ values

    gradients = jax.jit(jax.value_and_grad(loss))
    history = []

    def evaluate(flat: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = gradients(jnp.asarray(flat.reshape(initial.shape)))
        history.append(float(value))
        return history[-1], np.asarray(grad).ravel()

    lo = np.full_like(initial, -3.0)
    hi = np.full_like(initial, 3.0)
    lo[:m] = -1.8 * float(net.charges.max())
    hi[:m] = 0.4 * initial[:m]
    result = optimize.minimize(
        evaluate,
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=optimize.Bounds(lo.ravel(), hi.ravel()),
        options={"maxiter": steps, "maxcor": 15},
    )
    return result.x.reshape(initial.shape), np.array(history)
