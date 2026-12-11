# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Joint frequency expansion and independent full-determinant response networks."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.network import MolecularHamiltonian, determinant
from jaqmc_contrib_lit.orbital import Ritz


def simpson_grid(a: float, b: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    # Avoid adding a panel for roundoff when the bandwidth is a multiple of eta.
    ratio = (b - a) / eta
    roundoff = 4 * np.finfo(float).eps * max(abs(a), abs(b), eta) / eta
    panels = max(1, int(np.ceil(ratio - roundoff)))
    grid = np.linspace(a, b, 2 * panels + 1)
    weights = np.ones(len(grid))
    weights[1:-1:2] = 4
    weights[2:-1:2] = 2
    return grid, weights / weights.sum()


def rational_coefficients(
    gamma: jax.Array, poles: jax.Array, z: jax.Array
) -> jax.Array:
    """Evaluate Eq. (6), including the trainable rows along the fixed sources.

    Returns:
        Complex amplitudes indexed by frequency, basis function and source.
    """
    select = jnp.eye(gamma.shape[0], gamma.shape[2])
    # lambda / [z(lambda-z)] also preserves the cancellation at large |z|.
    radial = poles / (z[:, None] * (poles - z[:, None]))
    return jnp.einsum("qk,jka->qja", radial, gamma) - select / z[:, None, None]


def band_loss(
    gamma: jax.Array,
    poles: jax.Array,
    v: jax.Array,
    w: jax.Array,
    z: jax.Array,
    quadrature: jax.Array,
) -> jax.Array:
    """Evaluate Eq. (13) for all sampled sources and Simpson frequencies.

    Returns:
        Mean normalized integrated squared residual across the selected axes.
    """
    c = rational_coefficients(gamma, poles, z)
    source = v[:, : gamma.shape[2]]

    # Flatten frequency and source for a single matrix multiply per field.
    def combine(fields: jax.Array, coeff: jax.Array) -> jax.Array:
        return (fields @ coeff.transpose(1, 0, 2).reshape(fields.shape[1], -1)).reshape(
            len(v), len(z), -1
        )

    r = combine(w, c) - combine(v, z[:, None, None] * c) - source[:, None, :]
    return (
        (quadrature[:, None] * (jnp.abs(r) ** 2).sum(0) / (source**2).sum(0))
        .sum(0)
        .mean()
    )


class FrequencyBank(MolecularHamiltonian):
    """Independent signed FermiNet copies and frozen physical sources."""

    def __init__(self, ground: Ground, axes: tuple[int, ...]) -> None:
        super().__init__(ground)
        self.axes = jnp.asarray(axes)
        self.model = ground.model.clone(envelope="abs_isotropic")
        self.batched_values = jax.jit(jax.vmap(self.values, in_axes=(None, 0)))
        self.batched_fields = jax.jit(jax.vmap(self.fields, in_axes=(None, 0)))
        self.batched_ground = jax.jit(jax.vmap(ground.amplitude))

        def pull(p: dict, x: jax.Array, dv: jax.Array, dw: jax.Array) -> dict:
            def accumulate(total: dict, chunk: tuple) -> tuple:
                xx, gv, gw = chunk
                grad = jax.vjp(lambda params: self.batched_fields(params, xx), p)[1](
                    (gv, gw)
                )[0]
                return jax.tree.map(jnp.add, total, grad), None

            return jax.lax.scan(
                accumulate, jax.tree.map(jnp.zeros_like, p), (x, dv, dw)
            )[0]

        self.pull = jax.jit(pull)
        self.source_fields = jax.jit(jax.vmap(self.sources, in_axes=(0, None)))

    def pull_fields(
        self,
        p: dict,
        x: np.ndarray,
        scale: np.ndarray,
        dv: np.ndarray,
        dw: np.ndarray,
        batch_size: int,
    ) -> dict:
        """Backpropagate weighted-field adjoints through the raw network outputs.

        Returns:
            Summed gradient with respect to the supplied network parameters.
        """
        batch = min(len(x), batch_size)
        pad = (-len(x)) % batch
        xx = np.pad(x, ((0, pad), (0, 0), (0, 0)), mode="edge")

        def chunks(adj: np.ndarray) -> np.ndarray:
            return np.pad(adj * scale, ((0, pad), (0, 0))).reshape(
                -1, batch, adj.shape[1]
            )

        return self.pull(p, xx.reshape(-1, batch, *x.shape[1:]), chunks(dv), chunks(dw))

    def initialize(self, count: int, rng: np.random.Generator) -> dict:
        p = jax.tree.map(
            lambda v: np.repeat(np.asarray(v)[None], count, axis=0), self.ground.params
        )
        native = p["params"]
        # One full orbital column per determinant, the same column for both spins.
        mask = np.eye(self.ne, dtype=bool)[
            rng.integers(self.ne, size=(count, self.ground.model.ndets))
        ]
        for kernel in jax.tree.leaves(native["orbital_layer"]):
            _, width, _, _ = kernel.shape
            reset = rng.normal(size=kernel.shape) / np.sqrt(width)
            np.copyto(kernel, reset, where=mask[:, None])
        scales = np.geomspace(1.0, 1 / 128, count)
        for env in native["envelope_layer"].values():
            rates = env["sigma"]
            if self.ground.model.envelope == "isotropic" and (rates <= 0).any():
                raise ValueError(
                    "Positive envelope rates required for frequency training"
                )
            rates *= np.where(
                mask.transpose(0, 2, 1)[:, :, None, :], scales[:, None, None, None], 1.0
            )
        return jax.tree.map(jnp.asarray, p)

    def values(self, p: dict, x: jax.Array) -> jax.Array:
        data = self.ground.data.merge({"electrons": x})

        def one(params: dict) -> jax.Array:
            orbit = self.model.orbitals(params, data, precision="standard")
            return determinant(orbit).sum()

        return jax.vmap(one)(p)

    def fields(self, p: dict, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.action(lambda y: self.values(p, y), x)

    def sources(
        self, x: jax.Array, center: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        g, ag = self.action(self.ground.amplitude, x)
        dip = (center - x.sum(0))[self.axes]
        dg = jax.grad(self.ground.amplitude)(x).sum(0)[self.axes]
        return dip * g, dip * ag + dg, g


def projected_space(
    v: np.ndarray, w: np.ndarray, g: np.ndarray, ns: int, tol: float
) -> Ritz:
    """Solve the source-protected projected equation on fresh weighted fields.

    Returns:
        Physical Ritz poles, basis vectors and dipoles at unit ground norm.

    Raises:
        ValueError: The input fields do not resolve the physical sources.
    """
    scale = np.linalg.norm(g)
    v, w = v / scale, w / scale
    src = v[:, :ns]
    q, r = linalg.qr(src, mode="economic")
    if np.linalg.matrix_rank(r) != ns:
        raise ValueError("Unresolved physical dipole sources in frequency fit")
    inv = linalg.solve_triangular(r, np.eye(ns))
    cross = inv @ (q.T @ v[:, ns:])
    comp = v[:, ns:] - src @ cross
    norm = np.linalg.norm(v[:, ns:], axis=0)
    norm = np.where(norm > 0, norm, 1.0)
    _, sv, vh = linalg.svd(comp / norm, full_matrices=False)
    keep = sv**2 > tol * max(sv[0] ** 2, np.finfo(float).eps)
    tail = vh[keep].T / norm[:, None] / sv[keep]
    trans = np.block([[inv, -cross @ tail], [np.zeros((len(norm), ns)), tail]])
    a, b = v @ trans, w @ trans
    h = a.T @ b
    en, u = linalg.eigh((h + h.T) / 2, a.T @ a)
    return Ritz(en, trans @ u, u.T @ (a.T @ src))
