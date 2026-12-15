# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Singlet neural geminals for all-electron NES in Cartesian coordinates."""

from collections.abc import Callable
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaqmc.array_types import ArrayDict, Params
from jaqmc.data import Data
from jaqmc.geometry.obc import pair_displacements_within
from jaqmc.laplacian import forward_laplacian
from jaqmc.utils.config import configurable_dataclass


class Replicas(Data):
    """One joint walker with shape (states, electrons, 3)."""

    electrons: jax.Array


def replace_pair(core: jax.Array, active: jax.Array) -> jax.Array:
    """Contract one active singlet pair with cofactors of the core geminal.

    Returns:
        The linear coefficient in det(core + t * active) for each output.
    """
    if core.shape[0] == 1:
        return active[0, 0]
    if core.shape[0] == 2:
        return (
            core[0, 0] * active[1, 1]
            + core[1, 1] * active[0, 0]
            - core[1, 0] * active[0, 1]
            - core[0, 1] * active[1, 0]
        )
    return jnp.einsum("ij,ijk->k", jax.grad(jnp.linalg.det)(core), active)


def determinant(matrix: jax.Array) -> jax.Array:
    """Evaluate small joint determinants without an inverse near nodes.

    Returns:
        Signed joint amplitude.
    """
    if matrix.shape[0] == 1:
        return matrix[0, 0]
    if matrix.shape[0] == 2:
        return matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    return jnp.linalg.det(matrix)


@configurable_dataclass
class PairedStates:
    """Spin singlet with one active pair in a shared neural environment.

    Args:
        charges: All-electron nuclear charges.
        atoms: Nuclear coordinates in bohr.
        electrons: Even electron count, with all spin-up rows first.
        states: Number of replicas and output columns.
        sector: Scalar, polar z, or spatially unrestricted readout.
            The atomic s and p blocks have L=0 and L=1 respectively.
        width: Width of the two hidden layers.
        pair_slope: Spin-independent logarithmic pair slope. The default
            cancels the Coulomb pole for unlike spins away from nodes.
    """

    charges: tuple[int, ...] = (2,)
    atoms: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0),)
    electrons: int = 2
    states: int = 1
    sector: Literal["s", "p", "all"] = "s"
    width: int = 16
    pair_slope: float = 0.5

    def __post_init__(self) -> None:
        if (
            self.electrons < 2
            or self.electrons % 2
            or self.states < 1
            or self.width < 1
        ):
            raise ValueError("Need even electron count, positive state count and width")
        if (
            not self.charges
            or len(self.atoms) != len(self.charges)
            or min(self.charges) <= 0
        ):
            raise ValueError("Need a positive charge for each nuclear position")
        if not np.isfinite(self.pair_slope):
            raise ValueError("Non-finite pair slope")
        if len(set(self.atoms)) != len(self.atoms):
            raise ValueError("Coincident nuclei")

    @property
    def center(self) -> jax.Array:
        return jnp.asarray(
            np.average(self.atoms, axis=0, weights=self.charges), dtype=float
        )

    def data_init(self, size: int, rngs: jax.Array) -> Replicas:
        """Initialize finite, independent replica coordinates.

        Returns:
            Batched joint walkers.
        """
        shape = (size, self.states, self.electrons, 3)
        return Replicas(jax.random.normal(rngs, shape) + self.center)

    def init_params(self, data: Replicas, rngs: jax.Array) -> ArrayDict:
        """Initialize independent readout columns without orbital or energy data.

        Returns:
            A real parameter tree in the configured JAX precision.
        """
        del data
        seed = int.from_bytes(
            np.asarray(jax.random.key_data(rngs), dtype=">u4").tobytes(), "big"
        )
        rng = np.random.default_rng(seed)
        core = max(self.charges)
        valence = 1.0 if self.electrons > 2 else max(0.85, 0.9 * core)
        rates = np.full(self.states + 1, valence)
        if self.sector == "p":
            rates[1:] = np.geomspace(0.65, 0.23, self.states)
        elif self.sector == "all" and self.states > 1:
            rates[2:] = np.geomspace(0.65, 0.23, self.states - 1)
        w = self.width
        inputs = 15 if self.sector == "all" else 9
        if len(self.atoms) > 1:
            inputs += 3
        params = dict(
            layer=rng.normal(size=(inputs, w)) * 0.5,
            bias=rng.normal(size=w) * 0.2,
            layer2=rng.normal(size=(w, w)) * (0.4 / np.sqrt(w)),
            readout=rng.normal(size=(w, self.states + int(self.electrons > 2)))
            * (0.08 / np.sqrt(w)),
            decay=np.log(rates),
            beta=np.log(core),
            screen=np.full(len(set(self.charges)), 0.4),
            cusp=-0.3,
        )
        return jax.tree.map(lambda v: jnp.asarray(v, dtype=float), params)

    def amplitudes(self, p: ArrayDict, x: jax.Array, axis: int = 2) -> jax.Array:
        """Evaluate all real amplitudes on one physical electron configuration.

        Returns:
            A vector of length states.
        """
        n = self.electrons
        h = n // 2
        a = x - self.center
        radii = jnp.linalg.norm(x[:, None] - jnp.asarray(self.atoms), axis=-1)
        r = jnp.sqrt(1 + jnp.sum(a**2, axis=1))
        _, distance = pair_displacements_within(x)
        u = (distance / (1 + distance)) ** 2
        species = np.unique(self.charges, return_inverse=True)[1]
        screen = radii / (1 + jnp.exp(p["screen"])[species] * radii)
        smooth = (radii - screen).mean(1)
        cusp = -(screen @ jnp.asarray(self.charges, dtype=float))
        env = jnp.exp(cusp[:, None] - smooth[:, None] * jnp.exp(p["decay"])[None, :])
        features = radii**2 / (1 + radii**2)
        radial = features.mean(1)
        single = jnp.stack([radial, radial**2, u.sum(1) / (n - 1)], axis=1)
        if len(self.atoms) > 1:
            centered = features - radial[:, None]
            single = jnp.column_stack((single, (centered**2).mean(1)))
        if self.sector == "all":
            single = jnp.column_stack((single, a / (1 + r[:, None])))
        normalized_dot = (a @ a.T) / (1 + r[:, None]) / (1 + r[None, :])
        pair_shape = (n, n, single.shape[1])
        features = jnp.concatenate(
            [
                jnp.broadcast_to(single[:, None, :], pair_shape),
                jnp.broadcast_to(single[None, :, :], pair_shape),
                jnp.stack((u, u * u, normalized_dot), axis=-1),
            ],
            axis=2,
        )
        if len(self.atoms) > 1:
            features = jnp.concatenate(
                [features, (centered @ centered.T)[:, :, None]], axis=-1
            )
        hidden = jnp.tanh(features @ p["layer"] + p["bias"])
        logits = (hidden + jnp.tanh(hidden @ p["layer2"])) @ p["readout"]
        if self.electrons == 2 and self.sector == "s" and self.states == 1:
            output = jnp.exp(logits)
        else:
            output = 1 + logits
        orbital = env[:, 1:]
        if self.sector == "p":
            orbital = orbital * a[:, axis, None]
        paired = output[:, :, : self.states] * orbital[:, None, :] * env[None, :, 0:1]
        active = paired[:h, h:] + paired[h:, :h].transpose(1, 0, 2)
        if h == 1:
            amplitude = active[0, 0]
        else:
            core = jnp.exp(cusp - jnp.exp(p["beta"]) * smooth)
            matrix = (
                core[:h, None]
                * core[None, h:]
                * (output[:h, h:, -1] + output[h:, :h, -1].T)
            )
            amplitude = replace_pair(matrix, active)
        return amplitude * jnp.exp(
            0.5
            * self.pair_slope
            * (distance / (1 + jnp.exp(p["cusp"]) * distance)).sum()
        )

    def evaluate(
        self, params: Params, data: Replicas, *, precision: str | None = None
    ) -> jax.Array:
        """Compute the log absolute joint determinant for NES sampling.

        Returns:
            Scalar log amplitude.

        Raises:
            ValueError: Separate sampler precision is unsupported.
        """
        if precision is not None:
            raise ValueError("The sampler uses the model precision")
        matrix = jax.vmap(self.amplitudes, (None, 0))(
            cast(ArrayDict, params), data.electrons
        )
        return jnp.log(jnp.abs(determinant(matrix)))

    def fields(
        self, p: ArrayDict, x: jax.Array, axis: int = 2
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Differentiate each physical amplitude before taking any ratios.

        Returns:
            Signed amplitudes, Coulomb actions and summed Cartesian derivatives.
        """
        return self.action(lambda y: self.amplitudes(p, y, axis), x)

    def action(
        self,
        amplitudes: Callable[[jax.Array], jax.Array],
        x: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Apply the same all-electron Hamiltonian to an arbitrary output bank.

        Returns:
            The wavefunctions, their actions and summed electron gradients.
        """
        i, j = np.triu_indices(self.electrons, 1)
        a, b = np.triu_indices(len(self.charges), 1)
        atoms = jnp.asarray(self.atoms)
        z = jnp.asarray(self.charges, dtype=float)
        potential = (
            (1 / jnp.linalg.norm(x[i] - x[j], axis=1)).sum()
            - (z / jnp.linalg.norm(x[:, None] - atoms, axis=2)).sum()
            + (z[a] * z[b] / jnp.linalg.norm(atoms[a] - atoms[b], axis=1)).sum()
        )
        result = forward_laplacian(amplitudes)(x)
        derivative = result.dense_jacobian.reshape(self.electrons, 3, -1).sum(0)
        return result.x, result.x * potential - 0.5 * result.laplacian, derivative

    def joint_energy(self, params: Params, data: Replicas) -> jax.Array:
        """Evaluate the NES energy trace for one joint walker.

        Returns:
            Local energy of the replicated system in Ha.
        """
        psi, action, _ = jax.vmap(self.fields, (None, 0))(
            cast(ArrayDict, params), data.electrons
        )
        if self.states <= 2:
            value, directional = jax.jvp(determinant, (psi,), (action,))
            return directional / value
        return jnp.trace(jnp.linalg.solve(psi, action))
