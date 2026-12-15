# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Independent physical measurements on a shared two-stream NES checkpoint."""

from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammainc
from scipy.stats import qmc

from jaqmc.wavefunction.input.atomic import MoleculeFeatures


class Ensemble:
    """Read raw amplitudes only, with no dependence on the training solver."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.atoms = np.asarray(data["atoms"], dtype=float)
            self.charges = np.asarray(data["charges"], dtype=float)
            self.spins = tuple(int(v) for v in data["spins"])
            self.count = int(data["states"])
            self.penalty = float(data["spin_penalty"])
            self.p = {
                k.removeprefix("params/"): jnp.array(data[k], dtype=float)
                for k in data
                if k.startswith("params/")
            }
            self.layers = int(data["layers"])
        self.n = sum(self.spins)
        self.features = MoleculeFeatures()
        self.channels = [
            slice(i, i + n)
            for i, n in zip((0, self.spins[0]), self.spins, strict=True)
            if n
        ]
        a, b = np.tril_indices(len(self.atoms), -1)
        self.repulsion = np.sum(
            self.charges[a]
            * self.charges[b]
            / np.linalg.norm(self.atoms[a] - self.atoms[b], axis=1)
        )

    def amplitudes(self, electrons: jax.Array) -> jax.Array:
        """Apply the two streams and the spin-block orbital readout.

        Returns:
            Signed real amplitudes for all states.
        """
        p = self.p
        features = self.features(electrons, jnp.asarray(self.atoms))
        h = features["ae_features"]
        pair = features["ee_features"]
        for layer in range(self.layers):
            means = [jnp.broadcast_to(h[s].mean(0), h.shape) for s in self.channels]
            pairs = [pair[:, s].mean(1) for s in self.channels]
            inp = jnp.concatenate([h, *means, *pairs], axis=1)
            new = jnp.tanh(inp @ p[f"single/{layer}/0"] + p[f"single/{layer}/1"])
            h = new + h if h.shape == new.shape else new
            if layer < self.layers - 1:
                new = jnp.tanh(pair @ p[f"pair/{layer}/0"] + p[f"pair/{layer}/1"])
                pair = new + pair if pair.shape == new.shape else new
                pair *= 1 - jnp.eye(self.n)[:, :, None]
        h = jnp.column_stack((h, jnp.ones(self.n)))
        terms = jnp.ones(p["weight"].shape[:2])
        for s in self.channels:
            rate = jnp.exp(p["log_decay"][:, :, s, None, :])
            decay = jnp.exp(-rate * features["r_ae"][s])
            envelope = (p["pi"][:, :, s, None, :] * decay).sum(-1)
            block = envelope * (p["weight"][:, :, s] @ h[s].T)
            terms *= block[..., 0, 0] if block.shape[-1] == 1 else jnp.linalg.det(block)
        return terms.sum(axis=1)

    def fields(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return amplitudes, physical Coulomb action and total Cartesian derivative.

        Returns:
            Three arrays in the original checkpoint coordinates.
        """
        i, j = np.tril_indices(self.n, -1)
        potential = (
            self.repulsion
            + (1 / jnp.linalg.norm(x[i] - x[j], axis=1)).sum()
            - (self.charges / jnp.linalg.norm(x[:, None] - self.atoms, axis=2)).sum()
        )

        def partial(v: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.jvp(
                lambda y: jax.jvp(self.amplitudes, (y,), (v,))[1], (x,), (v,)
            )

        first, second = jax.vmap(partial)(jnp.eye(x.size).reshape(x.size, *x.shape))
        psi = self.amplitudes(x)
        return (
            psi,
            potential * psi - second.sum(0) / 2,
            first.reshape(self.n, 3, self.count).sum(0),
        )

    def integrator(self) -> Callable:
        """Compile the matrix reduction once per ensemble.

        Returns:
            A batched function of positions and sampling densities.
        """

        @jax.jit
        def reduce_batch(x: jax.Array, density: jax.Array) -> tuple[jax.Array, ...]:
            psi, hpsi, derivative = jax.vmap(self.fields)(x)
            bra = psi.T / density
            dipole = jnp.einsum("in,na,nj->aij", bra, x.sum(1), psi)
            grad = jnp.einsum("in,naj->aij", bra, derivative)
            return bra @ psi, bra @ hpsi, (hpsi.T / density) @ hpsi, dipole, grad

        return reduce_batch

    def samples(self, power: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample a normalized mixture of core and diffuse Slater densities.

        Returns:
            Electron positions and joint importance densities.
        """
        m = len(self.atoms)
        draws = qmc.Sobol(self.n * (3 + int(m > 1)), seed=seed).random_base2(power)
        u = draws.reshape(-1, self.n, 3 + int(m > 1))
        atom = (u[:, :, 3] * m).astype(int) if m > 1 else np.zeros(u.shape[:2], int)
        cos = 2 * u[:, :, 1] - 1
        phi = 2 * np.pi * u[:, :, 2]
        sin = np.sqrt(1 - cos**2)
        unit = np.stack([sin * np.cos(phi), sin * np.sin(phi), cos], axis=-1)
        radius = np.empty_like(cos)
        grid = np.geomspace(1e-7, 500, 65536)
        rates = np.column_stack(
            [2 * self.charges, np.broadcast_to([1.25, 0.55, 0.2], (m, 3))]
        )
        weights = np.array([0.44, 0.26, 0.20, 0.10])
        for i, rate in enumerate(rates):
            cdf = gammainc(3.0, grid[:, None] * rate) @ weights
            radius[atom == i] = np.interp(u[:, :, 0][atom == i], cdf, grid)
        x = self.atoms[atom] + radius[:, :, None] * unit
        distances = np.linalg.norm(x[:, :, None] - self.atoms, axis=-1)
        density = (np.exp(-distances[..., None] * rates) * rates**3 * weights).sum(
            axis=(-2, -1)
        ) / (8 * np.pi * m)
        return x, density.prod(1)
