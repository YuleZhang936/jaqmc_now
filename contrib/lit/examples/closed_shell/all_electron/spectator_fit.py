# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure and reduce the isolated residual ion's energy spread."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA, HERE
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.ground import Ground, load_ground
from jaqmc_contrib_lit.mode_fit import relax_modes
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.orbital import Ritz


def readout(ion: Ground, x: jax.Array) -> jax.Array:
    """Return signed cation features including spin-resolved three-body correlations."""
    det = ion.determinants(x)
    state = det.sum()
    atoms, charges = ion.data.atoms, ion.data.charges
    r = jnp.linalg.norm(x[:, None] - atoms, axis=2) * charges
    n = ion.system.electron_spins[0]
    i, j = np.tril_indices(len(x), -1)
    distance = jnp.linalg.norm(x[i] - x[j], axis=1)
    factors = []
    grid = 2.0 ** jnp.arange(-3, 3)
    for block in (r[:n], r[n:]):
        factors.append(jnp.exp(-block[..., None] * grid).sum(0).ravel())
    for same in (True, False):
        ok = ((i < n) == (j < n)) == same
        if not ok.any():
            continue
        a, b = i[ok], j[ok]
        pair = jnp.exp(-distance[ok, None] * (2 * grid))
        factors.append(pair.sum(0))
        for active in (a, b):
            radial = jnp.exp(-r[active, ..., None] * grid[1::2])
            if same:
                radial += jnp.exp(-r[b, ..., None] * grid[1::2])
            factors.append(jnp.einsum("ijk,il->jkl", radial, pair).ravel())
            if same:
                break
    return jnp.concatenate((state[None], det, state * jnp.concatenate(factors)))


def solve(matrices: np.ndarray) -> np.ndarray:
    """Return the original and regularized readouts in the same normalization."""
    s, t, k = matrices.mean(0)
    eye = np.eye(len(s))
    initial = Ritz(np.zeros(1), eye[:, :1], np.ones((1, 1)))
    relaxed = relax_modes(initial, eye[:, 1:], eye[:, :0], s, t, k, penalty=0.5)
    return np.column_stack((initial.vectors, relaxed.model.vectors))


def measure(tag: str, output: Path) -> None:
    """Fit the ion on new scrambles and check on separate configurations."""
    start = perf_counter()
    checkpoint = HERE / "checkpoints" / (tag.split("_")[0] + "_ion")
    ion = load_ground(GroundStateConfig(checkpoint_path=str(checkpoint)))
    with np.load(DATA / f"{tag}.npz") as d:
        seed = int(d["seed"])
        zero = float(d["ion_energy"])
    h = CoulombHamiltonian(
        ion.system.electron_spins, ion.data.atoms, ion.data.charges, zero
    )

    @jax.jit
    def gram(x: jax.Array, q: jax.Array) -> jax.Array:
        v, w = jax.vmap(lambda y: h.action(lambda r: readout(ion, r), y))(x)
        both = jnp.column_stack((v, w)) * q[:, None]
        return both.T @ both

    count = 32768
    groups = []
    digests = []
    for i in range(12):
        key = np.random.SeedSequence(seed, spawn_key=(487 if i < 4 else 491, i))
        x, logq = molecular_sobol(h, np.random.default_rng(key), count)
        digests.append(hashlib.sha256(x.tobytes()).hexdigest())
        weights = np.exp(-0.5 * logq) / np.sqrt(count)
        matrix = np.add.reduce(
            [
                np.asarray(
                    gram(jnp.asarray(x[j : j + 512]), jnp.asarray(weights[j : j + 512]))
                )
                for j in range(0, count, 512)
            ]
        )
        m = matrix.shape[0] // 2
        groups.append(np.stack((matrix[:m, :m], matrix[:m, m:], matrix[m:, m:])))
        if i in (0, 3, 11):
            print(
                tag,
                i,
                m,
                np.sqrt(matrix[m, m] / matrix[0, 0]),
                perf_counter() - start,
                flush=True,
            )
    matrices = np.stack(groups)
    c = solve(matrices[:4])
    moments = (c * (matrices @ c)).sum(2)
    s, t, k = moments[4:].mean(0)
    print(tag, "shift", t / s, "spread", np.sqrt(k / s - (t / s) ** 2), flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=zero,
        coefficients=c,
        training=matrices[:4].mean(0),
        moments=moments,
        digests=digests,
        count=count,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.output)
