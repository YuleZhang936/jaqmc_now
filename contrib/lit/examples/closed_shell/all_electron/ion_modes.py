# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Improve the scalar and vector spectator wavefunctions on the isolated ion."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA, HERE
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.ionic_motion import core_vectors
from jaqmc_contrib_lit.mode_fit import relax_modes
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.orbital import Ritz
from spectator_fit import readout


def ion_basis(
    tag: str,
) -> tuple[CoulombHamiltonian, Callable[[jax.Array], tuple[jax.Array, jax.Array]], int]:
    """Return the ionic Hamiltonian, signed scalar and polar readouts, and seed."""
    prefix = HERE / "checkpoints"
    name = tag.split("_")[0]
    ion = load_ground(GroundStateConfig(checkpoint_path=str(prefix / (name + "_ion"))))
    core = load_ground(
        GroundStateConfig(checkpoint_path=str(prefix / (name + "_dication")))
    )
    with (
        np.load(DATA / f"{tag}_leg.npz") as leg,
        np.load(DATA / f"{tag}_spectator.npz") as state,
    ):
        seed = int(leg["seed"])
        np.testing.assert_equal(state["seed"], seed)
        np.testing.assert_equal(state["zero"], leg["zero"])
        zero = float(leg["zero"])
        scalar = jnp.asarray(state["coefficients"][:, 1])
        vector = jnp.asarray(leg["coefficients"][:, 1])
    h = CoulombHamiltonian(
        ion.system.electron_spins, ion.data.atoms, ion.data.charges, zero
    )
    up, down = h.spins
    np.testing.assert_equal(core.system.electron_spins, (up - 1, down))
    center = jnp.average(h.atoms, weights=h.charges, axis=0)
    index = np.arange(h.ne)
    rows = jnp.asarray([index[index != i] for i in range(up)])
    signs = jnp.asarray((-1) ** np.arange(up))
    first, second = np.where(~np.eye(h.ne, dtype=bool))
    sectors = [
        (first[mask], second[mask])
        for a in (False, True)
        for b in (False, True)
        if (mask := ((first < up) == a) & ((second < up) == b)).any()
    ]

    def basis(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        relative = x - center
        signed = signs * jax.vmap(core.amplitude)(x[rows])
        polar = jnp.einsum(
            "p,pij->ij", signed, core_vectors(relative[:up], relative[rows])
        )
        p = polar @ vector
        raw = readout(ion, x)
        u = raw @ scalar
        # Local factors carry either no angular index or one polar index.
        # The two ionic sectors can correct one another without a node ratio.
        radius = jnp.linalg.norm(x[:, None] - h.atoms, axis=-1) * h.charges
        grids = jnp.exp(-radius[..., None] * 2.0 ** jnp.arange(-3, 3)).reshape(h.ne, -1)
        parts = [grids[:up].sum(0), grids[up:].sum(0)]
        arrows = [relative[:up].T @ grids[:up], relative[up:].T @ grids[up:]]
        for a, b in sectors:
            dist = jnp.linalg.norm(x[a] - x[b], axis=1)
            corr = jnp.exp(-dist[:, None] * 2.0 ** jnp.arange(-1, 4))
            pair = (grids[a, 1::2, None] * corr[:, None, :]).reshape(len(a), -1)
            parts.append(pair.sum(0))
            arrows.append(relative[a].T @ pair)
        f = jnp.concatenate(parts)
        g = jnp.column_stack(arrows)
        s = jnp.concatenate((u[None], raw, u * f, p @ g))
        v = jnp.column_stack((p, polar, p[:, None] * f, u * g))
        return s, v

    return h, basis, seed


def optimize(grams: np.ndarray) -> np.ndarray:
    """Return the correction to the first field at its own fitted energy."""
    s, t, k = grams
    eye = np.eye(len(s))
    initial = Ritz(np.array([t[0, 0] / s[0, 0]]), eye[:, :1], np.ones((1, 1)))
    model = relax_modes(
        initial, eye[:, 1:], eye[:, :0], s, t, k, penalty=0.5, tolerance=1e-7
    )
    return model.model.vectors[:, 0] - eye[:, 0]


def measure(tag: str, output: Path) -> None:
    """Pool the three Cartesian components and test each fit separately."""
    start = perf_counter()
    h, basis, seed = ion_basis(tag)
    shape = jax.eval_shape(basis, jnp.zeros((h.ne, 3)))
    n = shape[0].shape[0]

    def flat(x: jax.Array) -> jax.Array:
        s, p = basis(x)
        return jnp.concatenate((s, p.ravel()))

    @jax.jit
    def batch(x: jax.Array, q: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, w = jax.vmap(lambda r: h.action(flat, r))(x)
        a, b = v * q[:, None], w * q[:, None]
        s = jnp.column_stack((a[:, :n], b[:, :n]))
        p = jnp.column_stack(
            (a[:, n:].reshape(len(x) * 3, -1), b[:, n:].reshape(len(x) * 3, -1))
        )
        return s.T @ s, p.T @ p / 3

    count = 32768
    digest = []
    groups: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    for i in range(12):
        rng = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=(503 if i < 4 else 509, i))
        )
        x, logq = molecular_sobol(h, rng, count)
        digest.append(hashlib.sha256(x.tobytes()).hexdigest())
        weight = np.exp(-0.5 * logq) / np.sqrt(count)
        accum = [np.zeros((2 * n, 2 * n)), np.zeros((2 * shape[1].shape[1],) * 2)]
        for j in range(0, count, 512):
            result = batch(
                jnp.asarray(x[j : j + 512]), jnp.asarray(weight[j : j + 512])
            )
            for gram, partial in zip(accum, result, strict=True):
                gram[...] += np.asarray(partial)
        for gram, group in zip(accum, groups, strict=True):
            m = len(gram) // 2
            group.append(np.stack((gram[:m, :m], gram[:m, m:], gram[m:, m:])))
        if i in (0, 3, 11):
            print(tag, i, shape, perf_counter() - start, flush=True)
    report: dict[str, Any] = {}
    for key, group in zip(("scalar", "vector"), groups, strict=True):
        fit = np.mean(group[:4], 0)
        delta = optimize(fit)
        a = np.eye(len(delta))[:, 0]
        c = np.column_stack((a, a + delta))
        moments = ((np.stack(group) @ c) * c).sum(2)
        for data in (moments[:4], moments[4:]):
            s, t, k = data.mean(0)
            print(tag, key, t / s, np.sqrt(k / s - (t / s) ** 2), flush=True)
        report[key + "_fit"] = fit
        report[key + "_delta"] = delta
        report[key + "_groups"] = moments
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=h.shift,
        digests=digest,
        seconds=perf_counter() - start,
        **report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.output)
