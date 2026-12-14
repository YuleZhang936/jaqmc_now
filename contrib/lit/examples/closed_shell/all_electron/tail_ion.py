# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolve short-distance correlations in a learned residual ion."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from ion_modes import ion_basis
from jaqmc_contrib_lit.exchange import action
from jaqmc_contrib_lit.ion_contacts import product_layer, sample_ion
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import environments
from scipy import linalg

RIDGES = np.array([1e-7, 1e-9, 1e-11, 1e-13])


def fields(
    net: CoulombHamiltonian, param: np.ndarray, degree: int
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Return the learned ionic tangent fields and correlated product units."""
    env = environments(net)
    extra, weights = product_layer(net, degree)
    w = jnp.asarray(param)
    a = jnp.asarray(weights)

    def evaluate(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, h = action(net, env, x, w)
        u, f = action(net, extra, x, a)
        return jnp.concatenate((v, u)), jnp.concatenate((h, f))

    return evaluate


def solve(s: np.ndarray, k: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Return regularized neural and augmented ion fits with a common sign."""
    size = len(ref)
    old = np.pad(ref, (0, len(s) - size))
    answers = [old]
    for n in (size, len(s)):
        scale = np.sqrt(k.diagonal()[:n] + 0.25 * s.diagonal()[:n])
        gram = k[:n, :n] / scale / scale[:, None]
        rhs = (s[:n] @ old) / scale
        val, u = linalg.eigh(gram)
        np.testing.assert_(val[0] > -1e-11)
        for ridge in RIDGES:
            c = u @ ((u.T @ rhs) / (np.maximum(val, 0) + ridge)) / scale
            c = np.pad(c, (0, len(s) - n))
            answers.append(c * np.sqrt((old @ s @ old) / (c @ s @ c)))
    return np.column_stack(answers)


def fit(tag: str, output: Path) -> None:
    """Fit on independent scrambles and select on separate draws of the same mixture."""
    start = perf_counter()
    with (
        np.load(DATA / f"{tag}_scatter_fit.npz") as d,
        np.load(DATA / f"{tag}_span.npz") as span,
        np.load(DATA / f"{tag}_scatter.npz") as prev,
    ):
        seed = int(d["seed"])
        np.testing.assert_equal(seed, span["seed"])
        np.testing.assert_equal(seed, prev["seed"])
        param = d["params"][1]
        ref = d["coeff"][1, 3:, 4]
        zero = float(d["zero"])

    net, _, origin = ion_basis(tag)
    np.testing.assert_equal(net.shift, zero)
    np.testing.assert_equal(origin, seed)
    degree = 6 if len(net.atoms) == 1 else 5
    batch = jax.jit(jax.vmap(fields(net, param, degree)))
    hashes = []
    coeff: np.ndarray | None = None
    results = []
    for i in range(20):
        stream = 707 if i < 8 else 709 if i < 12 else 713
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(stream, i)))
        count = 32768 if i < 8 else 16384
        x, logq = sample_ion(net, rng, count)
        hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
        weights = np.exp(-0.5 * logq) / np.sqrt(count)
        values = []
        for j in range(0, count, 1024):
            sl = slice(j, j + 1024)
            v, h = (
                np.asarray(item) * weights[sl, None]
                for item in batch(jnp.asarray(x[sl]))
            )
            if i < 8:
                if i == 0 and j == 0:
                    s = np.zeros((v.shape[1], v.shape[1]))
                    k = np.zeros_like(s)
                s += v.T @ v
                k += h.T @ h
            else:
                assert coeff is not None
                u, w = v @ coeff, h @ coeff
                values.append(
                    np.stack(
                        ((u * u).sum(0), (u * w).sum(0), (w * w).sum(0), u[:, 0] @ u)
                    )
                )
        if i == 7:
            coeff = solve(s, k, ref)
            rms = np.sqrt((coeff * (k @ coeff)).sum(0) / (coeff * (s @ coeff)).sum(0))
            print(tag, "fit", rms, flush=True)
        if i >= 8:
            results.append(np.sum(values, axis=0))
        if i == 11:
            moments = np.mean(results, axis=0)
            tune = np.sqrt(moments[2] / moments[0])
            choice = int(tune.argmin())
            print(tag, "tuning", tune, choice, flush=True)
        print(tag, i, v.shape, perf_counter() - start, flush=True)
    assert coeff is not None
    held = np.mean(results[4:], axis=0)
    print(tag, "held", np.sqrt(held[2] / held[0]), flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=zero,
        params=param,
        degree=degree,
        choice=choice,
        coeff=coeff,
        ridges=RIDGES,
        rms=rms,
        digests=hashes,
        moments=results,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        fit(args.tag, args.output)
