# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure contact products and outgoing waves about the frozen ionic response."""

import argparse
import hashlib
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.exchange import action, environments, product_weights
from jaqmc_contrib_lit.network import CoulombHamiltonian
from partition_solve import unpack
from scipy.special import gammaincinv, logsumexp
from scipy.stats import qmc
from tail_fields import Model, blocks, channels, parent
from tail_solve import BLOCKS, increments


def start_point(
    tag: str, folder: Path, stream: int
) -> tuple[Model, np.ndarray, np.ndarray]:
    """Return parent coefficients and the 64 frozen ion directions for these draws."""
    base, c = parent(tag, folder)
    np.testing.assert_equal(base["stream"], stream)
    with (
        np.load(DATA / f"{tag}_tail.npz") as fit,
        np.load(DATA / f"{tag}_tail_test.npz") as held,
    ):
        for key in ("tag", "seed", "z", "threshold"):
            np.testing.assert_equal(fit[key], base[key])
        if stream == 673:
            np.testing.assert_equal(fit["digests"], base["digests"])
        elif stream == 701:
            np.testing.assert_equal(held["digests"], base["digests"])
        else:
            np.testing.assert_equal(stream, 727)
            np.testing.assert_equal(
                len(set(np.r_[held["digests"], base["digests"]])), 16
            )
        ion = fit["labels"] == BLOCKS.index("ion")
        trial = fit["directions"][:, ion]
        change = increments(dict(fit))[-1][ion]
    return base, np.vstack((c, change)), trial


def field_rows(
    tag: str,
    folder: Path,
    cache: Path,
    base: Model,
    trial: np.ndarray,
    degree: int,
    directions: np.ndarray | None = None,
) -> Iterator[tuple[jax.Array, jax.Array, np.ndarray]]:
    """Yield ordinary fields with optional compression of both new sectors."""
    batch, labels = channels(tag, folder, DATA)
    identity = np.eye(int(np.count_nonzero(labels == 1)))
    # The old ion plus its aligned difference is exactly the improved ion.
    radial = np.zeros((len(labels), len(identity)))
    radial[labels == 0] = radial[labels == 1] = identity
    nrad = len(identity)
    with np.load(folder / "0.npz") as row:
        net = CoulombHamiltonian(
            tuple(row["spins"]),
            jnp.asarray(row["atoms"]),
            jnp.asarray(row["charges"]),
            float(row["zero"]),
        )
    env = environments(net, 2, tangent=False, products=True)
    units = jnp.asarray(product_weights(np.asarray(net.charges), degree))
    forward = jax.vmap(lambda x: action(net, env, x, units))
    if directions is not None:
        radial = radial @ directions[:nrad]
    projection = np.column_stack((trial, radial))

    @jax.jit
    def contact(x: jax.Array, weight: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, w = forward(x)
        if directions is not None:
            q = jnp.asarray(directions[nrad:])
            v, w = v @ q, w @ q
        return weight[:, None] * v, weight[:, None] * w

    for i, (rows, angular, far) in enumerate(
        blocks(tag, folder, cache, base, batch, projection)
    ):
        with np.load(folder / f"{i}.npz") as data:
            x, weight = data["x"], data["weight"]
        pieces = []
        for j in range(0, len(x), 256):
            sl = slice(j, j + 256)
            a, b = contact(jnp.asarray(x[sl]), jnp.asarray(weight[sl]))
            v, w = jnp.hsplit(rows[sl], 2)
            if directions is None:
                pieces.append(jnp.column_stack((v, a, w, b)))
            else:
                k = directions.shape[1]
                pieces.append(
                    jnp.column_stack(
                        (v[:, :-k], v[:, -k:] + a, w[:, :-k], w[:, -k:] + b)
                    )
                )
        yield jnp.vstack(pieces), angular, far


def compact_metric(
    folder: Path, base: Model, degree: int
) -> tuple[np.ndarray, list[str]]:
    """Return an independent compact action metric on diffuse and core samples."""
    with np.load(folder / "0.npz") as row:
        atoms, charges = row["atoms"], row["charges"]
        net = CoulombHamiltonian(
            tuple(row["spins"]),
            jnp.asarray(atoms),
            jnp.asarray(charges),
            float(row["zero"]),
        )
    env = environments(net, 2, tangent=False, products=True)
    units = jnp.asarray(product_weights(charges, degree))
    center = base["z"].real.mean()

    @jax.jit
    @jax.vmap
    def shifted(y: jax.Array) -> jax.Array:
        u, w = action(net, env, y, units)
        return w - center * u

    # Every electron independently draws a localized or diffuse density.
    rates = np.r_[1.84 * charges, np.full(len(atoms), 1.1)]
    sites = np.vstack((atoms, atoms))
    prob = (
        np.r_[charges**2 / (charges**2).sum(), np.full(len(atoms), 1 / len(atoms))] / 2
    )
    log_norm = np.log(prob * rates**3 / (8 * np.pi))
    hashes = []
    gram = None
    for group in range(2):
        rng = np.random.default_rng(
            np.random.SeedSequence(int(base["seed"]), spawn_key=(743, group))
        )
        u = qmc.Sobol(
            4 * net.ne, scramble=True, seed=int(rng.integers(2**32))
        ).random_base2(16)
        pick, r, polar, phi = np.split(np.clip(u, 1e-15, 1 - 1e-15), 4, axis=1)
        idx = np.searchsorted(prob.cumsum()[:-1], pick)
        radius = gammaincinv(3, r) / rates[idx]
        cos = 2 * polar - 1
        sin = np.sqrt(1 - cos**2)
        direction = np.stack(
            (sin * np.cos(2 * np.pi * phi), sin * np.sin(2 * np.pi * phi), cos), axis=2
        )
        x = sites[idx] + radius[:, :, None] * direction
        hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
        distance = np.linalg.norm(x[:, :, None] - sites, axis=3)
        logq = logsumexp(log_norm - rates * distance, axis=2).sum(1)
        weight = np.exp(-0.5 * logq) / np.sqrt(2 * len(x))
        for j in range(0, len(x), 4096):
            rows = jnp.vstack(
                [shifted(jnp.asarray(x[k : k + 256])) for k in range(j, j + 4096, 256)]
            )
            rows *= jnp.asarray(weight[j : j + 4096, None])
            moment = rows.T @ rows
            gram = moment if gram is None else gram + moment
            gram.block_until_ready()
    assert gram is not None
    return np.asarray(gram), hashes


def integrate(tag: str, folder: Path, cache: Path, output: Path) -> None:
    """Fit on stream 701 and reproduce the earlier validation observables."""
    start = perf_counter()
    base, c, trial = start_point(tag, folder, 701)
    with np.load(folder / "0.npz") as row:
        degree = 5 if len(row["atoms"]) == 1 else 4
    gram = None
    for i, (rows, _, _) in enumerate(
        field_rows(tag, folder, cache, base, trial, degree)
    ):
        moment = rows.T @ rows / 2
        gram = moment if gram is None else gram + moment
        gram.block_until_ready()
        print(tag, i, rows.shape, perf_counter() - start, flush=True)
    assert gram is not None
    g = unpack(np.asarray(gram))
    extra, hashes = compact_metric(folder, base, degree)
    extra = extra * len(base["digests"]) / g[0, 1, 1]
    np.testing.assert_equal(len(extra), len(g[0]) - len(c) - len(trial) // 2)
    g /= g[0, 1, 1]
    np.testing.assert_(np.isfinite(g).all())
    np.savez(
        output,
        allow_pickle=False,
        **{
            key: base[key]
            for key in ("tag", "seed", "z", "threshold", "energy", "digests")
        },
        grams=g,
        extra=extra,
        extra_digests=hashes,
        c=c,
        radial=len(trial) // 2,
        degree=degree,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        integrate(args.tag, args.folder, args.cache, args.output)
