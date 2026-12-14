# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test the full Coulomb equation and the two-shift resolvent identity."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from match_solve import METHODS, parent, replay
from partition_solve import paired
from scatter_grams import Continuum
from scatter_validate import observations


@jax.jit
def evaluate(
    product: jax.Array, c: jax.Array, z: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return four one-frequency observables and a cross-frequency discrepancy."""
    n = len(c)
    s = product[:n, :n]
    g = jnp.stack((s, product[:n, n:], product[n:, n:]))
    values = observations(g, c, z)
    v = s @ c
    lag = 12
    overlap = (c[:, :-lag].conj() * v[:, lag:]).sum(0)
    predicted = (v[0, lag:] - v[0, :-lag].conj()) / (z[lag:] - z[:-lag].conj())
    return values, overlap - predicted


def direct_check(
    rows: jax.Array,
    angular: jax.Array,
    solutions: list[jax.Array],
    z: jax.Array,
    data: np.ndarray,
) -> None:
    """Check both full residual estimates on nine shifts for each candidate."""
    idx = np.linspace(0, len(z) - 1, 9, dtype=int)
    v, w = jnp.hsplit(rows, 2)
    for j, c in enumerate(solutions):
        residual = w @ c[:, idx] - (v @ c[:, idx]) * z[idx] - v[:, :1]
        u, b = jnp.vsplit(residual, 2)
        direct = jnp.stack(
            ((abs(residual) ** 2).sum(0) / 2, ((u.conj() * b).T @ angular).real)
        )
        np.testing.assert_allclose(direct, data[:, j, 1][:, idx], rtol=3e-6, atol=1e-6)


def validate(
    tag: str, source: Path, cache: Path, model: Path, vectors: Path, output: Path
) -> None:
    """Test matched models on new angular pairs without tail substitution."""
    start = perf_counter()
    with np.load(model) as archive:
        data = dict(archive)
    layer = Continuum(tag, source, DATA / f"{tag}_scatter_fit.npz")
    for key, value in (
        ("tag", tag),
        ("seed", layer.seed),
        ("zero", layer.zero),
        ("ion", layer.choice),
        ("z", layer.z),
        ("methods", METHODS),
    ):
        np.testing.assert_equal(data[key], value)
    np.testing.assert_allclose(
        layer.z[12:] - layer.z[:-12], layer.z.imag[:-12], atol=1e-12
    )
    z = jnp.asarray(layer.z)
    _, initial, _, _ = parent(tag)
    matched, refined = replay(data)
    # The primary results are computed directly from their compact archives.
    solutions = [jnp.asarray(initial)]
    solutions.extend(
        jnp.asarray(np.load(vectors / f"{name}.npy")) for name in METHODS[1:-2]
    )
    solutions.extend((jnp.asarray(matched), jnp.asarray(refined)))
    with np.load(DATA / f"{tag}_scatter_test.npz") as previous:
        seen = set(np.r_[data["digests"], previous["digests"]])
    hashes = []
    groups = []
    masses = []
    outer = []
    closure = []
    for i in range(8):
        with (
            np.load(source / f"{i}.npz") as d,
            np.load(cache / f"631_{i}.npz") as ionic,
        ):
            np.testing.assert_equal(d["tag"], tag)
            digest = str(d["digest"])
            r = (
                np.linalg.norm(d["x"] - layer.layer.center, axis=2)
                .max(1)
                .reshape(2, -1)
            )
            np.testing.assert_allclose(r[0], r[1], rtol=1e-12)
            sample_seconds = float(d["seconds"])
            fields_seconds = float(ionic["seconds"])
        np.testing.assert_(digest not in seen)
        hashes.append(digest)
        seen.add(digest)
        rows, angular = layer.rows(source, cache, 631, i, digest, paired=True)
        np.testing.assert_equal(len(angular), 16384)
        weights = jnp.asarray(angular)
        grams = paired(rows, weights)
        masses.append(np.asarray(grams[:, :2, :2].diagonal(axis1=1, axis2=2)))
        values, errors = zip(
            *(evaluate(g, c, z) for g in grams for c in solutions), strict=True
        )
        group = np.stack(values).reshape(2, len(METHODS), 4, -1)
        groups.append(group)
        closure.append(np.stack(errors[len(METHODS) :]))
        if i == 0:
            direct_check(rows, weights, solutions, z, group)
        del grams
        far = paired(rows * jnp.asarray(r.ravel() > 50)[:, None], weights)
        outer.append(
            np.stack(
                [evaluate(g, c, z)[0][:2] for g in far for c in solutions]
            ).reshape(2, len(METHODS), 2, -1)
        )
        del rows, far
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=layer.seed,
        zero=layer.zero,
        z=layer.z,
        methods=METHODS,
        mass=masses,
        digests=hashes,
        history=groups,
        exterior=outer,
        closure=closure,
        count=len(angular),
        boundary=50.0,
        lag=12,
        fields_seconds=fields_seconds,
        sample_seconds=sample_seconds,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for arg in ("input", "cache", "model", "vectors", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(
            args.tag, args.input, args.cache, args.model, args.vectors, args.output
        )
