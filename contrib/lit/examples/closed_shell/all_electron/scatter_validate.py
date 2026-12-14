# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the full and exterior responses on unseen angular pairs."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from partition_solve import metrics, paired, unpack
from scatter_grams import Continuum
from scatter_solve import METHODS, coefficients


@jax.jit
def observations(grams: jax.Array, c: jax.Array, z: jax.Array) -> jax.Array:
    """Return norm, residual squared, optical and stationary estimates."""
    s, t, _ = grams
    stationary = (2 * (s[0] @ c) - (c * (t @ c - z * (s @ c))).sum(0)).imag / z.imag
    return jnp.vstack((metrics(grams, c, z), stationary))


def validate(
    tag: str, source: Path, cache: Path, profile: Path, model: Path, output: Path
) -> None:
    """Measure all frozen alternatives with the same draws and angular partners."""
    start = perf_counter()
    with np.load(model) as archive:
        data = dict(archive)
    changes = coefficients(data)
    layer = Continuum(tag, source, profile, data["directions"])
    for key, value in (
        ("seed", layer.seed),
        ("zero", layer.zero),
        ("tag", tag),
        ("z", layer.z),
        ("ion", layer.choice),
        ("methods", METHODS),
    ):
        np.testing.assert_equal(data[key], value)
    z = jnp.asarray(layer.z)
    solutions = [jnp.asarray(np.vstack((layer.c, a))) for a in changes]
    hashes = []
    groups: list[np.ndarray] = []
    masses = []
    exterior: list[np.ndarray] = []
    boundary = 50.0
    for i in range(8):
        with (
            np.load(source / f"{i}.npz") as d,
            np.load(cache / f"571_{i}.npz") as ionic,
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
            ionic_seconds = float(ionic["seconds"])
        hashes.append(digest)
        np.testing.assert_equal(
            len(set(hashes).union(data["digests"])), len(hashes) + len(data["digests"])
        )
        rows, angular = layer.rows(source, cache, 571, i, digest, paired=True)
        outside = jnp.asarray(r.ravel() > boundary)
        all_grams = paired(rows, jnp.asarray(angular))
        outer = paired(rows * outside[:, None], jnp.asarray(angular))
        for grams, history in ((all_grams, groups), (outer, exterior)):
            observations_by_sector = []
            for product in np.asarray(grams):
                g = jnp.asarray(unpack(product))
                observations_by_sector.append(
                    np.stack([np.asarray(observations(g, c, z)) for c in solutions])
                )
            history.append(np.stack(observations_by_sector))
        masses.append(np.asarray(all_grams[:, :2, :2].diagonal(axis1=1, axis2=2)))
        if i == 0:
            # Direct row check of the selected full residual in both regions.
            probe = np.linspace(0, len(z) - 1, 9, dtype=int)
            c = solutions[int(data["choice"])][:, probe]
            v, w = jnp.hsplit(rows, 2)
            residual = w @ c - (v @ c) * z[probe] - v[:, :1]
            for a, history in (
                (residual, groups),
                (residual * outside[:, None], exterior),
            ):
                u, b = jnp.vsplit(a, 2)
                direct = jnp.stack(
                    ((abs(a) ** 2).sum(0) / 2, ((u.conj() * b).T @ angular).real)
                )
                np.testing.assert_allclose(
                    direct,
                    history[0][:, int(data["choice"]), 1][:, probe],
                    rtol=2e-6,
                    atol=1e-6,
                )
        del rows
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=layer.seed,
        zero=layer.zero,
        z=layer.z,
        methods=METHODS,
        choice=data["choice"],
        mass=masses,
        digests=hashes,
        history=groups,
        exterior=exterior,
        boundary=boundary,
        count=len(angular),
        sample_seconds=sample_seconds,
        ionic_seconds=ionic_seconds,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for arg in ("input", "cache", "profile", "model", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(
            args.tag, args.input, args.cache, args.profile, args.model, args.output
        )
