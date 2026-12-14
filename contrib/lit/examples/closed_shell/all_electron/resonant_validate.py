# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test frozen full responses and resolve pole and background action errors."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from partition_solve import metrics, paired, unpack
from resonant_grams import Fields, reference
from resonant_solve import CORRECTIONS, POLES, VARIANTS, responses


@jax.jit
def complete(rows: jax.Array, top: jax.Array) -> jax.Array:
    """Return fields including the old components of poles and corrections."""
    n = len(top)
    v, w = jnp.split(rows, 2, axis=1)
    return jnp.column_stack(
        (v[:, :n], v[:, n:] + v[:, :n] @ top, w[:, :n], w[:, n:] + w[:, :n] @ top)
    )


@jax.jit
def diagnostics(
    grams: jax.Array,
    c: jax.Array,
    z: jax.Array,
    modes: jax.Array,
    energy: jax.Array,
    dipole: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return driven, resonant and remaining squared defects and pole observables."""
    s, t, k = grams
    obs = metrics(grams, c, z)
    # M = (A U - U E). Evaluate the norm of R - M a, retaining interference.
    ma = modes.T @ k - energy[:, None] * (modes.T @ t)
    mv = modes.T @ t.T - energy[:, None] * (modes.T @ s)
    mm = ma @ modes - (mv @ modes) * energy
    mr = ma @ c - mv @ (c * z).at[0].add(1)
    a = dipole[:, None] / (energy[:, None] - z)
    pole = (a.conj() * (mm @ a)).sum(0).real
    background = obs[1] + pole - 2 * (a.conj() * mr).sum(0).real
    elements = jnp.stack(
        [*(jnp.diag(modes.T @ g @ modes) for g in (s, t, k)), s[0] @ modes]
    )
    return jnp.vstack((obs, pole, background)), elements


def verify_rows(
    rows: np.ndarray,
    angular: np.ndarray,
    top: np.ndarray,
    z: np.ndarray,
    modes: list[np.ndarray],
    cases: dict[str, np.ndarray],
    data: dict[str, np.ndarray],
    expected: np.ndarray,
) -> None:
    """Check seven shifts directly on the signed rows before forming any Grams."""
    v, w = np.hsplit(rows, 2)
    idx = np.unique(
        np.r_[
            np.linspace(0, len(z) - 1, 5, dtype=int),
            np.argmin(abs(z[:, None].real - data["energy"][0]), axis=0),
        ]
    )

    def expand(c: np.ndarray) -> np.ndarray:
        full = c.copy()
        full[: len(top)] += top @ c[len(top) :]
        return full

    def norm(a: np.ndarray) -> np.ndarray:
        x, y = np.vsplit(a, 2)
        return np.stack(((abs(a) ** 2).sum(0) / 2, ((x.conj() * y).T @ angular).real))

    for i, label in enumerate(VARIANTS):
        j = POLES.index(CORRECTIONS.get(label, label))
        u = expand(modes[j])
        e = data["energy"][j]
        a = data["dipoles"][j, :, None] / (e[:, None] - z[idx])
        c = expand(cases[label][:, idx])
        x = v @ c
        residual = w @ c - z[idx] * x - v[:, :1]
        pole = (w @ u - e * (v @ u)) @ a
        direct = np.stack(
            [norm(item) for item in (x, residual, pole, residual - pole)], axis=1
        )
        np.testing.assert_allclose(
            direct, expected[:, i][:, [0, 1, 3, 4]][:, :, idx], rtol=2e-7, atol=1e-6
        )


def validate(tag: str, model: Path, source: Path, cache: Path, output: Path) -> None:
    """Evaluate every candidate on fresh independent angular pairs."""
    start = perf_counter()
    z, c, transformation, seed, zero = reference(tag)
    n = len(c)
    with np.load(model) as archive:
        data = dict(archive)
    for key, expected in (
        ("tag", tag),
        ("seed", seed),
        ("zero", zero),
        ("base", n),
        ("z", z),
        ("variants", VARIANTS),
    ):
        np.testing.assert_equal(data[key], expected)
    vectors, cases = responses(z, c, data)
    width = vectors.shape[1]
    layer = Fields(tag, source, transformation, weights=data["weights"])
    np.testing.assert_equal(layer.seed, seed)
    np.testing.assert_equal(layer.net.shift, zero)
    np.testing.assert_equal(layer.width, len(vectors) - n)
    modes = [np.pad(data["prior"][:n], ((0, width), (0, 0)))]
    count = modes[0].shape[1]
    for j in range(len(POLES) - 1):
        modes.append(np.eye(n + width)[:, n + j * count : n + (j + 1) * count])
    metrics_by_group, moments, hashes, scales = [], [], [], []
    for i in range(8):
        with np.load(source / f"{i}.npz") as group:
            digest = str(group["digest"])
            np.testing.assert_equal(group["tag"], tag)
            np.testing.assert_equal(group["stream"], 541)
            np.testing.assert_equal(group["seed"], seed)
            np.testing.assert_equal(group["zero"], zero)
            sample_seconds = float(group["seconds"])
        hashes.append(digest)
        np.testing.assert_equal(
            len(set(hashes).union(data["digests"].ravel())),
            len(hashes) + data["digests"].size,
        )
        rows, angular = layer.rows(
            source, cache, 541, i, digest, directions=jnp.asarray(vectors[n:])
        )
        fields = complete(jnp.asarray(rows), jnp.asarray(vectors[:n]))
        products = np.asarray(paired(fields, jnp.asarray(angular)))
        del fields
        values, lines, scale = [], [], []
        for gram in products:
            g = unpack(gram)
            obs, properties = [], []
            for label in VARIANTS:
                j = POLES.index(CORRECTIONS.get(label, label))
                result, p = diagnostics(
                    jnp.asarray(g),
                    jnp.asarray(cases[label]),
                    jnp.asarray(z),
                    jnp.asarray(modes[j]),
                    jnp.asarray(data["energy"][j]),
                    jnp.asarray(data["dipoles"][j]),
                )
                obs.append(np.asarray(result))
                if label in POLES:
                    properties.append(np.asarray(p))
            values.append(np.stack(obs))
            lines.append(np.stack(properties))
            scale.append(g[0].diagonal()[:2])
        np.testing.assert_(
            np.isfinite(values).all() and (values[0][:, [0, 1, 3, 4]] >= 0).all()
        )
        if i == 0:
            verify_rows(
                rows, angular, vectors[:n], z, modes, cases, data, np.asarray(values)
            )
        del rows
        metrics_by_group.append(values)
        moments.append(lines)
        scales.append(scale)
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        z=z,
        seed=seed,
        zero=zero,
        digests=hashes,
        variants=VARIANTS,
        choice=data["choice"],
        metrics=metrics_by_group,
        moments=moments,
        mass=scales,
        count=len(angular),
        sample_seconds=sample_seconds,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for name in ("model", "input", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(args.tag, args.model, args.input, args.cache, args.output)
