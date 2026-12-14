# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Resolve each resonant pole's contribution to the complete equation defect."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.dipole_symmetry import angular_moments
from partition_fields import previous
from partition_solve import channels, load


def measure(tag: str, test: Path, cache: Path, model: Path, output: Path) -> None:
    """Measure overlaps of the complete residual with the explicit pole defects."""
    start = perf_counter()
    z, c, _, _, seed, _ = previous(tag)
    with np.load(model) as d, np.load(DATA / f"{tag}_modes.npz") as poles:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["z"], z)
        hashes = d["digests"]
        energy = poles["snapshots_energies"]
        vectors = poles["snapshots_vectors"]
        dipole = poles["snapshots_dipoles"]
        projected = d["history"][:, -1, 1, 0].mean(0)
        at = np.array(
            [
                np.argmax(np.where(abs(z.real - e) <= 0.009, projected, -np.inf))
                for e in energy
            ]
        )
        ref = d["history"][:, [0, -1]][:, :, :, 1][..., at]
        cols = (
            np.concatenate([np.flatnonzero(d["labels"] == j) for j in d["chosen"]])
            if len(d["chosen"])
            else np.empty(0, int)
        )
        delta = d["directions"][:, cols] @ d["amplitudes"][:, at]
        coeff = jnp.asarray(np.column_stack((delta.real, delta.imag)))
    with np.load(DATA / f"{tag}.npz") as parent, np.load(test / "0.npz") as sample:
        _, widths, fields = channels(
            len(sample["atoms"]) > 1, float(parent["ion_radius"])
        )
        np.testing.assert_equal(widths.sum(), len(delta))

    @jax.jit
    def correction(
        r: jax.Array, q: jax.Array, b: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        v, w = fields(r, q, b)
        return v @ coeff, w @ coeff

    z = z[at]
    c = c[:, at]
    grams = np.empty((8, 2, 2, 2, 3, 3))
    for i, digest in enumerate(hashes):
        r, q, b, v, w, angular = load(test, cache, 521, i, digest)
        mode = vectors[: v.shape[1]]
        np.testing.assert_equal(vectors[len(mode) :], 0)
        pole = w @ mode - energy * (v @ mode)
        prior = w @ c - z * (v @ c) - v[:, :1]
        blocks = []
        for j in range(0, len(r), 2048):
            sl = slice(j, j + 2048)
            a, t = correction(
                jnp.asarray(r[sl]), jnp.asarray(q[sl]), jnp.asarray(b[sl])
            )
            dx, dy = np.hsplit(np.asarray(a), 2)
            hx, hy = np.hsplit(np.asarray(t), 2)
            blocks.append(hx + 1j * hy - z * (dx + 1j * dy))
        for h, residual in enumerate((prior, prior + np.vstack(blocks))):
            rows = np.stack((residual.real, residual.imag, pole), axis=2).reshape(
                len(v), 6
            )
            # The two diagonal Gram blocks are the separate line diagnostics.
            parts = angular_moments(rows, np.zeros(len(angular)), angular, np.empty(0))
            grams[i, h] = parts[:, 0][:, [0, 2]]
    np.testing.assert_allclose(
        grams[..., 0, 0] + grams[..., 1, 1], ref, rtol=2e-6, atol=1e-5
    )
    print(tag, at, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        digests=hashes,
        indices=at,
        energy=energy,
        dipole=dipole,
        grams=grams,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for name in ("test", "cache", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.test, args.cache, args.model, args.output)
