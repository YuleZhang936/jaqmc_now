# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recompute signed response moments with the frozen correction networks."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.dipole_symmetry import angular_moments
from jaqmc_contrib_lit.mode_network import environments, hidden_layer, products

RADII = np.array([10.0, 40.0, 150.0])


def neural_field(
    training: Path, sample: np.lib.npyio.NpzFile
) -> Callable[
    [jax.Array, jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]
]:
    """Return a batched evaluator for all saved snapshots and final hidden units."""
    with np.load(training) as network:
        np.testing.assert_equal(network["tag"], sample["tag"])
        np.testing.assert_equal(network["seed"], sample["seed"])
        w, b, u, c, readout = (
            jnp.asarray(network[f"param{i}"], dtype=jnp.float64) for i in range(5)
        )
        params = (w, b, u, c, readout)
        atoms = jnp.asarray(sample["atoms"])
        charges = jnp.asarray(sample["charges"])
        up = int(sample["spins"][0])

    @jax.jit
    def compute(
        x: jax.Array, v: jax.Array, w: jax.Array, g: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        feature = jax.vmap(lambda y: environments(y, atoms, charges, up))(x)
        layer = jax.vmap(hidden_layer, in_axes=(0, None))(params, feature)
        u, h = jax.vmap(products, in_axes=(0, None, None, None))(layer, v, w, g)
        readout = params[-1].reshape(len(layer), layer.shape[-1], v.shape[-1], -1)

        def join(block: jax.Array) -> jax.Array:
            delta = 0.01 * jnp.einsum("sbih,shij->bsj", block, readout)
            return jnp.column_stack(
                (delta.reshape(len(v), -1), block[-1].reshape(len(v), -1))
            )

        return join(u), join(h)

    return compute


def measure(folder: Path, training: Path, output: Path, *, pairs: bool = False) -> None:
    """Combine nonlinear snapshots and last-layer products on held-out rows."""
    start = perf_counter()
    with np.load(folder / "0.npz") as sample:
        tag, seed = str(sample["tag"]), int(sample["seed"])
        zero = float(sample["zero"])
        n = sample["v"].shape[1]
        compute = neural_field(training, sample)
        center = np.average(sample["atoms"], axis=0, weights=sample["charges"])
    output.mkdir(parents=True, exist_ok=True)
    for i in range(8 if pairs else 12):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["seed"], seed)
            np.testing.assert_equal(d["zero"], zero)
            np.testing.assert_equal(d["index"], i)
            np.testing.assert_equal(
                d["stream"], 467 if pairs else (443 if i < 4 else 449)
            )
            if pairs:
                angular = d["angular"]
            x, v, w, g = d["x"], d["v"], d["w"], d["grad"]
            digest = str(d["digest"])
            time = float(d["seconds"])
        np.testing.assert_equal(hashlib.sha256(x.tobytes()).hexdigest(), digest)
        if not pairs:
            np.testing.assert_allclose(v[:, 0] @ v[:, 0], 1, atol=1e-12)
        blocks = []
        anchors = [0, 2, 3]
        for j in range(0, len(x), 1024):
            sl = slice(j, j + 1024)
            u, h = compute(
                jnp.asarray(x[sl]),
                jnp.asarray(v[sl][:, anchors]),
                jnp.asarray(w[sl][:, anchors]),
                jnp.asarray(g[sl][:, :, anchors]),
            )
            blocks.append(np.column_stack((v[sl], u, w[sl], h)))
        y = np.concatenate(blocks)
        m = y.shape[1] // 2
        if pairs:
            radius = np.linalg.norm(x - center, axis=2).max(1).reshape(2, -1)
            np.testing.assert_allclose(radius[0], radius[1], rtol=1e-12)
            moments = angular_moments(y, radius[0], angular, RADII)
        else:
            gram = y.T @ y
            moments = np.stack((gram[:m, :m], gram[:m, m:], gram[m:, m:]))
        np.savez(
            output / f"{i}.npz",
            tag=tag,
            seed=seed,
            index=i,
            digest=digest,
            zero=zero,
            base=n,
            radii=RADII if pairs else np.array([]),
            moments=moments,
            field_seconds=time,
            seconds=perf_counter() - start,
        )
        print(tag, i, m, perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", action="store_true")
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.input, args.training, args.output, pairs=args.pairs)
