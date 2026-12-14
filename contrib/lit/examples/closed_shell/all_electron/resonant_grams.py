# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure signed exchange tangents together with the previous driven response."""

import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.exchange import action, environments, initialize
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.network import CoulombHamiltonian
from partition_fields import previous
from partition_solve import channels, load, unpack


def reference(tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Return shifts, amplitudes, outgoing transformation, seed and energy zero."""
    z, c, _, _, seed, zero = previous(tag)
    with np.load(DATA / f"{tag}_partition.npz") as d:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["z"], z)
        labels = d["labels"]
        cols = np.concatenate([np.flatnonzero(labels == j) for j in d["chosen"]])
        return z, np.vstack((c, d["amplitudes"])), d["directions"][:, cols], seed, zero


class Fields:
    """Shared evaluator for the selected outgoing columns and new exchange layer."""

    def __init__(
        self,
        tag: str,
        source: Path,
        transformation: np.ndarray,
        *,
        weights: np.ndarray | None = None,
    ):
        with np.load(source / "0.npz") as d, np.load(DATA / f"{tag}.npz") as old:
            self.seed = int(d["seed"])
            self.center = np.average(d["atoms"], axis=0, weights=d["charges"])
            self.net = CoulombHamiltonian(
                tuple(d["spins"]),
                jnp.asarray(d["atoms"]),
                jnp.asarray(d["charges"]),
                float(d["zero"]),
            )
            self.branches = int(old["ion_branches"])
            molecular = len(d["atoms"]) > 1
            _, _, radial = channels(molecular, float(old["ion_radius"]))
            if weights is None:
                weights = initialize(
                    d["charges"], self.seed + 559, 20 if molecular else 56
                )
        self.weights = weights
        params = jnp.asarray(weights)
        outgoing = jnp.asarray(transformation)
        features = environments(self.net, 2)
        self.angular = 2 if molecular else 1
        self.width = (
            self.angular
            * weights.shape[1]
            * (1 + weights.shape[0] + 4 * len(self.net.atoms) + 6)
        )
        self.fields = jax.jit(jax.vmap(lambda y: action(self.net, features, y, params)))

        @jax.jit
        def compact(
            x: jax.Array, q: jax.Array, b: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            a, h = radial(x, q, b)
            return a @ outgoing, h @ outgoing

        self.compact: Callable[
            [jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]
        ] = compact

    def coordinates(
        self, source: Path, stream: int, i: int, *, paired: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the archived sample with the original integration weights."""
        with np.load(source / f"{i}.npz") as group:
            coordinates = group["x"]
            count = len(group["angular"])
            np.testing.assert_equal(group["seed"], self.seed)
        rng = np.random.default_rng(
            np.random.SeedSequence(self.seed, spawn_key=(stream, i))
        )
        x, logq = molecular_sobol(
            self.net,
            rng,
            count,
            branches=self.branches,
            paired=True,
            contacts=True,
            spectator_mix=0.5 / max(self.net.ne - 2, 1),
        )
        # Sampling and integration libraries can differ by a few ulps.
        np.testing.assert_allclose(x, coordinates[:count], rtol=1e-12, atol=1e-12)
        weights = np.exp(-0.5 * logq) / np.sqrt(count)
        if paired:
            return coordinates, np.tile(weights, 2)
        return coordinates[:count], weights

    def rows(
        self,
        source: Path,
        cache: Path,
        stream: int,
        i: int,
        digest: str,
        *,
        directions: jax.Array | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return weighted field and action blocks and angular weights.

        Training uses the original member of each pair. When a reduced
        projection is supplied for validation, evaluate both members.
        """
        x, weights = self.coordinates(source, stream, i, paired=directions is not None)
        r, q, b, v, w, angular = load(source, cache, stream, i, digest)
        blocks = []
        for j in range(0, len(x), 1024):
            sl = slice(j, j + 1024)
            u, a = self.compact(
                jnp.asarray(r[sl]), jnp.asarray(q[sl]), jnp.asarray(b[sl])
            )
            e, h = self.fields(jnp.asarray(x[sl]))
            if directions is not None:
                e, h = e @ directions, h @ directions
            factor = weights[sl, None]
            blocks.append(
                np.column_stack(
                    (v[sl], u, np.asarray(e) * factor, w[sl], a, np.asarray(h) * factor)
                )
            )
        return np.vstack(blocks), angular


def measure(tag: str, train: Path, tune: Path, cache: Path, output: Path) -> None:
    """Accumulate independent fitting and selection moments using the prior caches."""
    start = perf_counter()
    z, c, transformation, seed, zero = reference(tag)
    with np.load(DATA / f"{tag}_partition.npz") as d:
        pools = [(467, train, d["dev"]), (521, tune, d["digests"])]
    layer = Fields(tag, train, transformation)
    np.testing.assert_equal(layer.seed, seed)
    np.testing.assert_equal(layer.net.shift, zero)
    print(tag, len(c), layer.width, flush=True)
    output.mkdir(exist_ok=True, parents=True)
    for stream, folder, hashes in pools:
        total = None
        for i, digest in enumerate(hashes):
            rows, _ = layer.rows(folder, cache, stream, i, digest)
            np.testing.assert_equal(rows.shape[1], 2 * (len(c) + layer.width))
            gram = rows.T @ rows
            del rows
            if total is None:
                total = gram
            else:
                total += gram
            print(tag, stream, i, perf_counter() - start, flush=True)
        assert total is not None
        moments = unpack(total / len(hashes))
        np.testing.assert_(np.isfinite(moments).all())
        np.savez(
            output / f"{stream}.npz",
            tag=tag,
            z=z,
            seed=seed,
            zero=zero,
            digests=hashes,
            weights=layer.weights,
            base=len(c),
            moments=moments,
            seconds=perf_counter() - start,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for option in ("train", "tune", "cache", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.train, args.tune, args.cache, args.output)
