# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure full-space actions with a learned ion and open radial channels."""

import argparse
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import embed
from jaqmc_contrib_lit.radial_channels import channel_waves
from partition_solve import accumulate, load, unpack
from resonant_grams import Fields, reference
from resonant_solve import VARIANTS, responses


def frozen(
    tag: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Return parent shifts, amplitudes, both transformations, seed and zero."""
    z, c, transform, seed, zero = reference(tag)
    with np.load(DATA / f"{tag}_resonant.npz") as d:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["z"], z)
        vectors, cases = responses(z, c, dict(d))
        solution = cases[VARIANTS[int(d["choice"])]]
    n = len(c)
    extra = solution[n:]
    keep = np.any(extra != 0, axis=1)
    projected = np.vstack((solution[:n] + vectors[:n] @ extra, extra[keep]))
    return z, projected, transform, vectors[n:, keep], seed, zero


class Continuum:
    """Evaluate the new ionic increment on top of the selected neural solution."""

    def __init__(
        self,
        tag: str,
        source: Path,
        profile: Path,
        projection: np.ndarray | None = None,
    ):
        z, c, transform, extra, seed, zero = frozen(tag)
        self.z, self.c, self.seed, self.zero = z, c, seed, zero
        with (
            np.load(DATA / f"{tag}_resonant.npz") as parent,
            np.load(DATA / f"{tag}.npz") as old,
        ):
            layer = Fields(tag, source, transform, weights=parent["weights"])
            radius = float(old["ion_radius"])
            ion_zero = float(old["ion_energy"])
        np.testing.assert_equal(layer.seed, seed)
        np.testing.assert_equal(layer.net.shift, zero)
        self.layer = layer
        net = layer.net
        h = CoulombHamiltonian(
            (net.spins[0], net.spins[1] - 1), net.atoms, net.charges, ion_zero
        )
        with np.load(profile) as fit:
            np.testing.assert_equal(fit["seed"], seed)
            np.testing.assert_equal(fit["tag"], tag)
            np.testing.assert_equal(fit["zero"], ion_zero)
            j, k = fit["choice"]
            self.choice = fit["choice"]
            coeff = fit["coeff"][j, :, k]
            params = fit["params"][j]
        # Older ionic readouts and their actions have already been evaluated
        # on each spectator configuration. Only the independent units are new.
        readout = embed(h, jnp.asarray(params), jnp.asarray(coeff[3:]), zero)
        previous = jnp.asarray(coeff[:3])
        grid = ((0.0, 62.0, 24), (8.0, 1.55 * radius, 128))
        maximum = 1 if len(net.atoms) == 1 else 3
        angular = 1 if maximum == 1 else maximum + 1
        self.widths = np.array(
            [count * angular for _, _, count in grid for _ in range(3)]
        )
        self.names = [
            f"{i}_{name}"
            for i in range(len(grid))
            for name in ("old", "change", "open")
        ]
        if projection is not None:
            np.testing.assert_equal(len(projection), self.widths.sum())
        directions = None if projection is None else jnp.asarray(projection)
        neural = jnp.asarray(extra)

        def trial(
            x: jax.Array, r: jax.Array, q: jax.Array, b: jax.Array, weight: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            u, a = readout(x)
            updated = q[:, :3] @ previous + weight * u
            acted = b[:, :3] @ previous + weight * a
            v = jnp.column_stack((q[:, 1], updated - q[:, 0], updated))
            w = jnp.column_stack((b[:, 1], acted - b[:, 0], acted))
            blocks = [
                channel_waves(
                    r,
                    v,
                    w,
                    jnp.arange(1, count + 1) * jnp.pi / cutoff,
                    gate=gate,
                    cutoff=cutoff,
                    maximum=maximum,
                    scalars=3,
                )
                for gate, cutoff, count in grid
            ]
            return jnp.concatenate(
                [item[0].ravel() for item in blocks]
            ), jnp.concatenate([item[1].ravel() for item in blocks])

        @jax.jit
        def evaluate(
            x: jax.Array,
            r: jax.Array,
            q: jax.Array,
            b: jax.Array,
            weight: jax.Array,
            v: jax.Array,
            w: jax.Array,
        ) -> jax.Array:
            u, a = layer.compact(r, q, b)
            e, hx = layer.fields(x)
            delta, image = jax.vmap(trial)(x, r, q, b, weight)
            if directions is not None:
                delta, image = delta @ directions, image @ directions
            return jnp.column_stack(
                (
                    v,
                    u,
                    (e @ neural) * weight[:, None],
                    delta,
                    w,
                    a,
                    (hx @ neural) * weight[:, None],
                    image,
                )
            )

        self.evaluate: Callable[..., jax.Array] = evaluate

    def rows(
        self,
        source: Path,
        cache: Path,
        stream: int,
        i: int,
        digest: str,
        *,
        paired: bool,
    ) -> tuple[jax.Array, np.ndarray]:
        """Return weighted rows on original configurations or angular pairs."""
        r, q, b, v, w, angular = load(source, cache, stream, i, digest)
        x, weight = self.layer.coordinates(source, stream, i, paired=paired)
        pieces = []
        for start in range(0, len(x), 1024):
            sl = slice(start, start + 1024)
            pieces.append(
                self.evaluate(*(jnp.asarray(a[sl]) for a in (x, r, q, b, weight, v, w)))
            )
        return jnp.concatenate(pieces, axis=0), angular


def measure(
    tag: str,
    train: Path,
    tune: Path,
    train_cache: Path,
    tune_cache: Path,
    profile: Path,
    output: Path,
) -> None:
    """Measure two training and two tuning pools, reserving new pairs for testing."""
    start = perf_counter()
    layer = Continuum(tag, train, profile)
    with (
        np.load(DATA / f"{tag}_resonant_test.npz") as prior,
        np.load(DATA / f"{tag}_resonant.npz") as parent,
    ):
        pools = (
            (541, train, train_cache, prior["digests"]),
            (521, tune, tune_cache, parent["digests"][1]),
        )
    n = len(layer.c) + int(layer.widths.sum())
    output.mkdir(exist_ok=True, parents=True)
    print(tag, n, layer.widths, flush=True)
    for stream, folder, cache, hashes in pools:
        for pool in range(2):
            total = jnp.zeros((2 * n, 2 * n), dtype=jnp.float64)
            for i in range(4 * pool, 4 * (pool + 1)):
                rows, _ = layer.rows(folder, cache, stream, i, hashes[i], paired=False)
                np.testing.assert_equal(rows.shape[1], 2 * n)
                for j in range(0, len(rows), 4096):
                    total = accumulate(total, rows[j : j + 4096])
                total.block_until_ready()
                del rows
                print(tag, stream, i, perf_counter() - start, flush=True)
            moments = unpack(np.asarray(total) / 4)
            np.testing.assert_(np.isfinite(moments).all())
            np.savez(
                output / f"{stream}_{pool}.npz",
                tag=tag,
                seed=layer.seed,
                zero=layer.zero,
                z=layer.z,
                base=len(layer.c),
                choice=layer.choice,
                digests=hashes[4 * pool : 4 * (pool + 1)],
                moments=moments,
                widths=layer.widths,
                names=layer.names,
                seconds=perf_counter() - start,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for arg in ("train", "tune", "train-cache", "tune-cache", "profile", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(
            args.tag,
            args.train,
            args.tune,
            args.train_cache,
            args.tune_cache,
            args.profile,
            args.output,
        )
