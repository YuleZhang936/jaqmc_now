# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the ionic change and outer radial motion with their full Coulomb actions."""

import argparse
from collections.abc import Callable, Iterator
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from drive_grams import evaluator
from drive_solve import realize
from jaqmc_contrib_lit.ionic import removal_order
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.radial_channels import channel_waves, removal_potential
from partition_solve import unpack
from tail_ion import fields

type Batch = Callable[..., tuple[jax.Array, jax.Array]]
type Model = dict[str, np.ndarray]


def parent(tag: str, folder: Path) -> tuple[Model, np.ndarray]:
    """Return the direct trained response with independent readout coefficients."""
    with (
        np.load(folder / "parent.npz") as cache,
        np.load(DATA / f"{tag}_drive.npz") as arch,
        np.load(DATA / f"{tag}_drive_read.npz") as alt,
        np.load(DATA / f"{tag}_drive_test.npz") as prior,
    ):
        for key in ("seed", "tag", "z", "energy", "threshold"):
            np.testing.assert_equal(arch[key], cache[key])
        np.testing.assert_equal(arch["tag"], tag)
        if cache["stream"] == 673:
            np.testing.assert_equal(cache["digests"], prior["digests"])
        else:
            np.testing.assert_equal(cache["stream"], 701)
            past = np.r_[arch["digests"], alt["readout_digests"], prior["digests"]]
            np.testing.assert_equal(len(set(np.r_[past, cache["digests"]])), 32)
        z = cache["z"]
        solutions, _ = realize(tag, cache["c"], z, alt["trained_grams"])
        return dict(cache), solutions[1]


def channels(tag: str, folder: Path, source: Path) -> tuple[Batch, np.ndarray]:
    """Return products with the original ion and its signed, aligned increment."""
    with (
        np.load(DATA / f"{tag}.npz") as data,
        np.load(DATA / f"{tag}_scatter_fit.npz") as old,
        np.load(source / f"{tag}_tail_ion.npz") as new,
        np.load(source / f"{tag}_tail_align.npz") as align,
        np.load(folder / "0.npz") as row,
    ):
        for key in ("seed", "tag"):
            for f in (old, new, align):
                np.testing.assert_equal(f[key], row[key])
        np.testing.assert_equal(new["choice"], align["choice"])
        np.testing.assert_equal(new["zero"], old["zero"])
        up, down = row["spins"]
        h = CoulombHamiltonian(
            (up, down - 1),
            jnp.asarray(row["atoms"]),
            jnp.asarray(row["charges"]),
            float(old["zero"]),
        )
        zero = float(row["zero"])
        radius = float(data["ion_radius"])
        j, k = old["choice"]
        old_c = old["coeff"][j, :, k]
        core = jnp.asarray(old_c[:3])
        np.testing.assert_equal(old["params"][j], new["params"])
        evaluate = fields(h, new["params"], int(new["degree"]))
        c = new["coeff"][:, int(new["choice"])] * align["scale"]
        matrix = jnp.asarray(
            np.column_stack((np.pad(old_c[3:], (0, len(c) - len(old_c) + 3)), c))
        )
    rows, sign = removal_order(up)
    center = jnp.average(h.atoms, axis=0, weights=h.charges)
    windows = [(0.0, 62.0, 24), (8.0, 1.55 * radius, 144)]
    maximum = 1 if len(h.atoms) == 1 else 3
    angular = 1 if maximum == 1 else maximum + 1
    labels = np.concatenate([np.repeat([0, 1], n * angular) for _, _, n in windows])

    def ionic(y: jax.Array) -> tuple[jax.Array, jax.Array]:
        v, w = evaluate(y)
        return v @ matrix, w @ matrix

    def radial(
        x: jax.Array, q: jax.Array, b: jax.Array, weight: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        rest = x[rows]
        v, w = jax.vmap(ionic)(rest)
        potential = removal_potential(h, x, rest, zero)
        w = (w + potential[:, None] * v) * (sign * weight)[:, None]
        v = v * (sign * weight)[:, None]
        # q and b are already signed and importance weighted.
        old_v = v[:, 0] + q[:, :3] @ core
        old_w = w[:, 0] + b[:, :3] @ core
        dv = jnp.column_stack((old_v, v[:, 1] - old_v))
        dw = jnp.column_stack((old_w, w[:, 1] - old_w))
        parts = [
            channel_waves(
                x - center,
                dv,
                dw,
                jnp.arange(1, n + 1) * jnp.pi / cutoff,
                gate=gate,
                cutoff=cutoff,
                maximum=maximum,
                scalars=2,
            )
            for gate, cutoff, n in windows
        ]
        return (
            jnp.concatenate([a.ravel() for a, _ in parts]),
            jnp.concatenate([a.ravel() for _, a in parts]),
        )

    return jax.jit(jax.vmap(radial)), labels


def blocks(
    tag: str,
    folder: Path,
    cache: Path,
    base: Model,
    batch: Batch,
    projection: np.ndarray | None = None,
) -> Iterator[tuple[jax.Array, jax.Array, np.ndarray]]:
    """Yield weighted neutral fields and full actions on paired configurations."""
    with np.load(DATA / f"{tag}_drive.npz") as d:
        extra = evaluator(folder, d["trained_weights"])
        rotation = jnp.asarray(d["trained_directions"])
    trial = jnp.asarray(projection) if projection is not None else None
    stream = int(base["stream"])
    for i, digest in enumerate(base["digests"]):
        with (
            np.load(folder / f"{i}.npz") as data,
            np.load(cache / f"{stream}_{i}.npz") as ionic,
        ):
            np.testing.assert_equal(data["digest"], digest)
            np.testing.assert_equal(ionic["digest"], digest)
            np.testing.assert_equal(data["stream"], stream)
            x = data["x"]
            center = np.average(data["atoms"], axis=0, weights=data["charges"])
            far = np.linalg.norm(x - center, axis=2).max(1)
            angular = jnp.asarray(data["angular"])
            first, second = np.split(far, 2)
            np.testing.assert_allclose(first, second, rtol=1e-12)
            q, b, weight = ionic["q"], ionic["b"], data["weight"]
            v, w = data["v"], data["w"]
        pieces = []
        for j in range(0, len(x), 512):
            sl = slice(j, j + 512)
            y = jnp.asarray(x[sl])
            u, a = extra(y)
            scale = jnp.asarray(weight[sl, None])
            p, h = batch(y, jnp.asarray(q[sl]), jnp.asarray(b[sl]), scale[:, 0])
            if trial is not None:
                p, h = p @ trial, h @ trial
            pieces.append(
                jnp.column_stack(
                    (v[sl], scale * (u @ rotation), p, w[sl], scale * (a @ rotation), h)
                )
            )
        yield jnp.vstack(pieces), angular, far


def integrate(tag: str, folder: Path, cache: Path, source: Path, output: Path) -> None:
    """Measure full training matrices on the former paired validation sample."""
    start = perf_counter()
    base, c = parent(tag, folder)
    np.testing.assert_equal(base["stream"], 673)
    batch, labels = channels(tag, folder, source)
    gram = None
    for i, (rows, _, _) in enumerate(blocks(tag, folder, cache, base, batch)):
        product = rows.T @ rows / 2
        gram = product if gram is None else gram + product
        gram.block_until_ready()
        print(tag, i, rows.shape, perf_counter() - start, flush=True)
    assert gram is not None
    g = unpack(np.asarray(gram))
    g /= g[0, 1, 1]
    np.testing.assert_equal(len(g[0]), len(c) + len(labels))
    np.testing.assert_(np.isfinite(g).all())
    np.savez(
        output,
        tag=tag,
        seed=base["seed"],
        z=base["z"],
        digests=base["digests"],
        grams=g,
        c=c,
        labels=labels,
        threshold=base["threshold"],
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "source", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    with jax.enable_x64():
        integrate(args.tag, args.folder, args.cache, args.source, args.output)
