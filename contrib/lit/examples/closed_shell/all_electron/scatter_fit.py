# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Select a signed ion by independent action error and compare neural readouts."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.exchange import action
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.open_ion import environments
from jaqmc_contrib_lit.sampling import batched
from scipy import linalg


def choose(s: np.ndarray, k: np.ndarray, first: int) -> tuple[list[int], np.ndarray]:
    """Return normalized low-action readouts at several numerical ranks."""
    scale = np.sqrt(k.diagonal() + 0.25 * s.diagonal())
    g = (k + 0.25 * s)[first:, first:] / scale[first:, None] / scale[first:]
    val, rot = linalg.eigh((g + g.T) / 2)
    vectors = []
    ranks = []
    for tol in (1e-8, 1e-10, 1e-12):
        live = val > tol * val[-1]
        b = (rot[:, live] / scale[first:, None]) / np.sqrt(val[live])
        h = b.T @ s[first:, first:] @ b
        ranks.append(len(h))
        q = linalg.eigh((h + h.T) / 2, subset_by_index=(len(h) - 1, len(h) - 1))[1][
            :, 0
        ]
        u = np.pad(b @ q, (first, 0))
        vectors.append(u * np.sign(s[0] @ u) * np.sqrt(s[0, 0] / (u @ s @ u)))
    return ranks, np.column_stack(vectors)


def fit(
    tag: str, folder: Path, trained: Path, output: Path, *, test: Path | None = None
) -> None:
    """Fit on eight groups and select ranks on four or score on eight new groups."""
    start = perf_counter()
    with np.load(trained) as d, np.load(folder / "0.npz") as sample:
        np.testing.assert_equal(d["tag"], tag)
        seed = int(d["seed"])
        zero = float(d["zero"])
        net = CoulombHamiltonian(
            tuple(sample["spins"]),
            jnp.asarray(sample["atoms"]),
            jnp.asarray(sample["charges"]),
            zero,
        )
        params = np.stack((d["initial"], d["trained"]))
        trained_digests = d["digests"]
    features = environments(net)
    batch = jax.jit(
        jax.vmap(lambda x, w: action(net, features, x, w), in_axes=(0, None))
    )
    if test:
        with np.load(test) as archive:
            np.testing.assert_equal(archive["tag"], tag)
            np.testing.assert_equal(archive["params"], params)
            reference = dict(archive)
    histories = []
    digests: list[str] = []
    coeff = []
    ranks = []
    for j, weights in enumerate(params):
        w = jnp.asarray(weights)
        groups = []
        hashes = []
        for i in range(12, 20) if test else range(12):
            with np.load(folder / f"{i}.npz") as data:
                np.testing.assert_equal(data["tag"], tag)
                np.testing.assert_equal(data["index"], i)
                np.testing.assert_equal(
                    data["stream"], 593 if i < 8 else 599 if i < 12 else 601
                )
                np.testing.assert_equal(data["seed"], seed)
                np.testing.assert_equal(data["zero"], zero)
                x = data["x"]
                hashes.append(str(data["digest"]))
                np.testing.assert_equal(
                    hashlib.sha256(x.tobytes()).hexdigest(), hashes[-1]
                )
                v, a = batched(lambda y: batch(y, w), x, 512)
                v = np.column_stack((data["v"], v)) * data["weight"][:, None]
                a = np.column_stack((data["w"], a)) * data["weight"][:, None]
            if i < 8:
                if i == 0:
                    s = np.zeros((v.shape[1], v.shape[1]))
                    k = np.zeros_like(s)
                s += v.T @ v
                k += a.T @ a
                if i == 7:
                    core = np.eye(len(s), 3)
                    pure, p = choose(s, k, 3)
                    aug, b = choose(s, k, 0)
                    c = np.column_stack((core[:, 0], core[:, 0] + core[:, 2], p, b))
                    coeff.append(c)
                    ranks.append([1, 2, *pure, *aug])
                    del s, k
            else:
                if test:
                    c = reference["coeff"][j]
                u = v @ c
                h = a @ c
                groups.append(
                    np.stack(
                        ((u * u).sum(0), (u * h).sum(0), (h * h).sum(0), u[:, 0] @ u)
                    )
                )
            if i in (0, 7, 11, 12, 19):
                print(tag, j, i, perf_counter() - start, flush=True)
        np.testing.assert_equal(digests or hashes, hashes)
        digests = hashes
        histories.append(np.stack(groups))
        g = np.mean(groups, axis=0)
        print(tag, j, "energy", g[1] / g[0], "rms", np.sqrt(g[2] / g[0]), flush=True)
    moments = np.stack(histories, axis=1)
    if test:
        np.testing.assert_equal(len(set(digests).union(reference["digests"])), 20)
        np.savez_compressed(
            output,
            tag=tag,
            seed=seed,
            zero=zero,
            digests=digests,
            moments=moments,
            seconds=perf_counter() - start,
        )
    else:
        np.testing.assert_equal(digests[:4], trained_digests)
        mean = moments.mean(0)
        choice = np.array(
            np.unravel_index(np.argmin(mean[:, 2] / mean[:, 0]), mean[:, 0].shape)
        )
        print(tag, "choice", choice, flush=True)
        np.savez_compressed(
            output,
            tag=tag,
            seed=seed,
            zero=zero,
            digests=digests,
            moments=moments,
            coeff=coeff,
            params=params,
            ranks=ranks,
            choice=choice,
            seconds=perf_counter() - start,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--test", type=Path)
    for arg in ("input", "trained", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        fit(args.tag, args.input, args.trained, args.output, test=args.test)
