# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Cache a compact response and action for training against the full defect."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from match_solve import PENALTY, Model, parent
from scatter_grams import Continuum
from source_complement import responses


def compact(tag: str) -> tuple[Model, np.ndarray, np.ndarray]:
    """Return the previous model, raw field map and amplitudes of the inverse fit."""
    with (
        np.load(DATA / f"{tag}_match.npz") as data,
        np.load(DATA / f"{tag}_complement.npz") as extension,
    ):
        model, fit = dict(data), dict(extension)
    _, _, u, poles = parent(tag)
    z = model["z"]
    energy = model["energy"]
    bg = model["dipole"][:, None] / (energy[:, None] - z)
    amplitudes = model["rotation"].T @ (np.hypot(1, energy)[:, None] * bg)
    trial = np.column_stack((model["directions"], fit["extra"][:, -1]))
    problem = ReducedDefect(fit["grams"], fit["rhs"], model["baseline"])
    cols = np.r_[0 : trial.shape[1] - 1, trial.shape[1]]
    a = problem.solve(z, np.arange(len(z)), cols, PENALTY)
    mapping = np.column_stack((np.eye(len(u), 2), u, model["fields"], trial))
    c = np.vstack((np.zeros((2, len(z))), poles, amplitudes, a))
    np.testing.assert_allclose(mapping @ c, responses(model, fit)[-1], atol=1e-8)
    return model, mapping, c


def cache(tag: str, folder: Path, stream: int, output: Path) -> None:
    """Evaluate the frozen parent on the old test or a fresh validation stream."""
    start = perf_counter()
    model, mapping, c = compact(tag)
    z = model["z"]
    source = folder / "pairs" / tag
    layer = Continuum(tag, source, DATA / f"{tag}_scatter_fit.npz")
    np.testing.assert_equal(layer.seed, model["seed"])
    np.testing.assert_equal(layer.z, z)
    np.testing.assert_equal(layer.zero, model["zero"])
    with np.load(DATA / f"{tag}_complement_test.npz") as old:
        expected = old["digests"]
    paired = stream != 631
    transform = jnp.asarray(mapping)
    output.mkdir(parents=True, exist_ok=True)
    seen = set(model["digests"])
    if paired:
        seen.update(expected)
    hashes = []
    for i in range(8):
        with np.load(source / f"{i}.npz") as group:
            digest = str(group["digest"])
            np.testing.assert_equal(
                digest, hashlib.sha256(group["x"].tobytes()).hexdigest()
            )
            np.testing.assert_(digest not in seen)
            seen.add(digest)
            hashes.append(digest)
        rows, angular = layer.rows(
            source, folder / "fields" / tag, stream, i, digest, paired=paired
        )
        x, weight = layer.layer.coordinates(source, stream, i, paired=paired)
        v, w = (np.asarray(item @ transform) for item in jnp.hsplit(rows, 2))
        if not paired:
            np.testing.assert_equal(digest, expected[i])
            with np.load(source / f"{i}.npz") as d:
                np.testing.assert_equal(x, d["x"][: len(angular)])
        np.savez(
            output / f"{i}.npz",
            x=x,
            weight=weight,
            v=v,
            w=w,
            angular=angular,
            digest=digest,
            tag=tag,
            seed=layer.seed,
            zero=layer.zero,
            stream=stream,
            spins=layer.layer.net.spins,
            atoms=layer.layer.net.atoms,
            charges=layer.layer.net.charges,
        )
        print(tag, i, v.shape, perf_counter() - start, flush=True)
    np.savez(
        output / "parent.npz",
        z=z,
        c=c,
        tag=tag,
        seed=layer.seed,
        stream=stream,
        digests=hashes,
        energy=model["pole_energy"],
        dipole=model["pole_dipole"],
        threshold=model["threshold"],
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stream", type=int, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        cache(args.tag, args.input, args.stream, args.output)
