# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Learn signed pair functions from isolated subthreshold residues."""

import argparse
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from balance_fields import field_rows, start_point
from bound_response import below, constrained
from drive_solve import low_model
from jaqmc_contrib_lit.driven_layer import train
from jaqmc_contrib_lit.exchange import initialize
from jaqmc_contrib_lit.network import CoulombHamiltonian
from jaqmc_contrib_lit.orbital import Ritz
from jaqmc_contrib_lit.pole_response import extract_modes
from tail_fields import Model

PENALTY = 0.5
TRAIN = 727
FIT = 701
TEST = 761


def inputs(tag: str, folder: Path, stream: int) -> tuple[Model, np.ndarray, Ritz, Ritz]:
    """Return the constrained solution and resolvable poles on its grid."""
    base, c, trial = start_point(tag, folder, stream)
    with np.load(DATA / f"{tag}_balance.npz") as d:
        for key in ("tag", "seed", "z", "threshold", "energy"):
            np.testing.assert_equal(d[key], base[key])
        model = below(dict(d))
        history = np.r_[d["digests"], d["selection_digests"]]
        if stream == 673:
            np.testing.assert_equal(base["digests"], d["digests"])
        elif stream == FIT:
            np.testing.assert_equal(base["digests"], d["selection_digests"])
        else:
            np.testing.assert_equal(len(set(np.r_[history, base["digests"]])), 24)
        base.update(
            degree=d["degree"],
            directions=model["directions"],
            trial=trial,
            z=model["z"],
        )
    c = np.vstack((c[:, : len(base["z"])], constrained(model)[-1]))
    parent = low_model(tag, len(c))
    indices, extracted = extract_modes(parent, c, base["z"])
    base["indices"] = indices
    original = Ritz(extracted.energy, parent.vectors[:, indices], extracted.dipoles)
    return base, c, original, extracted


def system(folder: Path) -> CoulombHamiltonian:
    """Return the Hamiltonian used in the cached parent fields."""
    with np.load(folder / "0.npz") as d:
        return CoulombHamiltonian(
            tuple(d["spins"]),
            jnp.asarray(d["atoms"]),
            jnp.asarray(d["charges"]),
            float(d["zero"]),
        )


def groups(
    tag: str, folder: Path, cache: Path, base: Model
) -> Iterator[tuple[jax.Array, jax.Array, np.ndarray]]:
    """Return retained joint columns on each group of paired coordinates."""
    return field_rows(
        tag, folder, cache, base, base["trial"], int(base["degree"]), base["directions"]
    )


def optimize(
    folder: Path, base: Model, poles: Ritz, defects: np.ndarray, output: Path
) -> None:
    """Importance sample real pole defects and optimize one common nonlinear layer."""
    start = perf_counter()
    net = system(folder)
    seed = int(base["seed"])
    x, weights = [], []
    for i, digest in enumerate(base["digests"]):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(digest, d["digest"])
            x.append(d["x"])
            weights.append(d["weight"])
    square = defects**2
    density = (square / square.sum(0)).mean(1)
    prob = (density + 1 / len(density)) / 2
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(769,)))
    idx = rng.choice(len(prob), size=16384, p=prob)
    adjust = 1 / np.sqrt(len(idx) * prob[idx])
    units = initialize(np.asarray(net.charges), seed + 773, 24)
    initial = np.pad(units, ((0, 4 * len(net.atoms) + 6), (0, 0)))
    trained, history = train(
        net,
        2,
        initial,
        np.concatenate(x)[idx],
        np.concatenate(weights)[idx] * adjust,
        defects[idx] * adjust[:, None],
        poles.energy,
        np.ones_like(poles.energy),
        penalty=PENALTY,
        steps=240,
    )
    np.testing.assert_(np.isfinite(history).all() and history[-1] < history[0])
    print(
        base["tag"], len(history), history[[0, -1]], perf_counter() - start, flush=True
    )
    np.savez_compressed(
        output,
        tag=base["tag"],
        seed=seed,
        digests=base["digests"],
        indices=base["indices"],
        energy=poles.energy,
        initial=initial,
        trained=trained,
        history=history,
        idx=idx,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    for key in ("folder", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        base, response, original, poles = inputs(args.tag, args.folder, TRAIN)
        defects = []
        for rows, angular, far in groups(args.tag, args.folder, args.cache, base):
            v, w = jnp.hsplit(rows, 2)
            defects.append(
                np.asarray(w @ poles.vectors - (v @ poles.vectors) * poles.energy)
            )
        optimize(args.folder, base, poles, np.vstack(defects), args.output)
