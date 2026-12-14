# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the source-complement alternatives on the previous paired test."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from match_validate import direct_check, evaluate
from partition_solve import paired
from scatter_grams import Continuum
from source_complement import METHODS, responses


def validate(tag: str, folder: Path, fitted: Path, output: Path) -> None:
    """Repeat the full measurement and retain the original parent as a control."""
    start = perf_counter()
    with (
        np.load(DATA / f"{tag}_match.npz") as model,
        np.load(DATA / f"{tag}_match_test.npz") as prior,
        np.load(fitted) as fit,
    ):
        coeff = responses(dict(model), dict(fit))
        source = folder / "pairs" / tag
        cache = folder / "fields" / tag
        layer = Continuum(tag, source, DATA / f"{tag}_scatter_fit.npz")
        np.testing.assert_equal(model["z"], layer.z)
        np.testing.assert_equal(model["seed"], layer.seed)
        np.testing.assert_equal(model["ion"], layer.choice)
        np.testing.assert_equal(model["zero"], layer.zero)
        digests = prior["digests"]
        reference = prior["history"][:, :, -1]
        ref_cross = prior["closure"][:, -1]
        g = jnp.asarray(fit["extra"][:, 0])
    z = jnp.asarray(layer.z)
    vectors = list(map(jnp.asarray, coeff))
    groups = []
    cross = []
    moments = []
    for i, digest in enumerate(digests):
        rows, angular = layer.rows(source, cache, 631, i, digest, paired=True)
        weights = jnp.asarray(angular)
        grams = paired(rows, weights)
        values, errors = zip(
            *(evaluate(product, c, z) for product in grams for c in vectors),
            strict=True,
        )
        obs = np.stack(values).reshape(2, len(METHODS), 4, -1)
        closure = np.stack(errors[len(METHODS) :])
        np.testing.assert_allclose(obs[:, 0], reference[i], rtol=1e-6, atol=2e-6)
        np.testing.assert_allclose(closure[0], ref_cross[i], rtol=1e-6, atol=2e-6)
        if i == 0:
            direct_check(rows, weights, vectors, z, obs)
        v, w = jnp.hsplit(rows, 2)
        compact = jnp.column_stack((v @ g, w @ g, v[:, 0]))
        moments.append(np.asarray(paired(compact, weights)))
        groups.append(obs[:, 1:])
        cross.append(closure[1:])
        print(tag, i, perf_counter() - start, flush=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=layer.seed,
        z=layer.z,
        digests=digests,
        methods=METHODS,
        history=groups,
        closure=cross,
        moments=moments,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        validate(args.tag, args.input, args.fit, args.output)
