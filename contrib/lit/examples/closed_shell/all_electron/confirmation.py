# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Remeasure frozen dipole and local response predictions on unseen scrambles."""

import argparse
import hashlib
from pathlib import Path

import jax
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.divergence import divergences
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.product_response import action_with_gradients
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore
from symmetry import solution


def measure(tag: str, source: Path, checkpoint: Path, output: Path) -> None:
    """Keep the energy zero, wavefunctions, estimator and both grid peaks fixed."""
    parent = restore(tag, True)
    net = parent.net
    fields, seed, zero, z = solution(parent, tag, source, checkpoint, controlled=True)
    batch = jax.jit(jax.vmap(lambda x: action_with_gradients(net, fields, x, 3)))
    with (
        np.load(source / f"{tag}_divergence.npz") as cv,
        np.load(source / f"{tag}_dipole_local.npz") as local,
    ):
        np.testing.assert_equal(local["digests"], cv["digests"])
        np.testing.assert_equal(local["seed"], cv["seed"])
        weights = cv["coefficients"]
        digests = set(local["digests"])
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(379,)))
    grams = []
    integrals = []
    worst = []
    digest = hashlib.sha256()
    count = 131072
    for i in range(16):
        x, logq = molecular_sobol(
            net,
            rng,
            count,
            branches=4,
            paired=True,
            contacts=True,
            spectator_mix=0.2 / max(1, net.ne - 2),
        )
        digest.update(x.tobytes())
        np.testing.assert_(digest.hexdigest() not in digests)
        v, h, g = batched(batch, x, 512)
        scale = np.exp(-logq[:, None] * 0.5) / np.sqrt(count)
        v *= scale
        h = h * scale + (net.shift - zero) * v
        g *= scale[:, :, None]
        block = np.column_stack((v, h))
        grams.append(block.T @ block)
        estimates = []
        for start in range(0, len(x), 4096):
            sl = slice(start, start + 4096)
            feature = divergences(
                x[sl],
                np.asarray(net.atoms),
                np.asarray(net.charges),
                v[sl, :3],
                g[sl],
                2,
            )
            estimates.append(feature.sum(0) @ weights)
        integrals.append(np.sum(estimates, axis=0))
        u = v[:, 7:9] + 1j * v[:, 9:11]
        a = h[:, 7:9] + 1j * h[:, 9:11]
        residual = a - u * z - v[:, 4:5]
        index = np.argsort(abs(residual[:, 0]))[-64:]
        worst.append(np.column_stack((x[index].reshape(len(index), -1), block[index])))
        rho = np.linalg.norm(residual, axis=0) / np.linalg.norm(v[:, 4])
        print(tag, i, rho, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        z=z,
        zero=zero,
        count=count,
        stream=379,
        eval_pool_sha256=digest.hexdigest(),
        groups=grams,
        controls=integrals,
        worst=worst,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.source, args.checkpoint, args.output)
