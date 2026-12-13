# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure both frozen neutral energies on a separate ground-focused proposal."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.correction_fields import NeutralFields
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def measure(tag: str, source: Path, checkpoint: Path, output: Path) -> None:
    """Differentiate the two complete functions and record paired energy moments."""
    parent = restore(tag, True)
    net = parent.net
    with np.load(source / f"{tag}_product.npz") as d:
        seed = int(d["seed"])
        zero = float(d["zeros"][1])
        weights = jnp.asarray(d["trained"][0])
        size = sum(weights.shape)
        start = len(d["grounds"][0]) - 6 - 2 * size
        coeff = jnp.asarray(d["grounds"][:, start : start + size])
        previous = str(d["eval_pool_sha256"])
    state = load_ground(GroundStateConfig(checkpoint_path=str(checkpoint)))
    scalar = NeutralFields(parent, state, seed)
    with np.load(source / f"{tag}_neutral.npz") as neutral:
        np.testing.assert_equal(seed, int(neutral["seed"]))
        np.testing.assert_allclose(state.energy, neutral["zero"], rtol=1e-13)
        row = neutral["names"].tolist().index("projected")
        anchor = jnp.asarray(neutral["coefficients"][:, row])
    i, j = np.tril_indices(net.ne, -1)
    opposite = (i < net.spins[0]) != (j < net.spins[0])

    def functions(x: jax.Array) -> jax.Array:
        g = scalar.values(x) @ anchor
        r = jnp.linalg.norm(x[:, None] - net.atoms, axis=-1) * net.charges
        ee = 2 * jnp.linalg.norm(x[i] - x[j], axis=-1)
        rates = 2.0 ** jnp.arange(-3, 3)
        terms = [jnp.exp(-r[..., None] * rates).sum(0).ravel()]
        for mask in (opposite, ~opposite):
            if mask.any():
                terms.append(jnp.exp(-ee[mask, None] * rates).sum(0))
        features = jnp.concatenate((*terms, jnp.ones(1)))
        units = jnp.concatenate(
            (jnp.ones(1), features[:-1], jnp.sin(features @ weights))
        )
        return g * (coeff @ units)

    batch = jax.jit(jax.vmap(lambda x: net.action(functions, x)))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(347,)))
    digest = hashlib.sha256()
    groups = []
    count = 131072
    for block in range(16):
        x, logq = molecular_sobol(
            net,
            rng,
            count,
            branches=2,
            paired=True,
            contacts=True,
            spectator_mix=0.2 / max(net.ne - 2, 1),
        )
        digest.update(x.tobytes())
        v, w = batched(batch, x, 1024)
        scale = np.exp(-logq[:, None] / 2) / np.sqrt(count)
        v *= scale
        w = w * scale + (net.shift - zero) * v
        groups.append(np.stack((v.T @ v, v.T @ w, w.T @ w)))
        gram = np.mean(groups, axis=0)
        print(tag, block, zero + np.diag(gram[1]) / np.diag(gram[0]), flush=True)
    np.testing.assert_(digest.hexdigest() != previous)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        zero=zero,
        count=count,
        groups=groups,
        eval_pool_sha256=digest.hexdigest(),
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
