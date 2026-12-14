# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Sample signed fields at two related orientations of each configuration."""

import argparse
import hashlib
from pathlib import Path

import jax
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.product_response import action_with_gradients
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore
from symmetry import solution


def image(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a Haar draw on the axial orthogonal group times spin reversal."""
    angle = rng.uniform(0, 2 * np.pi, (len(x), 1))
    c, s = np.cos(angle), np.sin(angle)
    sign = 2 * rng.integers(2, size=(len(x), 1)) - 1
    y = x.copy()
    y[:, :, 0] = c * x[:, :, 0] - s * x[:, :, 1]
    y[:, :, 1] = sign * (s * x[:, :, 0] + c * x[:, :, 1])
    swap = rng.integers(2, size=len(x)).astype(bool)
    y[swap] = np.roll(y[swap], x.shape[1] // 2, axis=1)
    return y


def cache(tag: str, checkpoint: Path, folder: Path) -> None:
    """Record values, actions and gradients before fitting any new directions.

    Raises:
        ValueError: The specified symmetries do not apply to this geometry.
    """
    parent = restore(tag, True)
    net = parent.net
    if net.spins[0] != net.spins[1] or np.any(np.asarray(net.atoms)[:, :2]):
        raise ValueError("Expected equal spin blocks and nuclei on the z axis")
    fields, seed, zero, z = solution(parent, tag, DATA, checkpoint, controlled=True)
    batch = jax.jit(jax.vmap(lambda x: action_with_gradients(net, fields, x, 11)))
    folder.mkdir(parents=True, exist_ok=True)
    count = 32768
    for i in range(10):
        stream = 383 if i < 2 else 389
        key = np.random.SeedSequence(seed, spawn_key=(stream, i))
        proposal, transform = map(np.random.default_rng, key.spawn(2))
        x, logq = molecular_sobol(
            net,
            proposal,
            count,
            branches=5,
            paired=True,
            contacts=True,
            spectator_mix=0.2 / max(net.ne - 2, 1),
        )
        y = image(x, transform)
        pair = np.stack((x, y))
        factor = np.exp(-logq / 2) / np.sqrt(count)
        v, w, g = batched(batch, pair.reshape(-1, net.ne, 3), 512)
        v = v.reshape(2, count, 11) * factor[None, :, None]
        w = w.reshape(2, count, 11) * factor[None, :, None] + (net.shift - zero) * v
        g = g.reshape(2, count, net.ne * 3, 11) * factor[None, :, None, None]
        digest = hashlib.sha256(pair.tobytes()).hexdigest()
        np.savez(
            folder / f"{i}.npz",
            tag=tag,
            seed=seed,
            stream=stream,
            index=i,
            digest=digest,
            x=pair,
            v=v,
            w=w,
            grad=g,
            atoms=net.atoms,
            charges=net.charges,
            spins=net.spins,
            z=z,
            zero=zero,
        )
        u = v[:, :, 7:9] + 1j * v[:, :, 9:11]
        a = w[:, :, 7:9] + 1j * w[:, :, 9:11]
        r = a - u * z - v[:, :, 4:5]
        total = (abs(r) ** 2).sum((0, 1)) / (v[:, :, 4] ** 2).sum()
        even = (r[0].conj() * r[1]).sum(0).real / (v[0, :, 4] @ v[1, :, 4])
        print(tag, i, digest, np.sqrt(total), np.sqrt(even), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        cache(args.tag, args.checkpoint, args.out)
