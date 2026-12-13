# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the neural correction space on two fit and five new validation groups."""

import argparse
import hashlib
from pathlib import Path

import jax
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.correction_fields import CorrectionFields
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def measure(tag: str, out: Path) -> None:
    """Save one field Gram matrix per independent Sobol rule."""
    parent = restore(tag, True)
    with np.load(DATA / f"{tag}_relaxed_contact.npz") as d:
        seed = int(d["seed"])
        ends = d["ends"]
        previous = str(d["eval_pool_sha256"])
    fields = CorrectionFields(parent, seed + 423)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(73,)))
    rng.integers(2**32)
    digest = hashlib.sha256()
    for i in range(7):
        if i == 2:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(187,)))
        x, logq = molecular_sobol(
            parent.net,
            rng,
            131072 if i < 2 else 65536,
            branches=parent.ion.branches,
            paired=True,
            contacts=True,
        )
        if i >= 2:
            digest.update(x.tobytes())
        v, w = batched(fields.batch, x, 512)
        weight = np.exp(-logq / 2)
        weight /= np.linalg.norm(weight * v[:, 0])
        v *= weight[:, None]
        w *= weight[:, None]
        v, w = v[:, 1:], w[:, 1:]
        np.savez(
            out / f"{i}.npz",
            s=v.T @ v,
            t=v.T @ w,
            k=w.T @ w,
            tag=tag,
            ends=ends,
            digest=digest.hexdigest(),
        )
        print(tag, i, v.shape, digest.hexdigest(), flush=True)
    np.testing.assert_(digest.hexdigest() != previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.out)
