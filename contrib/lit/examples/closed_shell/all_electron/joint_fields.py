# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the retained response, refined source and hidden variations."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.config import GroundStateConfig
from jaqmc_contrib_lit.correction_fields import (
    CorrectionFields,
    NeutralFields,
    hidden_response,
)
from jaqmc_contrib_lit.ground import load_ground
from jaqmc_contrib_lit.ion_relaxation import RelaxedFields
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from relax_ions import restore


def build_fields(
    p: RelaxedFields, tag: str, source: Path, checkpoint: Path
) -> tuple[Callable[[jax.Array], jax.Array], int, np.ndarray, np.ndarray]:
    """Restore the two sources and their shared neural response functions.

    Returns:
        Signed field evaluator, seed, ground energies and retained prefix sizes.
    """
    with np.load(DATA / f"{tag}_relaxed_contact.npz") as base:
        ends = base["ends"]
    with np.load(source / f"{tag}_growth.npz") as growth:
        seed = int(growth["seed"])
        vectors = [
            growth[f"step_{i}_corrections"] for i in range(int(growth["rounds"]))
        ]
        c = jnp.asarray(np.column_stack([v for a in vectors for v in (a.real, a.imag)]))
    response = CorrectionFields(p, seed + 423)
    zeros = [p.net.shift]
    state = load_ground(GroundStateConfig(checkpoint_path=str(checkpoint)))
    np.testing.assert_equal(state.system.electron_spins, p.net.spins)
    np.testing.assert_allclose(state.data.atoms, p.net.atoms, atol=1e-12)
    np.testing.assert_allclose(state.data.charges, p.net.charges)
    scalar = NeutralFields(p, state, seed)
    with np.load(source / f"{tag}_neutral.npz") as neutral:
        np.testing.assert_equal(seed, int(neutral["seed"]))
        np.testing.assert_equal(tag, str(neutral["tag"]))
        np.testing.assert_allclose(state.energy, neutral["zero"], rtol=1e-13)
        j = neutral["names"].tolist().index("projected")
        coeff = jnp.asarray(neutral["coefficients"][:, j])
        s, t = neutral["fit"][:2]
        zeros.append(state.energy + t[j, j] / s[j, j])

    def values(x: jax.Array) -> jax.Array:
        v = response.values(x)
        g = scalar.values(x) @ coeff
        refined = jnp.stack((g, (p.pair.center[2] - x[:, 2].sum()) * g))
        return jnp.concatenate(
            (v[:2], refined, v[2 : ends[-1] + 1], v[1:] @ c, hidden_response(p, x))
        )

    return values, seed, np.asarray(zeros), np.r_[ends, ends[-1] + c.shape[1]]


def measure(tag: str, source: Path, checkpoint: Path, out: Path) -> None:
    """Keep the two ground functions and their dipoles on common configurations."""
    p = restore(tag, True)
    values, seed, zeros, ends = build_fields(p, tag, source, checkpoint)
    with np.load(source / f"{tag}_growth.npz") as growth:
        previous = str(growth["eval_pool_sha256"])
    batch = jax.jit(jax.vmap(lambda x: p.net.action(values, x)))
    out.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(73,)))
    rng.integers(2**32)
    digest = hashlib.sha256()
    for i in range(7):
        if i == 2:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(271,)))
        x, logq = molecular_sobol(
            p.net,
            rng,
            131072 if i < 2 else 65536,
            branches=p.ion.branches,
            paired=True,
            contacts=True,
        )
        digest.update(x.tobytes())
        v, w = batched(batch, x, 512)
        weight = np.exp(-logq / 2)
        weight /= np.linalg.norm(weight * v[:, 0])
        v *= weight[:, None]
        w *= weight[:, None]
        np.savez(
            out / f"{i}.npz",
            s=v.T @ v,
            t=v.T @ w,
            k=w.T @ w,
            tag=tag,
            seed=seed,
            zeros=zeros,
            ends=ends,
            center=float(p.pair.center[2]),
            digest=digest.hexdigest(),
        )
        print(tag, i, v.shape, zeros, digest.hexdigest(), flush=True)
        if i == 1:
            digest = hashlib.sha256()
    np.testing.assert_(digest.hexdigest() != previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        measure(args.tag, args.source, args.checkpoint, args.out)
