# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Optimize spatial corrections on cached signed FermiNet fields."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from audit import DATA
from jaqmc_contrib_lit.mode_network import (
    Parameters,
    corrections,
    environments,
    initialize,
)


def train(
    folder: Path,
    tag: str,
    output: Path,
    *,
    groups: int,
    steps: int,
    width: int,
    batch_size: int,
) -> None:
    """Fit shared nonlinear features on orbit samples with weighted minibatches."""
    start = perf_counter()
    with np.load(DATA / f"{tag}_dipole_local.npz") as d:
        seed = int(d["seed"])
        energy = d["controlled_energies"]
        shift = energy[np.flatnonzero(energy >= d["omega"][0])[:2]]
    xlist, values, actions, grads, digests = [], [], [], [], []
    # Orbit images share a quadrature weight. Only prior training and
    # diagnostic groups enter, separate from the new fit and validation.
    for i in range(groups):
        with np.load(folder / f"{i}.npz") as d:
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["seed"], seed)
            np.testing.assert_equal(d["stream"], 383 if i < 2 else 389)
            up = int(d["spins"][0])
            atoms, charges = d["atoms"], d["charges"]
            digests.append(str(d["digest"]))
            v = d["v"].reshape(-1, 11)[:, [3, 5, 6]]
            w = d["w"].reshape(-1, 11)[:, [3, 5, 6]]
            g = d["grad"].reshape(len(v), -1, 11)[:, :, [3, 5, 6]]
            scale = np.linalg.norm(v[:, 0])
            xlist.append(d["x"].reshape(len(v), -1, 3))
            values.append(v / scale)
            actions.append(w / scale)
            grads.append(g / scale)
    x = np.concatenate(xlist)
    v = np.concatenate(values)
    w = np.concatenate(actions)
    grad = np.concatenate(grads)
    defect = w[:, 1:] - shift * v[:, 1:]

    def probability(a: np.ndarray) -> np.ndarray:
        p = (a.reshape(len(v), -1) ** 2).sum(1)
        return p / p.sum()

    p = (
        0.45 * probability(defect)
        + 0.25 * probability(v)
        + 0.2 * probability(grad)
        + 0.1 / len(x)
    )
    target = np.linalg.norm(defect, axis=0)
    norm = np.sqrt(p)
    v /= norm[:, None]
    w /= norm[:, None]
    grad /= norm[:, None, None]
    merit = jnp.asarray(target, dtype=jnp.float32)
    energies = jnp.asarray(shift, dtype=jnp.float32)

    def fp(a: np.ndarray) -> jax.Array:
        return jnp.asarray(a, dtype=jnp.float32)

    geometry = jax.jit(jax.vmap(lambda r: environments(r, fp(atoms), fp(charges), up)))
    pieces = [geometry(fp(x[i : i + 2048])) for i in range(0, len(x), 2048)]
    inputs = jnp.concatenate(pieces)
    del pieces
    data = (inputs, fp(v), fp(w), fp(grad))
    params = jax.tree.map(
        lambda a: a.astype(jnp.float32),
        initialize(seed + 457, inputs.shape[-1], 2, width),
    )
    schedule = optax.cosine_decay_schedule(0.003, steps, alpha=0.05)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    state = optimizer.init(params)

    def loss(
        q: Parameters, env: jax.Array, u: jax.Array, h: jax.Array, g: jax.Array
    ) -> jax.Array:
        du, dh = corrections(q, env, u, h, g)
        residual = h[:, 1:] + dh - energies * (u[:, 1:] + du)
        return jnp.mean((residual**2 + 0.5**2 * du**2) / merit**2)

    @jax.jit
    def update(
        q: Parameters, state: Any, training: tuple[jax.Array, ...], indices: jax.Array
    ) -> tuple[Parameters, Any, jax.Array]:
        value, dq = jax.value_and_grad(loss)(q, *(a[indices] for a in training))
        changes, new_state = optimizer.update(dq, state, q)
        return optax.apply_updates(q, changes), new_state, value

    rng = np.random.default_rng(seed + 461)
    cdf = p.cumsum()
    cdf[-1] = 1.0
    snapshots = []
    trace = []
    print(
        tag,
        "geometry",
        inputs.shape,
        inputs.block_until_ready().dtype,
        perf_counter() - start,
        flush=True,
    )
    for i in range(steps):
        ix = np.searchsorted(cdf, rng.random(batch_size))
        params, state, obj = update(
            params, state, data, jnp.asarray(ix, dtype=jnp.int32)
        )
        trace.append(obj)
        if (i + 1) in (steps // 16, steps // 4, steps // 2, steps):
            snapshots.append(jax.device_get(params))
            print(
                tag,
                i + 1,
                np.mean(np.asarray(trace[-100:])),
                perf_counter() - start,
                flush=True,
            )
    output.parent.mkdir(exist_ok=True, parents=True)
    arrays: dict[str, Any] = {
        f"param{i}": np.stack(a) for i, a in enumerate(zip(*snapshots, strict=True))
    }
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        shift=shift,
        loss=np.asarray(trace),
        steps=steps,
        width=width,
        batch_size=batch_size,
        digests=digests,
        seconds=perf_counter() - start,
        **arrays,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--orbit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=6)
    parser.add_argument("--steps", type=int, default=4800)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--width", type=int, default=48)
    args = parser.parse_args()
    train(
        args.orbit,
        args.tag,
        args.output,
        groups=args.groups,
        steps=args.steps,
        width=args.width,
        batch_size=args.batch_size,
    )
