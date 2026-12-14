# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Cache ionic actions once per removal for all radial enrichment rounds."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from ion_modes import ion_basis
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.radial_channels import channel_waves, spectator_action
from jaqmc_contrib_lit.sampling import batched
from mode_moments import neural_field
from relax_ions import restore


def previous(tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, float]:
    """Return the grid, combined amplitudes, directions, width, seed and zero."""
    with (
        np.load(DATA / f"{tag}_span.npz") as span,
        np.load(DATA / f"{tag}_modes.npz") as modes,
        np.load(DATA / f"{tag}_trained.npz") as train,
        np.load(DATA / f"{tag}_outgoing.npz") as extra,
    ):
        z = span["z"]
        seed = int(span["seed"])
        zero = float(span["zero"])
        for archive in (modes, train, extra):
            np.testing.assert_equal(archive["seed"], seed)
            np.testing.assert_equal(archive["tag"], tag)
        for archive in (modes, extra):
            np.testing.assert_equal(archive["zero"], zero)
            np.testing.assert_equal(archive["z"], z)
        n = int(modes["base"])
        count = len(train["param4"]) * len(modes["original_energies"])
        vectors = modes["snapshots_vectors"]
        np.testing.assert_equal(vectors[n + count :], 0)
        c = np.zeros((n + count, len(z)), dtype=complex)
        c[2:n] = span["amplitudes"]
        c[2:4] = 0
        c += vectors[: n + count] @ (
            modes["snapshots_dipoles"][:, None]
            / (modes["snapshots_energies"][:, None] - z)
        )
        change = extra["raw_directions"]
        np.testing.assert_equal(change[: n - 1], 0)
        return (
            z,
            np.vstack((c, extra["raw_amplitudes"])),
            change[n - 1 :],
            n,
            seed,
            zero,
        )


def cache(tag: str, profile: Path, dev: Path, test: Path, output: Path) -> None:
    """Reconstruct both original paired streams."""
    cache_pairs(tag, profile, [(467, dev), (521, test)], output)


def cache_pairs(
    tag: str, profile: Path, streams: list[tuple[int, Path]], output: Path
) -> None:
    """Reconstruct signed snapshots and spectator terms on specified paired streams."""
    start = perf_counter()
    parent = restore(tag, True)
    ion, net = parent.ion, parent.net
    h, basis, seed = ion_basis(tag)
    _, c, change, n, fit_seed, zero = previous(tag)
    count = len(c) - n - change.shape[1]
    np.testing.assert_equal(seed, fit_seed)
    with np.load(profile) as d:
        np.testing.assert_equal(d["seed"], seed)
        np.testing.assert_equal(d["tag"], tag)
        np.testing.assert_allclose(d["zero"], h.shift, atol=1e-10)
        scalar = jnp.asarray(d["scalar_delta"])
        vector = jnp.asarray(d["vector_delta"])
    with np.load(streams[0][1] / "0.npz") as sample:
        network = neural_field(DATA / f"{tag}_trained.npz", sample)

    def readout(y: jax.Array) -> jax.Array:
        s, p = basis(y)
        return jnp.concatenate(
            (s[:1], s[:1] - s[1:2], (s @ scalar)[None], p[:, 0], p @ vector)
        )

    def fields(x: jax.Array) -> tuple[jax.Array, ...]:
        v, w = spectator_action(h, readout, x, ion.rows, ion.signs, zero)
        u, a = channel_waves(
            x - ion.center,
            v[:, 1:2],
            w[:, 1:2],
            ion.k,
            gate=8,
            cutoff=float(ion.radius),
            maximum=1 if len(net.atoms) == 1 else 3,
            scalars=1,
        )
        return v, w, u.ravel() @ change, a.ravel() @ change

    batch = jax.jit(jax.vmap(fields))
    output.mkdir(exist_ok=True, parents=True)
    for stream, path in streams:
        for i in range(8):
            with np.load(path / f"{i}.npz") as d:
                for key, value in (
                    ("tag", tag),
                    ("seed", seed),
                    ("zero", zero),
                    ("stream", stream),
                    ("index", i),
                ):
                    np.testing.assert_equal(d[key], value)
                x, v, w, g = d["x"], d["v"], d["w"], d["grad"]
                digest = str(d["digest"])
            np.testing.assert_equal(hashlib.sha256(x.tobytes()).hexdigest(), digest)
            rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=(stream, i))
            )
            original, logq = molecular_sobol(
                net,
                rng,
                len(x) // 2,
                branches=ion.branches,
                paired=True,
                contacts=True,
                spectator_mix=0.5 / max(net.ne - 2, 1),
            )
            np.testing.assert_equal(original, x[: len(original)])
            weights = np.tile(np.exp(-0.5 * logq) / np.sqrt(len(original)), 2)
            q, b, u, a = batched(batch, x, 512)
            blocks = []
            anchors = [0, 2, 3]
            for j in range(0, len(x), 1024):
                sl = slice(j, j + 1024)
                delta, action = network(
                    jnp.asarray(x[sl]),
                    jnp.asarray(v[sl][:, anchors]),
                    jnp.asarray(w[sl][:, anchors]),
                    jnp.asarray(g[sl][:, :, anchors]),
                )
                blocks.append(np.column_stack((delta[:, :count], action[:, :count])))
            dx, dy = np.hsplit(np.vstack(blocks), 2)
            np.savez(
                output / f"{stream}_{i}.npz",
                digest=digest,
                v=np.column_stack((dx, u * weights[:, None])),
                w=np.column_stack((dy, a * weights[:, None])),
                q=q * weights[:, None, None],
                b=b * weights[:, None, None],
                seconds=perf_counter() - start,
            )
            print(tag, stream, i, perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        cache(args.tag, args.profile, args.dev, args.test, args.output)
