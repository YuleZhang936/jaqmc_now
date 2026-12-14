# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Combine pole changes, outgoing corrections and angular projection on paired rows."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from jaqmc_contrib_lit.dipole_symmetry import angular_moments
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from mode_moments import RADII, neural_field
from relax_ions import restore
from solve_ions import measure
from spectator_fields import outgoing_field


def confirm(folder: Path, tag: str, pairs: Path, output: Path) -> None:
    """Add the two frozen increments to the same original solution before projection."""
    start = perf_counter()
    parent = restore(tag, True)
    net = parent.net
    with (
        np.load(folder / f"{tag}_modes.npz") as modes,
        np.load(folder / f"{tag}_span.npz") as span,
        np.load(folder / f"{tag}_outgoing.npz") as extra,
        np.load(folder / f"{tag}_projected.npz") as previous,
    ):
        z, zero, seed = span["z"], float(span["zero"]), int(span["seed"])
        for model in (modes, extra, previous):
            np.testing.assert_equal(model["z"], z)
            np.testing.assert_equal(model["seed"], seed)
            np.testing.assert_equal(model["zero"], zero)
        n = int(modes["base"])
        np.testing.assert_equal(n, int(extra["base"]) + 1)
        change = extra["raw_directions"]
        direction = jnp.asarray(change[n - 1 :])
        np.testing.assert_equal(change[: n - 1], 0)
        hashes = previous["digests"]
        baseline = previous["snapshots"]
        vectors = modes["snapshots_vectors"]
        with np.load(folder / f"{tag}_trained.npz") as trained:
            count = len(trained["param4"]) * len(modes["original_energies"])
        np.testing.assert_equal(vectors[n + count :], 0)
        c = np.zeros((n + count, len(z)), dtype=complex)
        c[2:n] = span["amplitudes"]
        old = c.copy()
        c[2:4] = 0
        c += vectors[: n + count] @ (
            modes["snapshots_dipoles"][:, None]
            / (modes["snapshots_energies"][:, None] - z)
        )
        update = extra["raw_amplitudes"]
        combined = np.vstack((c, update))
        standalone = np.vstack((old, update))
        ref_ground = previous["ground"]
        ref_mass = previous["mass"]
    with np.load(pairs / "0.npz") as sample:
        network = neural_field(folder / f"{tag}_trained.npz", sample)
    field = outgoing_field(parent, tag, seed, folder / f"{tag}_spectator.npz")
    batch = jax.jit(jax.vmap(lambda x: net.action(lambda y: field(y) @ direction, x)))
    center = np.average(np.asarray(net.atoms), axis=0, weights=np.asarray(net.charges))
    regions = np.empty((8, 2, len(RADII) + 1, 2, len(z)))
    only = np.empty_like(baseline)
    optical = np.empty((8, 2, len(z)))
    work = np.empty((*regions.shape[:3], len(z)), dtype=complex)
    for i in range(8):
        with np.load(pairs / f"{i}.npz") as d:
            x, v, w, g, angular = d["x"], d["v"], d["w"], d["grad"], d["angular"]
            np.testing.assert_equal(hashlib.sha256(x.tobytes()).hexdigest(), hashes[i])
            np.testing.assert_equal(d["stream"], 467)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(467, i)))
        original, logq = molecular_sobol(
            net,
            rng,
            len(angular),
            branches=parent.ion.branches,
            paired=True,
            contacts=True,
            spectator_mix=0.5 / max(net.ne - 2, 1),
        )
        np.testing.assert_equal(original, x[: len(angular)])
        weights = np.tile(np.exp(-0.5 * logq) / np.sqrt(len(angular)), 2)
        u, h = batched(batch, x, 512)
        u *= weights[:, None]
        h *= weights[:, None]
        h += (net.shift - zero) * u
        anchors = [0, 2, 3]
        blocks = []
        for j in range(0, len(x), 1024):
            sl = slice(j, j + 1024)
            a, b = network(
                jnp.asarray(x[sl]),
                jnp.asarray(v[sl][:, anchors]),
                jnp.asarray(w[sl][:, anchors]),
                jnp.asarray(g[sl][:, :, anchors]),
            )
            blocks.append(np.column_stack((a[:, :count], b[:, :count])))
        delta, action = np.hsplit(np.vstack(blocks), 2)
        order = np.r_[1, 0, 2:n]
        rows = np.column_stack((v[:, order], delta, u, w[:, order], action, h))
        radius = np.linalg.norm(original - center, axis=2).max(1)
        parts = angular_moments(rows, radius, angular, RADII)
        np.testing.assert_allclose(parts[0, :, 0, 1, 1].sum(), ref_ground[i], rtol=1e-9)
        np.testing.assert_allclose(
            parts[:, :, 0, 0, 0], ref_mass[i], rtol=1e-8, atol=1e-9
        )
        for p, portion in enumerate(parts):
            total = portion.sum(0)
            np.testing.assert_allclose(
                measure(total[:, : len(c), : len(c)], c, z),
                baseline[i, p],
                rtol=1e-6,
                atol=1e-6,
            )
            only[i, p] = measure(total, standalone, z)
            optical[i, p] = (total[0, 0] @ combined).imag / z.imag
            for j, gram in enumerate(portion):
                regions[i, p, j] = measure(gram, combined, z)
                work[i, p, j] = (
                    combined.conj() * (gram[1] @ combined - gram[0, :1].T)
                ).sum(0) - z * regions[i, p, j, 0]
        print(tag, i, perf_counter() - start, flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        z=z,
        zero=zero,
        digests=hashes,
        regions=regions,
        work=work,
        optical=optical,
        outgoing=only,
        ground=ref_ground,
        mass=ref_mass,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with jax.enable_x64():
        confirm(args.source, args.tag, args.input, args.output)
