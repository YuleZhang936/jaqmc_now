# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Localize the complex residual of frozen responses on independent rows."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from audit import DATA
from jaqmc_contrib_lit.nes_sampling import molecular_sobol
from jaqmc_contrib_lit.sampling import batched
from joint_fields import build_fields
from relax_ions import restore


def check(tag: str, source: Path, checkpoint: Path, output: Path) -> None:
    """Bin squared wavefunctions and defects at the two fixed grid peaks."""
    parent = restore(tag, True)
    fields, seed, zeros, ends = build_fields(parent, tag, source, checkpoint)
    with np.load(source / f"{tag}_joint.npz") as d:
        np.testing.assert_equal(seed, int(d["seed"]))
        np.testing.assert_equal(ends, d["ends"])
        np.testing.assert_allclose(zeros, d["zeros"], atol=1e-12, rtol=0)
        previous = str(d["eval_pool_sha256"])
        offset = float(d["offsets"][1])
        peaks = np.r_[d["refined_peaks"], d["refined_hidden_peaks"]]
        z = d["omega"][peaks] + 1j * d["eta"]
        post = d["refined_hidden_coefficients"]
        pre = d["refined_coefficients"]
        coeff = np.column_stack(
            (np.pad(pre, ((0, len(post) - len(pre)), (0, 0))), post)
        )
    c = jnp.asarray(np.column_stack((coeff.real, coeff.imag)))

    def frozen(x: jax.Array) -> jax.Array:
        v = fields(x)
        # Restore the fitted dipole center before contracting the source row.
        b = v[3:].at[0].add(offset * v[2])
        return jnp.concatenate((jnp.stack((v[2], b[0])), b @ c))

    net = parent.net
    batch = jax.jit(jax.vmap(lambda x: net.action(frozen, x)))
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(293,)))
    digest = hashlib.sha256()
    edges = np.array(
        [[0.1, 0.25, 0.5, 1, 2], [0.05, 0.1, 0.25, 0.5, 1], [2, 4, 6, 8, 12]]
    )
    parts = []
    moments = []
    tail = []
    largest = []
    for i in range(5):
        x, logq = molecular_sobol(
            net, rng, 65536, branches=parent.ion.branches, paired=True, contacts=True
        )
        digest.update(x.tobytes())
        v, w = batched(batch, x, 512)
        weight = np.exp(-logq / 2)
        weight /= np.linalg.norm(weight * v[:, 0])
        v *= weight[:, None]
        w *= weight[:, None]
        w += (zeros[0] - zeros[1]) * v
        u = v[:, 2:6] + 1j * v[:, 6:]
        a = w[:, 2:6] + 1j * w[:, 6:]
        residual = a - z * u - v[:, 1:2]
        # Columns are ground, source, ground defect, four strengths, four defects.
        sq = np.column_stack(
            (v[:, :2] ** 2, w[:, 0] ** 2, abs(u) ** 2, abs(residual) ** 2)
        )
        en = np.linalg.norm(x[:, :, None] - np.asarray(net.atoms), axis=-1)
        rows, cols = np.triu_indices(net.ne, k=1)
        ee = np.linalg.norm(x[:, rows] - x[:, cols], axis=-1)
        coords = (
            (en * np.asarray(net.charges)).min(axis=(1, 2)),
            ee.min(axis=1),
            en.min(axis=2).max(axis=1),
        )
        bins = np.zeros((len(edges), edges.shape[1] + 1, sq.shape[1]))
        for b, (coord, cuts) in enumerate(zip(coords, edges, strict=True)):
            np.add.at(bins[b], np.searchsorted(cuts, coord, side="right"), sq)
        parts.append(bins)
        vw = np.column_stack((v, w))
        moments.append(vw.T @ vw)
        # Save the highest contributions for the first joint peak with
        # weighted values and actions, including any extreme quadrature rows.
        idx = np.argsort(sq[:, 9])[-64:][::-1]
        tail.append(vw[idx])
        largest.append(x[idx])
        print(tag, i, np.sqrt(sq[:, -4:].sum(0) / sq[:, 1].sum()), flush=True)
    np.testing.assert_(digest.hexdigest() != previous)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        z=z,
        edges=edges,
        bins=parts,
        moments=moments,
        top_rows=tail,
        top_coordinates=largest,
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
        check(args.tag, args.source, args.checkpoint, args.output)
