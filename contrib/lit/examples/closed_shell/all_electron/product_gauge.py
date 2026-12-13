# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the length and velocity dipoles and both projected eigenstate errors."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.product_response import Correlations


def measure(folder: Path, prediction: Path, output: Path) -> None:
    """Reconstruct the two fitted poles without rediagonalizing on validation rows."""
    with np.load(prediction) as d:
        tag = str(d["tag"])
        seed = int(d["seed"])
        weights = d["trained"]
        scales = d["scales"]
        prefix = int(d["ends"][-1])
        size = sum(weights[0].shape)
        start = d["grounds"].shape[1] - 6 - 2 * size
        ground = d["grounds"][1, start : start + size]
        center = d["center"] + d["offsets"][1]
        shift = d["shifts"][1]
        poles = d["updated_dressed_pole_vectors"]
        e = d["updated_dressed_energies"]
        energy = e[e >= d["omega"][0]][:2]
        moments = d["updated_dressed_pole_moments"]
        digest = str(d["eval_pool_sha256"])
    rows = []
    for group in range(2, 7):
        with np.load(folder / f"{group}.npz") as d:
            np.testing.assert_equal(d["seed"], seed)
            np.testing.assert_equal(str(d["tag"]), tag)
            if group == 6:
                np.testing.assert_equal(str(d["digest"]), digest)
            atoms, charges, up = d["atoms"], d["charges"], int(d["spins"][0])
            x, v, w, grad = d["x"], d["v"], d["w"], d["grad"]
        stats = np.zeros((7, 2))
        norm = 0.0
        for first in range(0, len(x), 8192):
            sl = slice(first, first + 8192)
            f = Correlations.radial(x[sl], atoms, charges, up)
            g0 = v[sl, 0]
            dg = grad[sl, :, 0]
            values, actions = f.products(g0, w[sl, 0], dg, weights[0])
            g = ground[0] * g0 + values @ ground[1:]
            ag = ground[0] * w[sl, 0] + actions @ ground[1:] - shift * g
            norm += g @ g
            dipole = center - x[sl, :, 2].sum(1)
            source = g * dipole
            # The velocity operator is [H,D] = sum_i d/dz_i for D = center - sum z_i.
            linear = f.value.shape[1] - 1
            phase = f.value @ weights[0]
            dz = f.gradient[:, 2::3].sum(1)
            coeff = ground[1 : linear + 1]
            hidden = ground[linear + 1 :]
            factor = ground[0] + f.value[:, :-1] @ coeff + np.sin(phase) @ hidden
            deriv = dz[:, :-1] @ coeff + (np.cos(phase) * (dz @ weights[0])) @ hidden
            velocity = dg[:, 2::3].sum(1) * factor + g0 * deriv
            a_source = dipole * ag + velocity
            u = source[:, None] * poles[0] + v[sl, 8:] @ poles[1:prefix]
            au = (
                a_source[:, None] * poles[0]
                + (w[sl, 8:] - shift * v[sl, 8:]) @ poles[1:prefix]
            )
            for i, anchor in enumerate((5, 6), 1):
                b, a = f.products(
                    v[sl, anchor], w[sl, anchor], grad[sl, :, anchor], weights[i]
                )
                c = (
                    poles[prefix + (i - 1) * (size - 1) : prefix + i * (size - 1)]
                    / scales[i]
                )
                u += b @ c
                au += (a - shift * b) @ c
            stats += np.stack(
                (
                    (u**2).sum(0),
                    (u * au).sum(0),
                    (au**2).sum(0),
                    source @ u,
                    velocity @ u,
                    (dipole * ag) @ u,
                    a_source @ u - source @ au,
                )
            )
        stats /= norm
        np.testing.assert_allclose(stats[:4], moments[group - 2], rtol=2e-6, atol=1e-9)
        rows.append(stats)
        print(tag, group, "length / velocity", stats[3], stats[4] / energy, flush=True)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output, tag=tag, seed=seed, eval_pool_sha256=digest, energy=energy, groups=rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.input, args.prediction, args.output)
