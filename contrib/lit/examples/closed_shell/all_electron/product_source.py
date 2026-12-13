# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Test reverse dipole corrections to the ground with fixed response poles."""

import argparse
from pathlib import Path

import numpy as np
from jaqmc_contrib_lit.product_response import Correlations
from jaqmc_contrib_lit.residual_growth import ground_corrections


def measure(folder: Path, prediction: Path, output: Path) -> None:
    """Project the ground onto products of the dipole and the previous poles."""
    with np.load(prediction) as d:
        tag = str(d["tag"])
        seed = int(d["seed"])
        weights = d["trained"]
        scales = d["scales"]
        prefix = int(d["ends"][-1])
        size = sum(weights[0].shape)
        start = d["grounds"].shape[1] - 6 - 2 * size
        ground = d["grounds"][1, start : start + size]
        center = d["center"]
        offset = d["offsets"][1]
        poles = d["updated_dressed_pole_vectors"]
        e = d["updated_dressed_energies"]
        energy = e[e >= d["omega"][0]][:2]
        moments = d["updated_dressed_pole_moments"]
        fit, test = str(d["fit_pool_sha256"]), str(d["eval_pool_sha256"])
    matrices = []
    for group in range(7):
        with np.load(folder / f"{group}.npz") as d:
            np.testing.assert_equal(d["seed"], seed)
            np.testing.assert_equal(str(d["tag"]), tag)
            if group in (1, 6):
                np.testing.assert_equal(str(d["digest"]), fit if group == 1 else test)
            atoms, charges, up = d["atoms"], d["charges"], int(d["spins"][0])
            x, v, w, grad = d["x"], d["v"], d["w"], d["grad"]
        # Columns contain the three scalar anchors with their own products.
        # Append D times each *current* frozen pole to measure its overlap.
        gram = np.zeros((3 * size + 2, 3 * size + 2, 3))
        for first in range(0, len(x), 8192):
            sl = slice(first, first + 8192)
            f = Correlations.radial(x[sl], atoms, charges, up)
            dipole = center - x[sl, :, 2].sum(1)
            b, a = np.empty((2, len(dipole), size * 3))
            for i in range(3):
                y = v[sl, i]
                h = w[sl, i]
                dy = grad[sl, :, i]
                if i:
                    h = h * dipole + dy[:, 2::3].sum(1)
                    dy = dy * dipole[:, None]
                    dy[:, 2::3] -= y[:, None]
                    y = y * dipole
                c = i * size
                b[:, c], a[:, c] = y, h
                b[:, c + 1 : c + size], a[:, c + 1 : c + size] = f.products(
                    y, h, dy, weights[i]
                )
            source = (dipole + offset) * (b[:, :size] @ ground)
            u = source[:, None] * poles[0] + v[sl, 8:] @ poles[1:prefix]
            for i, anchor in enumerate((5, 6), 1):
                phase = f.value @ weights[i]
                basis = np.column_stack((f.value[:, :-1], np.sin(phase)))
                c = (
                    poles[prefix + (i - 1) * (size - 1) : prefix + i * (size - 1)]
                    / scales[i]
                )
                u += v[sl, anchor : anchor + 1] * (basis @ c)
            probes = (dipole + offset)[:, None] * u
            # S and T include both projections onto D u. The action
            # of D u is unnecessary and its columns are left out.
            left = np.column_stack((b, probes))
            gram[:, :, 0] += left.T @ left
            gram[:, :-2, 1] += left.T @ a
            gram[:-2, :-2, 2] += a.T @ a
        matrices.append(gram.transpose(2, 0, 1))
        print(tag, group, flush=True)
    raw = np.stack(matrices)
    # The driven validation uses the updated neutral norm in each group.
    # Retain the original fit normalization to reproduce the ground solve.
    mass = ground @ raw[2:, 0, :size, :size] @ ground
    raw[2:] /= mass[:, None, None, None]
    mean = raw[:2].mean(0)
    columns = np.arange(3 * size)
    choices = (columns[:size], np.r_[columns[:size], size, 2 * size], columns)
    coefficients, ranks = [], []
    for take in choices:
        s, t, k = mean[:, take][:, :, take]
        c, rank = ground_corrections(s, t, k, tolerance=1e-8)
        coeff = np.zeros(3 * size)
        coeff[take] = c[:, 0]
        coefficients.append(coeff)
        ranks.append(rank)
    np.testing.assert_allclose(
        raw[2:, 0, -2:, :size] @ ground, moments[:, 3], rtol=1e-6
    )
    np.testing.assert_allclose(
        raw[2:, 0, -2:, :-2] @ coefficients[0], moments[:, 3], rtol=2e-5
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        tag=tag,
        seed=seed,
        fit_pool_sha256=fit,
        eval_pool_sha256=test,
        energy=energy,
        coefficients=coefficients,
        ranks=ranks,
        ground=raw[:, :, :-2, :-2],
        projections=raw[:, :2, -2:, :-2],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measure(args.input, args.prediction, args.output)
