# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Refit the complete response for each frozen neutral on new integration pools."""

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from audit import DATA
from grow_response import read_group
from jaqmc_contrib_lit.band_fit import dress_low_band
from jaqmc_contrib_lit.packet_bounds import ResponseForms
from joint_response import evaluate
from product_solve import build, equation
from solve_ions import measure

NAMES = ("base", "dipole", "products")


def solve(folder: Path, output: Path) -> None:
    """Fit all models on four groups before loading the eight evaluation groups."""
    start = perf_counter()
    with np.load(folder / "0.npz") as group:
        tag = str(group["tag"])
        ends = tuple(int(v) for v in group["ends"])
        seed = int(group["seed"])
        zeros = group["zeros"]
    with np.load(DATA / f"{tag}_product.npz") as prior:
        np.testing.assert_equal(prior["seed"], seed)
        np.testing.assert_equal(prior["ends"], ends)
        z = prior["omega"] + 1j * prior["eta"]
        previous = (str(prior["fit_pool_sha256"]), str(prior["eval_pool_sha256"]))
    out: dict[str, Any] = dict(
        tag=tag, seed=seed, zeros=zeros, omega=z.real, eta=z.imag[0], ends=ends
    )

    def load(first: int, stop: int, stream: int) -> np.ndarray:
        hashes = []
        seconds = []
        groups = []
        for i in range(first, stop):
            with np.load(folder / f"{i}.npz") as d:
                np.testing.assert_equal(d["seed"], seed)
                np.testing.assert_equal(d["stream"], stream)
                np.testing.assert_equal(d["ends"], ends)
                np.testing.assert_array_equal(d["zeros"], zeros)
                hashes.append(str(d["digest"]))
                seconds.append(float(d["seconds"]))
            groups.append(read_group(folder, i, tag))
        np.testing.assert_(
            hashes[-1] not in previous and len(set(hashes)) == len(hashes)
        )
        out[f"stream_{stream}_digests"] = hashes
        out[f"stream_{stream}_seconds"] = seconds
        return np.stack(groups)

    raw = load(0, 4, 353)
    n = raw.shape[-1]
    columns = np.arange(n - 6)
    grounds = np.eye(n)[-6:-3]
    sources = np.eye(n)[-3:]
    s, t = raw.mean(0)[:2]
    norms = np.diag(grounds @ s @ grounds.T)
    shifts = np.diag(grounds @ t @ grounds.T) / norms
    offsets = -np.diag(sources @ s @ grounds.T) / norms
    sources += offsets[:, None] * grounds
    out.update(shifts=shifts, offsets=offsets, grounds=grounds, sources=sources)
    models = {}
    for j, name in enumerate(NAMES):
        args = columns, grounds[j], sources[j], shifts[j]
        fit = np.mean([equation(g, *args) for g in raw], axis=0)
        model = build(fit, ends, z, name, out)
        forms = ResponseForms.project(model.vectors, 1, *fit)
        models[name] = dress_low_band(model, forms, z.real[-1]), args, fit
    del raw
    evaluation = load(4, 12, 359)
    np.testing.assert_(
        not set(out["stream_353_digests"]).intersection(out["stream_359_digests"])
    )
    out["ground_groups"] = np.stack(
        [np.diagonal(grounds @ g @ grounds.T, axis1=-2, axis2=-1) for g in evaluation]
    )
    for name, (model, args, fit) in models.items():
        blind = np.stack([equation(g, *args) for g in evaluation])
        out[f"{name}_source_by_group"] = blind[:, 0, 0, 0]
        evaluate(name, model, fit, blind, z, out, False, limit=128)
        poles = out[f"{name}_pole_vectors"]
        out[f"{name}_pole_moments"] = np.stack(
            [
                np.vstack(
                    [np.diag(poles.T @ a @ poles) for a in g] + [poles.T @ g[0, :, 0]]
                )
                for g in blind
            ]
        )
        # Cross-check the stored peak columns outside the band solver.
        peaks = out[f"{name}_peaks"]
        coeff = out[f"{name}_coefficients"]
        direct = np.stack([measure(g, coeff, z[peaks]) for g in blind])
        np.testing.assert_allclose(
            direct, out[f"{name}_by_group"][:, :, peaks], rtol=1e-6
        )
        del blind
    out["seconds"] = perf_counter() - start
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    solve(args.input, args.output)
