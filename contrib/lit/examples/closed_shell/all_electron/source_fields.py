# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Measure the complete equation for three frozen neutral functions on new rows."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.local_response import local_products, pair_exponents
from jaqmc_contrib_lit.product_response import Correlations


def neutral_products(
    f: Correlations,
    v: np.ndarray,
    w: np.ndarray,
    gradient: np.ndarray,
    dipole: np.ndarray,
    weights: np.ndarray,
    coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate three ground functions and the dipole of each with signed actions.

    Returns:
        Values and shifted actions in ground then source order. Each block
        uses the same frozen coefficients and the previous dipole center.
    """
    size = sum(weights[0].shape)
    fields = np.zeros((len(v), 6))
    actions = np.zeros_like(fields)
    dz = f.gradient[:, 2::3].sum(1)
    for i in range(3):
        y = v[:, i]
        h = w[:, i]
        grad = gradient[:, :, i]
        # The two new neutral directions already contain one dipole.
        if i:
            h = dipole * h + grad[:, 2::3].sum(1)
            grad = grad * dipole[:, None]
            grad[:, 2::3] -= y[:, None]
            y = y * dipole
        p = weights[i]
        c = coefficients[:, i * size : (i + 1) * size].T
        b, a = f.products(y, h, grad, p)
        fields[:, :3] += y[:, None] * c[0] + b @ c[1:]
        actions[:, :3] += h[:, None] * c[0] + a @ c[1:]
        # [H,D] is a first derivative of the complete product.
        n = f.value.shape[1]
        phase = f.value @ p
        scalar = c[0] + f.value[:, :-1] @ c[1:n] + np.sin(phase) @ c[n:]
        deriv = dz[:, :-1] @ c[1:n] + (np.cos(phase) * (dz @ p)) @ c[n:]
        actions[:, 3:] += grad[:, 2::3].sum(1)[:, None] * scalar + y[:, None] * deriv
    fields[:, 3:] = dipole[:, None] * fields[:, :3]
    actions[:, 3:] += dipole[:, None] * actions[:, :3]
    return fields, actions


def measure(
    folder: Path, tag: str, index: int, output: Path, *, local: bool = False
) -> None:
    """Accumulate raw Gram matrices before choosing a neutral and energy zero."""
    start = perf_counter()
    with (
        np.load(DATA / f"{tag}_product.npz") as d,
        np.load(DATA / f"{tag}_source_probe.npz") as probes,
        np.load(folder / f"{index}.npz") as data,
    ):
        for key in ("seed", "tag"):
            np.testing.assert_equal(d[key], probes[key])
            np.testing.assert_equal(d[key], data[key])
        np.testing.assert_equal(data["stream"], 353 if index < 4 else 359)
        np.testing.assert_equal(data["ends"], d["ends"])
        np.testing.assert_allclose(data["zeros"], d["zeros"], atol=1e-12, rtol=0)
        ends, seed, zeros = d["ends"], int(d["seed"]), d["zeros"]
        weights, scales, center = d["trained"], d["scales"], d["center"]
        c = probes["coefficients"]
        atoms, charges, up = data["atoms"], data["charges"], int(data["spins"][0])
        x, v, w, grad = data["x"], data["v"], data["w"], data["grad"]
        stream, digest = data["stream"], data["digest"]
        np.testing.assert_equal(len(x), 131072)
    n = int(ends[-1])
    width = sum(weights[0].shape) - 1
    start_local = n + 2 * width
    scalar = directional = 0
    if local:
        for same in (False, True) if up > 1 else (False,):
            _, keep = pair_exponents(1.0, same)
            scalar += 2 * int(keep.sum()) * len(atoms)
            directional += len(keep) * len(atoms)
    length = start_local + scalar + directional + 6
    values, actions = np.empty((2, len(x), length))
    values[:, :n] = v[:, 7:]
    actions[:, :n] = w[:, 7:]
    batch = 2048 if local else 8192
    for first in range(0, len(x), batch):
        sl = slice(first, first + batch)
        f = Correlations.radial(x[sl], atoms, charges, up)
        dipole = center - x[sl, :, 2].sum(1)
        np.testing.assert_allclose(v[sl, 7], dipole * v[sl, 0], atol=1e-11, rtol=1e-10)
        np.testing.assert_allclose(
            w[sl, 7], dipole * w[sl, 0] + grad[sl, 2::3, 0].sum(1), atol=1e-8, rtol=1e-8
        )
        for j, col in enumerate((5, 6), 1):
            target = slice(n + (j - 1) * width, n + j * width)
            values[sl, target], actions[sl, target] = f.products(
                v[sl, col] / scales[j],
                w[sl, col] / scales[j],
                grad[sl, :, col] / scales[j],
                weights[j],
            )
        values[sl, -6:], actions[sl, -6:] = neutral_products(
            f, v[sl], w[sl], grad[sl], dipole, weights, c
        )
        if local:
            anchors = [0, 5, 6]
            values[sl, start_local:-6], actions[sl, start_local:-6], count = (
                local_products(
                    x[sl],
                    atoms,
                    charges,
                    up,
                    v[sl][:, anchors] / scales,
                    w[sl][:, anchors] / scales,
                    grad[sl][:, :, anchors] / scales,
                    2,
                )
            )
            np.testing.assert_equal(count, scalar)
    del v, w, grad
    s, t, k = values.T @ values, values.T @ actions, actions.T @ actions
    output.mkdir(exist_ok=True, parents=True)
    np.savez(
        output / f"{index}.npz",
        tag=tag,
        seed=seed,
        ends=ends,
        stream=stream,
        digest=digest,
        zeros=zeros,
        local_ends=[start_local, start_local + scalar, length - 6],
        s=s,
        t=t,
        k=k,
        seconds=perf_counter() - start,
    )
    print(tag, index, length, perf_counter() - start, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=int, choices=range(12))
    parser.add_argument(
        "--local",
        action="store_true",
        help="Include electron-pair scalar and dipole corrections.",
    )
    args = parser.parse_args()
    for i in range(12) if args.index is None else [args.index]:
        measure(args.input, args.tag, i, args.out, local=args.local)
