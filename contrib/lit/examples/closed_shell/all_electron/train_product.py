# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Train correlation layers on cached derivatives, then form paired moments."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit import DATA
from jaqmc_contrib_lit.product_response import Correlations, ProductFit
from scipy.optimize import minimize


def train(folder: Path, source: Path, output: Path) -> None:
    """Train the three layers on a fitting subset and store their moment matrices.

    Raises:
        RuntimeError: The nonlinear optimizer fails before its iteration limit.
    """
    start = perf_counter()
    with np.load(folder / "0.npz") as d:
        tag = str(d["tag"])
        seed = int(d["seed"])
        ends = d["ends"]
        atoms, charges, up = d["atoms"], d["charges"], int(d["spins"][0])
        zeros, z, mix = d["zeros"], d["z"], d["mix"]
        count = 32768
        x = d["x"][:count]
        v, w = d["v"][:, :7].copy(), d["w"][:, :7].copy()
        grad = d["grad"][:count]
    with np.load(source / f"{tag}_joint.npz") as prior:
        center = float(prior["center"] + prior["offsets"][1])
        np.testing.assert_equal(prior["seed"], seed)
    features = Correlations.radial(x, atoms, charges, up)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(317,)))
    initial, trained, losses = [], [], []
    anchors = (0, 5, 6)
    scales = np.linalg.norm(v[:, anchors], axis=0)
    energy = (v[:, anchors] * w[:, anchors]).sum(0) / scales**2
    width = 32
    linear = features.value.shape[1] - 1
    for i, column in enumerate(anchors):
        fit = ProductFit(
            features,
            v[:count, column],
            w[:count, column],
            grad[:, :, column],
            energy[i],
        )
        p = rng.normal(0, 0.7, (linear + 1, width))
        p[-1] = rng.uniform(-np.pi, np.pi, width)
        initial.append(p)
        trace = [fit.objective(p.ravel())[0]]

        def record(intermediate_result: object) -> None:
            trace.append(float(getattr(intermediate_result, "fun")))

        result = minimize(
            fit.objective,
            p.ravel(),
            jac=True,
            method="L-BFGS-B",
            callback=record,
            options={"maxiter": 80},
        )
        if not result.success and result.status != 1:
            raise RuntimeError(str(result.message))
        trained.append(result.x.reshape(p.shape))
        losses.append(np.pad(trace, (0, 81 - len(trace)), mode="edge"))
        print(
            tag,
            "column",
            column,
            trace[0],
            trace[-1],
            perf_counter() - start,
            flush=True,
        )
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / "training.npz",
        tag=tag,
        seed=seed,
        ends=ends,
        scales=scales,
        initial=initial,
        trained=trained,
        loss=losses,
        energy=energy,
        center=center,
        mix=mix,
        zeros=zeros,
        z=z,
        linear=linear,
        count=count,
        train_seconds=perf_counter() - start,
    )
    for group in range(7):
        with np.load(folder / f"{group}.npz") as d:
            np.testing.assert_equal(str(d["tag"]), tag)
            np.testing.assert_equal(d["ends"], ends)
            np.testing.assert_equal(d["seed"], seed)
            digest = str(d["digest"])
            x, v, w, grad = d["x"], d["v"], d["w"], d["grad"]
        # Order after the parent is linear, initial and trained for each
        # response, then the ground and its dipole variations, then probes.
        length = ends[-1] + 2 * (linear + 2 * width) + 2 * (1 + linear + width) + 6
        values, actions = np.empty((2, len(x), length))
        for offset in range(0, len(x), 8192):
            sl = slice(offset, offset + 8192)
            f = Correlations.radial(x[sl], atoms, charges, up)
            blocks = [(v[sl, 7:], w[sl, 7:])]
            for j, col in enumerate(anchors[1:], 1):
                weights = np.column_stack((initial[j], trained[j]))
                blocks.append(
                    f.products(
                        v[sl, col] / scales[j],
                        w[sl, col] / scales[j],
                        grad[sl, :, col] / scales[j],
                        weights,
                    )
                )
            dg = grad[sl, :, 0]
            dphi = dg * (center - x[sl, :, 2].sum(1))[:, None]
            dphi[:, 2::3] -= v[sl, 0:1]
            for col, gradient in ((0, dg), (7, dphi)):
                blocks.extend(
                    (
                        (v[sl, col : col + 1], w[sl, col : col + 1]),
                        f.products(v[sl, col], w[sl, col], gradient, trained[0]),
                    )
                )
            blocks.append((v[sl, 1:7], w[sl, 1:7]))
            values[sl], actions[sl] = (
                np.column_stack(b) for b in zip(*blocks, strict=True)
            )
        u = v[:, 3:5] + 1j * v[:, 5:7]
        a = w[:, 3:5] + 1j * w[:, 5:7]
        sq = abs(a - z * u - v[:, 7:8]) ** 2
        idx = np.argsort(sq[:, 0])[-64:][::-1]
        sq_stats = np.stack((sq.sum(0), sq.max(0), np.sort(sq, axis=0)[-64:].sum(0)))
        del v, w, grad
        s = values.T @ values
        t = values.T @ actions
        k = actions.T @ actions
        np.savez(
            output / f"{group}.npz",
            s=s,
            t=t,
            k=k,
            tag=tag,
            digest=digest,
            seconds=perf_counter() - start,
            sq_stats=sq_stats,
            top_coordinates=x[idx],
            top_values=values[idx, -6:],
            top_actions=actions[idx, -6:],
            top_source=values[idx, 0],
        )
        print(tag, group, length, perf_counter() - start, flush=True)
        del values, actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train(args.input, args.source, args.out)
