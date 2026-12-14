# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay optical sphere solutions, gains and full spectra for two response seeds."""

import argparse
from pathlib import Path

import numpy as np
from audit import DATA
from audit_local import means, se
from audit_scatter import Row
from audit_tail import grid_tables, write_grid
from balance_solve import (
    METHODS,
    PENALTY,
    RIDGE,
    ROUNDS,
    WIDTH,
    coefficients,
    statistics,
)
from jaqmc_contrib_lit.exchange import product_weights
from tail_fields import Model


def check_exchange(model: Model) -> int:
    """Return how many products cancel under the second active spin exchange."""
    # In these four-electron benchmarks roles 1 and 3 have the same spin.
    # Their exchange permutes nuclear features and pairs 01/03 and 12/23.
    charges = np.array([4]) if str(model["tag"]).startswith("be") else np.array([3, 1])
    m = len(charges)
    units = product_weights(charges, int(model["degree"]))
    nuclear = units[: 8 * m].reshape(2, 4, m, -1)
    pairs = units[8 * m :]
    symmetric = (nuclear[:, 1] == nuclear[:, 3]).all(axis=(0, 1))
    symmetric &= (pairs[0] == pairs[2]) & (pairs[3] == pairs[5])
    expected = np.tile(symmetric, 1 if m == 1 else 2)
    weights = model["directions"][int(model["radial"]) :]
    np.testing.assert_equal((weights == 0).all(axis=1), expected)
    return int(expected.sum())


def check_fit(model: Model) -> np.ndarray:
    """Verify sampled objectives and constrained optimality in each active block.

    Returns:
        Coefficients of the final constrained correction.
    """
    changes, multipliers = coefficients(model)
    np.testing.assert_allclose(multipliers, model["multipliers"], rtol=2e-5, atol=1e-9)
    z = model["z"]
    for j, (name, correction) in enumerate(zip(METHODS, changes, strict=True)):
        y, sq, optical = statistics(model, correction)
        np.testing.assert_allclose(
            [y, sq, optical], model["metrics"][j], rtol=2e-6, atol=1e-7
        )
        if name in ("same", "parent"):
            continue
        direct = name in ("regularized", "free")
        if not direct:
            gap = (
                (model["norm"] - model["optical"])
                if name != "absolute"
                else np.zeros(len(z))
            )
            np.testing.assert_allclose((y - optical - gap) / y, 0, atol=1e-7)
        penalty = 0 if name in ("absolute", "free", "paired") else PENALTY
        cols = np.flatnonzero(np.any(correction != 0, axis=1))
        a = correction[cols]
        s, t, k = model["grams"][:, cols[:, None], cols]
        rhs = model["rhs"][cols]
        d = model["cross"][cols] - 0.5j * model["source"][cols, None] / z.imag
        normal = (
            k @ a
            - z * (t.T @ a)
            - z.conj() * (t @ a)
            + (abs(z) ** 2 + penalty**2) * (s @ a)
        )
        grad = normal - rhs + multipliers[j] * (s @ a + d)
        scale = np.maximum(1, np.linalg.norm(rhs, axis=0))
        np.testing.assert_allclose(np.linalg.norm(grad, axis=0) / scale, 0, atol=1e-5)
        # Certify the positive curvature branch in the original coordinates.
        for i in range(0, len(z), 128):
            h = (
                k
                - z[i] * t.T
                - z[i].conj() * t
                + (abs(z[i]) ** 2 + penalty**2 + multipliers[j, i]) * s
            )
            np.testing.assert_(np.linalg.eigvalsh((h + h.conj().T) / 2)[0] > -1e-7)
    return changes[-1]


def optical_checks(tag: str, selection: Model, fit: Model, test: Model) -> list[Row]:
    """Return optical gaps and paired changes in intensity and equation error."""
    above = fit["z"].real >= fit["threshold"]
    rows = []
    for i, label in enumerate(("ordinary", "projected")):
        history = means(test["history"][:, i])
        for band, mask in (("all", np.ones_like(above)), ("above", above)):
            obs = history[..., mask]
            reference = obs[:, 0, 0]
            old_gap = obs[:, 0, 0] - obs[:, 0, 2]
            for j, method in enumerate(METHODS):
                y, sq, optical, stationary = obs[:, j].transpose(1, 0, 2)
                gain = 100 * (1 - sq / obs[:, 0, 1]).mean(1)
                change = 100 * (y / reference - 1).mean(1)
                gap = (
                    100
                    * np.linalg.norm(y - optical, axis=1)
                    / np.linalg.norm(y, axis=1)
                )
                increment = (
                    100
                    * np.linalg.norm(y - optical - old_gap, axis=1)
                    / np.linalg.norm(reference, axis=1)
                )
                stationary_gap = (
                    100
                    * np.linalg.norm(y - stationary, axis=1)
                    / np.linalg.norm(y, axis=1)
                )
                first = selection["metrics"][j][:, mask]
                second = fit["metrics"][j][:, mask]
                rows.append(
                    dict(
                        tag=tag,
                        projection=label,
                        band=band,
                        method=method,
                        selection_gain_pct=100
                        * (1 - first[1] / selection["baseline"][mask]).mean(),
                        refit_gain_pct=100
                        * (1 - second[1] / fit["baseline"][mask]).mean(),
                        refit_gap_pct=100
                        * np.linalg.norm(second[0] - second[2])
                        / np.linalg.norm(second[0]),
                        gain_pct=gain[0],
                        gain_se=se(gain),
                        better=(sq[0] < obs[0, 0, 1]).sum(),
                        count=mask.sum(),
                        change_pct=change[0],
                        change_se=se(change),
                        gap_pct=gap[0],
                        gap_se=se(gap),
                        increment_pct=increment[0],
                        increment_se=se(increment),
                        stationary_pct=stationary_gap[0],
                    )
                )
    return rows


def analyze(
    tag: str, folder: Path, tables: dict[str, list[Row]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return curves after independent replay of the space and coefficient fits."""
    records = []
    for suffix in ("_select", "", "_test"):
        with np.load(folder / f"{tag}_balance{suffix}.npz") as d:
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["methods"], METHODS)
            records.append(dict(d))
    selection, fit, test = records
    for key in ("seed", "z", "threshold"):
        for item in (selection, test):
            np.testing.assert_equal(item[key], fit[key])
    np.testing.assert_allclose(fit["z"].imag, 0.003)
    np.testing.assert_equal(selection["digests"], fit["selection_digests"])
    np.testing.assert_equal(selection["directions"], fit["directions"])
    np.testing.assert_equal(selection["pivots"] % 2, 0)
    np.testing.assert_(np.isin(selection["pivots"], selection["grid"]).all())
    np.testing.assert_equal(selection["ridge"], RIDGE)
    with (
        np.load(DATA / f"{tag}_tail.npz") as earlier,
        np.load(DATA / f"{tag}_tail_test.npz") as check,
    ):
        np.testing.assert_equal(fit["digests"], earlier["digests"])
        np.testing.assert_equal(selection["digests"], check["digests"])
        np.testing.assert_allclose(
            fit["metrics"][0, :2], earlier["metrics"][-1], rtol=2e-6
        )
        np.testing.assert_allclose(
            selection["metrics"][0],
            check["history"][:, 0, -1, :3].mean(0) / check["mass"][:, 0, 1].mean(),
            rtol=2e-6,
        )
    hashes = np.r_[
        selection["digests"],
        selection["extra_digests"],
        fit["digests"],
        test["digests"],
    ]
    np.testing.assert_equal(len(set(hashes)), 26)
    same = check_fit(selection)
    np.testing.assert_allclose(same, fit["same"], rtol=2e-6, atol=1e-7)
    check_fit(fit)
    tables["optical"].extend(optical_checks(tag, selection, fit, test))
    cost = dict(
        degree=fit["degree"],
        products=len(fit["directions"]) - int(fit["radial"]),
        exchange_zeros=check_exchange(fit),
        radial=fit["radial"],
        shared=WIDTH * ROUNDS + 1,
        measure_s=selection["integration_s"],
        select_s=selection["seconds"],
        refit_s=fit["seconds"],
        cache_s=test["cache_s"],
        validate_s=test["seconds"],
    )
    return grid_tables(
        tag,
        fit,
        test,
        ("same", "compact", "original_metric", "free", "balanced"),
        cost,
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_grid(args.source, args.out, "balance", METHODS, analyze)
