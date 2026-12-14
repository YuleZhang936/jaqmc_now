# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Audit resolved poles, conditional uncertainties and the entire bound response."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit import DATA
from audit_bound import compare_seeds, summaries, write_tables
from audit_local import TAGS, means, se
from audit_modes import LIH_DIPOLE, LIH_GAP, distance
from audit_partition import Row, be_lines
from jaqmc_contrib_lit.orbital import Ritz
from pole_solve import METHODS, model, solve
from solve_ions import measure
from tail_fields import Model

SHAPES = (
    "original",
    "residue",
    "extracted",
    "updated",
    "normalized",
    "normalized_update",
    "nearest",
)


def remeasure(grams: np.ndarray, initial: Ritz) -> np.ndarray:
    """Return direct and paired estimates on independently measured shapes."""
    count = len(initial.energy)
    blocks = len(SHAPES)
    s, t, k = grams
    n = np.sqrt(s.diagonal()[2:])
    vectors = np.eye(len(s))[:, 2:] / n
    vectors0 = np.tile(vectors[:, :count], (1, blocks))
    delta = vectors - vectors0
    dipole = s[0] @ vectors
    rayleigh = (vectors * (t @ vectors)).sum(0)
    variance = (vectors * (k @ vectors)).sum(0) - rayleigh**2
    np.testing.assert_(np.all(variance > 0))
    energy = np.tile(initial.energy, blocks) + (delta * (t @ (vectors + vectors0))).sum(
        0
    )
    paired = np.tile(initial.dipoles[:, 0], blocks) + s[0] @ delta
    return np.stack(
        (np.sqrt(variance) * 1000, dipole, energy, paired, 2 * energy * paired**2)
    ).reshape(5, blocks, count)


def lines(tag: str, indices: np.ndarray, modes: list[Ritz], test: Model) -> list[Row]:
    """Return conditional line and shape estimates in the projected sector."""
    if tag.startswith("be"):
        reference, strength = be_lines()
    else:
        reference = np.array([LIH_GAP])
        strength = 2 * reference * LIH_DIPOLE**2
    pooled = means(test["moments"])
    held = np.stack([remeasure(g[1] / g[0, 0, 1, 1], modes[0]) for g in pooled])
    rows = []
    for j, idx in enumerate(indices):
        for i, name in enumerate(SHAPES):
            a = held[:, :, i, j]
            row: Row = dict(tag=tag, index=idx + 1, mode=name)
            if name not in ("nearest", "residue"):
                e = modes[i].energy[j]
                d = modes[i].dipoles[j, 0]
                f = 2 * e * d**2
                row.update(ha=e, dipole=d, axial_f=f)
                if idx < len(reference):
                    row.update(
                        reference_ha=reference[idx],
                        reference_f=strength[idx],
                        error_mha=1000 * (e - reference[idx]),
                        f_error_pct=100 * (f / strength[idx] - 1),
                    )
            for key, value in zip(
                ("sigma_mha", "direct_d", "paired_ha", "paired_d", "paired_f"),
                a.T,
                strict=True,
            ):
                row[key] = value[0]
                row[key + "_se"] = se(value)
            change = held[:, 0, i, j] - held[:, 0, 0, j]
            row.update(delta_sigma_mha=change[0], delta_sigma_se=se(change))
            rows.append(row)
    return rows


def progress(tag: str, test: Model, energy: np.ndarray) -> list[Row]:
    """Return directional slopes of the mode residual on the evaluation sample."""
    count = len(energy)
    rows = []
    for i, sector in enumerate(("ordinary", "projected")):
        g = test["moments"][:, i].sum(0)
        s, t, k = g
        basis = np.eye(len(s))[:, 2:] / np.sqrt(s.diagonal()[2:])
        blocks = dict(zip(SHAPES, np.hsplit(basis, len(SHAPES)), strict=True))
        v = blocks["residue"]
        delta = blocks["normalized_update"] - v

        def action(x: np.ndarray) -> np.ndarray:
            return k @ x - ((t + t.T) @ x) * energy + (s @ x) * energy**2

        cost = (v * action(v)).sum(0)
        cross = (delta * action(v)).sum(0)
        change = (delta * action(delta)).sum(0)
        np.testing.assert_(np.all(change > 0))
        for j in range(count):
            rows.append(
                dict(
                    tag=tag,
                    projection=sector,
                    index=j + 1,
                    stationary_step=-cross[j] / change[j],
                    full_step_gain_pct=-100 * (2 * cross[j] + change[j]) / cost[j],
                    best_gain_pct=100 * cross[j] ** 2 / (change[j] * cost[j]),
                    change_norm=np.sqrt(delta[:, j] @ s @ delta[:, j]),
                )
            )
    return rows


def components(tag: str, test: Model, modes: list[Ritz]) -> list[Row]:
    """Return independent checks of the pole and background defects at resonance."""
    rows = []
    z = test["z"]
    for i, (j, poles) in enumerate(((0, modes[1]), (5, modes[3]), (-1, modes[-1]))):
        at = abs(z.real[:, None] - poles.energy).argmin(0)
        data = test["splits"][:, i]
        np.testing.assert_allclose(data[:, 0], data[:, 1:].sum(1), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            data[:, 0], test["history"][:, 1, j, 1][:, at], rtol=1e-6, atol=1e-6
        )
        scaled = means(data) / means(test["mass"][:, 1, 0])[:, None, None]
        np.testing.assert_(np.all(scaled[:, :3] > 0))
        for k, idx in enumerate(at):
            rho, pole, rest = np.sqrt(scaled[:, :3, k]).T
            cross = scaled[:, 3, k]
            rows.append(
                dict(
                    tag=tag,
                    method=METHODS[j],
                    index=k + 1,
                    ha=z[idx].real,
                    rho=rho[0],
                    rho_se=se(rho),
                    pole=pole[0],
                    pole_se=se(pole),
                    remainder=rest[0],
                    remainder_se=se(rest),
                    cross=cross[0],
                    cross_se=se(cross),
                    pole_squared_pct=100 * (pole[0] / rho[0]) ** 2,
                )
            )
    return rows


def replay(tag: str, source: Path, tables: dict[str, list[Row]]) -> Model:
    """Return validation data after checking splits and refitting every readout."""
    with (
        np.load(source / f"{tag}_pole_train.npz") as train,
        np.load(source / f"{tag}_pole_fit.npz") as fit,
        np.load(source / f"{tag}_pole_test.npz") as archive,
        np.load(DATA / f"{tag}_balance.npz") as base,
        np.load(DATA / f"{tag}_bound_test.npz") as old,
    ):
        test = dict(archive)
        for d in (train, fit, test, old):
            np.testing.assert_equal(d["tag"], tag)
            np.testing.assert_equal(d["seed"], base["seed"])
        hashes = np.r_[old["digests"], base["selection_digests"], base["digests"]]
        np.testing.assert_equal(fit["digests"], hashes)
        np.testing.assert_equal(train["digests"], old["digests"])
        np.testing.assert_equal(len(set(np.r_[hashes, test["digests"]])), 32)
        np.testing.assert_equal(train["indices"], fit["indices"])
        np.testing.assert_equal(train["trained"], fit["trained"])
        np.testing.assert_equal(test["methods"], METHODS)
        np.testing.assert_equal(test["z"], fit["z"])
        np.testing.assert_equal(test["z"], old["z"])
        np.testing.assert_allclose(test["z"].imag, 0.003)
        np.testing.assert_equal(fit["pivots"] % 2, 0)
        c, z, g = fit["c"], fit["z"], fit["grams"]
        bare, old_poles = model(tag, c, z)
        np.testing.assert_allclose(bare.energy, train["energy"], rtol=0, atol=1e-13)
        solutions, modes = solve(c, z, bare, old_poles, g)
        test["metrics"] = np.stack([measure(g, y, z) for y in solutions])
        np.testing.assert_allclose(
            test["metrics"], fit["metrics"], rtol=3e-6, atol=1e-6
        )
        for j, corrected in ((0, 4), (3, 5), (7, 8)):
            np.testing.assert_allclose(
                test["metrics"][j, 0], test["metrics"][corrected, 0], rtol=1e-7
            )
            np.testing.assert_allclose(
                g[0, 0] @ (solutions[j] - solutions[corrected]), 0, atol=1e-8
            )
        test["mass"] = test["moments"][:, :, 0, :2, :2].diagonal(axis1=-2, axis2=-1)
        tables["lines"].extend(lines(tag, fit["indices"], modes, test))
        tables["components"].extend(components(tag, test, modes))
        tables["direction"].extend(progress(tag, test, bare.energy))
        loss = train["history"]
        np.testing.assert_(np.isfinite(loss).all() and loss[0] > loss[-1])
        tables["cost"].append(
            dict(
                tag=tag,
                evaluations=len(loss),
                initial=loss[0],
                final=loss[-1],
                train_s=train["seconds"],
                selection_s=fit["selection_s"],
                fit_s=fit["fit_s"],
                validation_s=test["seconds"],
                tangents=len(fit["directions"]),
                retained=fit["directions"].shape[1],
            )
        )
        return test


def windows(system: str, tables: dict[str, list[Row]]) -> None:
    """Compare the same energy windows across both seeds and all methods."""
    tags = (system, system + "_repeat")
    poles = [
        row["ha"]
        for row in tables["lines"]
        if row["tag"] in tags and row["mode"] == "original"
    ]
    centers = np.array(poles).reshape(2, -1).mean(0)
    edges = (centers[:2] + centers[1:3]) / 2
    spectra = [[r for r in tables["spectra"] if r["tag"] == tag] for tag in tags]
    x = np.array([r["ha"] for r in spectra[0]])
    np.testing.assert_equal(x, [r["ha"] for r in spectra[1]])
    refs = ["eight_lines"] if system == "be" else ["t5", "q5"]
    for i, name in enumerate(("first", "second", "upper")):
        mask = np.searchsorted(edges, x) == i
        for method in METHODS:
            a, b = (np.array([r[method] for r in group])[mask] for group in spectra)
            row: Row = dict(
                system=system,
                window=name,
                method=method,
                lo=x[mask][0],
                hi=x[mask][-1],
                seed_difference_pct=200 * np.linalg.norm(a - b) / np.linalg.norm(a + b),
            )
            for ref in refs:
                curve = np.array([r[ref] for r in spectra[0]])[mask]
                row[ref + "_3842_pct"] = distance(a, curve)
                row[ref + "_8453_pct"] = distance(b, curve)
            tables["windows"].append(row)


def audit(source: Path, out: Path) -> None:
    """Write comparable subthreshold tables for both seeds and systems."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    for tag in TAGS:
        test = replay(tag, source, tables)
        curves[tag] = summaries(tag, test, tables, report=METHODS)
        compare_seeds(tag, test, curves, tables)
        print(tag, "checked", flush=True)
    for system in ("be", "lih_polar"):
        windows(system, tables)
    write_tables(out, "pole", tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.out)
