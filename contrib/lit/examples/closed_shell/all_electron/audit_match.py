# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay the matched LIT response and audit its independent measurements."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se
from audit_partition import peaks
from audit_scatter import Archive, Row, estimates, spectrum
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from match_solve import METHODS, PENALTY, WIDTH, replay
from scatter_solve import select


def check(tag: str, model: Archive, test: Archive, ion: Archive) -> None:
    """Check data splits, frequency grids and archive reconstruction."""
    for key in ("tag", "seed", "zero", "methods", "z"):
        np.testing.assert_equal(model[key], test[key])
    with (
        np.load(DATA / f"{tag}_scatter.npz") as old,
        np.load(DATA / f"{tag}_scatter_test.npz") as recent,
        np.load(DATA / f"{tag}_scatter_fit.npz") as fit,
    ):
        for key in ("tag", "seed", "zero", "threshold", "ion", "digests", "z"):
            np.testing.assert_equal(model[key], old[key])
        np.testing.assert_equal(ion["digests"], fit["digests"][:8])
        np.testing.assert_equal(
            len(set(np.r_[old["digests"], recent["digests"], test["digests"]])), 32
        )
    np.testing.assert_equal(model["methods"], METHODS)
    np.testing.assert_equal(model["ion_threshold"], ion["energy"])
    np.testing.assert_equal(model["tag"], tag)
    np.testing.assert_equal(model["pivots"] % 2, 0)
    np.testing.assert_equal(test["count"], 16384)
    np.testing.assert_equal(test["boundary"], 50)
    z = model["z"]
    np.testing.assert_allclose(z.imag, 0.003)
    np.testing.assert_equal(model["energy"].size, (model["sigma"] < 0.55).sum())
    np.testing.assert_allclose(model["baseline"], model["metrics"][0, -2, 1], rtol=1e-8)
    matched, refined = replay(model)
    np.testing.assert_(np.isfinite(refined).all())
    fit = ReducedDefect(model["grams"], model["rhs"], model["baseline"])
    delta = fit.solve(z, np.arange(len(z)), np.arange(len(fit.rhs)), PENALTY)
    np.testing.assert_allclose(
        refined - matched, model["directions"] @ delta, atol=1e-9
    )
    # Compare a reconstructed Ritz norm to the raw spectral sum in its own metric.
    a = model["dipole"][:, None] / (model["energy"][:, None] - z)
    weighted = np.hypot(1, model["energy"])[:, None] * a
    r = model["rotation"]
    np.testing.assert_allclose(r.T @ r, np.eye(r.shape[1]), atol=1e-10)
    compressed = r @ (r.T @ weighted)
    err = np.linalg.norm(compressed - weighted, axis=0) / np.linalg.norm(
        weighted, axis=0
    )
    np.testing.assert_(err.max() < 1e-8)
    np.testing.assert_allclose(
        (abs(compressed / np.hypot(1, model["energy"])[:, None]) ** 2).sum(0),
        (abs(a) ** 2).sum(0),
        rtol=1e-7,
    )


def iterations(tag: str, model: Archive) -> list[Row]:
    """Return reductions in the sampled residual from each shared expansion."""
    z = model["z"]
    above = z.real >= model["threshold"]
    fit = ReducedDefect(model["grams"], model["rhs"], model["baseline"])
    rows = []
    grid = np.arange(len(z))
    for i, bound in enumerate(model["bounds"]):
        cols = np.arange(WIDTH * (i + 1))
        a = fit.solve(z, grid, cols, PENALTY)
        change = (
            2 * fit.rhs[cols] - (fit.normal(z, cols, 0) @ a.T[..., None])[:, :, 0].T
        )
        gain = (a.conj() * change).sum(0).real
        sq = fit.baseline - gain
        rows.append(
            dict(
                tag=tag,
                directions=len(cols),
                gain_pct=100 * np.mean(gain / fit.baseline),
                above_gain_pct=100 * np.mean(gain[above] / fit.baseline[above]),
                above_bound_pct=100 * np.mean(bound[above] / fit.baseline[above]),
            )
        )
    np.testing.assert_allclose(sq, model["metrics"][0, -1, 1], rtol=1e-6)
    return rows


def consistency(test: Archive, above: np.ndarray, bands: list[Row]) -> None:
    """Report normalized violations of the two-shift identity at a one-width lag."""
    lag = int(test["lag"])
    z = test["z"]
    np.testing.assert_allclose(z[lag:] - z[:-lag], z[:-lag].imag, atol=1e-14)
    norm = means(test["history"][:, 1, :, 0])
    error = means(test["closure"])
    factor = np.sqrt(norm[:, :, :-lag] * norm[:, :, lag:])
    pointwise = 100 * abs(error) / factor
    for i, row in enumerate(bands[len(METHODS) :]):
        rms = np.sqrt(np.mean(pointwise[:, i, above[:-lag]] ** 2, axis=1))
        row.update(above_cross_pct=rms[0], above_cross_se=se(rms))


def sum_rules(
    tag: str, model: Archive, test: Archive, source: Archive
) -> tuple[list[Row], list[Row]]:
    """Return mass, energy-weighted strength and experimental feature checks."""
    for key in ("tag", "seed", "digests"):
        np.testing.assert_equal(source[key], test[key])
    np.testing.assert_allclose(
        source["history"][:, :, 0], test["mass"][:, :, 0], rtol=1e-10
    )
    energy = np.r_[model["pole_energy"], model["energy"]]
    dipole = np.r_[model["pole_dipole"], model["dipole"]]
    np.testing.assert_((energy > 0).all())
    strength = 2 * energy * dipole**2
    z = model["z"]
    x = z.real
    band = (energy >= x.min()) & (energy <= x.max())
    rows = []
    ground = means(test["mass"][:, 0, 1])
    for i, label in enumerate(("ordinary", "projected")):
        moment = means(source["history"][:, i]) / ground[:, None]
        rows.append(
            dict(
                tag=tag,
                projection=label,
                source=moment[0, 0],
                source_se=se(moment[:, 0]),
                source_f=moment[0, 1],
                source_f_se=se(moment[:, 1]),
                pole_mass=dipole @ dipole,
                pole_f=strength.sum(),
                in_band_f=strength[band].sum(),
                mass_pct=100 * dipole @ dipole / moment[0, 0],
                strength_pct=100 * strength.sum() / moment[0, 1],
            )
        )
    markers = []
    if tag.startswith("be"):
        density = z.imag / np.pi * (abs(1 / (energy - z[:, None])) ** 2 @ strength)
        data = means(test["history"][:, 1, :, 0]) / ground[:, None, None]
        for i, (peak, dip) in enumerate(PAIRS[:2]):
            mask = (x >= (model["threshold"] if i == 0 else PAIRS[i - 1, 1])) & (
                x <= dip
            )
            at = x[np.argmax(np.where(mask, density, -np.inf))]
            for j in (0, len(METHODS) - 1):
                y = data[:, j]
                maxima = x[np.argmax(np.where(mask, y, -np.inf), axis=1)]
                a, b = np.stack([np.interp([peak, dip], x, curve) for curve in y]).T
                drop = 100 * (1 - b / a)
                markers.append(
                    dict(
                        tag=tag,
                        method=METHODS[j],
                        line=i + 3,
                        absorption=peak,
                        transmission=dip,
                        lit_max_ha=maxima[0],
                        delta_mha=1000 * (maxima[0] - peak),
                        omit_low=maxima[1:].min(),
                        omit_high=maxima[1:].max(),
                        drop_pct=drop[0],
                        drop_se=se(drop),
                        pole_density_max_ha=at if j else None,
                    )
                )
    return rows, markers


def peak_checks(tag: str, test: Archive, *, method: str = "refined") -> list[Row]:
    """Return peaks, delete-one support and nearby optical or stationary maxima."""
    z = test["z"]
    chosen = list(test["methods"]).index(method)
    data = (
        means(test["history"][:, 1, chosen])
        / means(test["mass"][:, 0, 1])[:, None, None]
    )
    candidates = [peaks(tag, z, y) for y in data[:, 0]]
    signals = [peaks(tag, z, y) for y in data[0, 2:]]
    rows = candidates[0]
    for row in rows:
        at = np.argmin(abs(z.real - row["ha"]))
        support = []
        for options in (*candidates[1:], *signals):
            close = [
                p for p in options if abs(p["ha"] - row["ha"]) <= z.imag[at] + 1e-12
            ]
            nearest = (
                min(close, key=lambda p: abs(p["ha"] - row["ha"]))["ha"]
                if close
                else None
            )
            support.append(nearest)
        keep = [x for x in support[:-2] if x is not None]
        row.update(
            height_se=se(data[:, 0, at]),
            omit_count=len(keep),
            omit_min_ha=min(keep, default=None),
            omit_max_ha=max(keep, default=None),
            optical_ha=support[-2],
            stationary_ha=support[-1],
        )
    return rows


def audit(source: Path, output: Path) -> None:
    """Write the full grid, ablations, convergence, errors and costs."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    hashes: set[str] = set()
    chosen = METHODS.index("refined")
    for tag in TAGS:
        with (
            np.load(source / f"{tag}_match.npz") as fitted,
            np.load(source / f"{tag}_match_test.npz") as held,
            np.load(source / f"{tag}_match_ion.npz") as channel,
        ):
            model, test, ion = dict(fitted), dict(held), dict(channel)
        check(tag, model, test, ion)
        with np.load(source / f"{tag}_match_sum.npz") as raw:
            moments, markers = sum_rules(tag, model, test, dict(raw))
        tables["moments"].extend(moments)
        if markers:
            tables["markers"].extend(markers)
        hashes.update(test["digests"])
        z = model["z"]
        above = z.real >= model["threshold"]
        # Descriptive scores for the predeclared comparisons, never used on the test.
        model["scores"], _ = select(z, float(model["threshold"]), model["metrics"])
        bands, grid, y = spectrum(tag, model, test, chosen)
        consistency(test, above, bands)
        checks, signals = estimates(tag, test, chosen, above)
        tables["bands"].extend(bands)
        tables["spectra"].extend(grid)
        tables["estimates"].extend(checks)
        tables["peaks"].extend(peak_checks(tag, test))
        tables["rounds"].extend(iterations(tag, model))
        tables["cost"].append(
            dict(
                tag=tag,
                seed=model["seed"],
                raw=len(model["fields"]),
                screened=len(model["sigma"]),
                matched=model["exterior"],
                rank=len(model["energy"]),
                compressed=model["rotation"].shape[1],
                compression_error=model["error"],
                shifts=len(z),
                ion_s=ion["seconds"],
                fit_s=model["seconds"],
                pairs_s=test["sample_seconds"],
                fields_s=test["fields_seconds"],
                test_s=test["seconds"],
            )
        )
        curves[tag] = np.vstack((y, signals[1:]))
        if tag.endswith("_repeat"):
            prev = curves[tag.removesuffix("_repeat")]
            diff = prev - curves[tag]
            midpoint = (prev + curves[tag]) * 0.5
            for i, method in enumerate((*METHODS, "optical", "stationary")):
                first, second = prev[i, above], curves[tag][i, above]
                x = z.real[above]
                tables["seeds"].append(
                    dict(
                        system=tag.split("_")[0],
                        method=method,
                        all_pct=100
                        * np.linalg.norm(diff[i])
                        / np.linalg.norm(midpoint[i]),
                        above_pct=100
                        * np.linalg.norm(diff[i, above])
                        / np.linalg.norm(midpoint[i, above]),
                        above_max_gap_mha=1000
                        * abs(x[first.argmax()] - x[second.argmax()]),
                        above_height_diff_pct=200
                        * abs(first.max() - second.max())
                        / (first.max() + second.max()),
                    )
                )
        print(tag, bands[-1]["above_gain_pct"], bands[-1]["above_rho"], flush=True)
    np.testing.assert_equal(len(hashes), 8 * len(TAGS))
    output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (output / f"match_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.out)
