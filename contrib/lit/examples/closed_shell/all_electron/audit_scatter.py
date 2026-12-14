# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recompute the ionic selection, constrained solves and independent spectra."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from audit import DATA
from audit_local import TAGS, means, se
from audit_modes import distance
from audit_partition import band_errors, peaks
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from scatter_solve import BLOCKS, METHODS, PENALTY, coefficients, select

type Row = dict[str, Any]
type Archive = dict[str, np.ndarray]


def ion_results(tag: str, training: Archive, fit: Archive, test: Archive) -> list[Row]:
    """Return validation errors for learned and frozen units at every rank."""
    np.testing.assert_equal(fit["digests"][:4], training["digests"])
    np.testing.assert_equal(
        fit["params"], np.stack((training["initial"], training["trained"]))
    )
    np.testing.assert_equal(len(set(fit["digests"]).union(test["digests"])), 20)
    tune = fit["moments"].mean(0)
    error = np.sqrt(tune[:, 2] / tune[:, 0])
    choice = np.unravel_index(error.argmin(), error.shape)
    np.testing.assert_equal(fit["choice"], choice)
    s, t, k, anchor = means(test["moments"]).transpose(2, 0, 1, 3)
    energy = t / s
    rms = np.sqrt(k / s)
    sigma = np.sqrt(k / s - energy**2)
    overlap = anchor / np.sqrt(s * s[:, :, :1])
    np.testing.assert_allclose(rms[:, 0, :2], rms[:, 1, :2])
    rows = []
    for j in range(2):
        for i in range(0 if j == 0 else 2, error.shape[1]):
            name = (
                ("original", "augmented")[i]
                if i < 2
                else ("independent" if i < 5 else "combined")
            )
            value = rms[:, j, i]
            delta = value - rms[:, 0, 0]
            rows.append(
                dict(
                    tag=tag,
                    weights=("initial", "trained")[j],
                    method=name,
                    rank=fit["ranks"][j, i],
                    cutoff=(1e-8, 1e-10, 1e-12)[(i - 2) % 3] if i >= 2 else np.nan,
                    selected=(j, i) == choice,
                    tune_rms=error[j, i],
                    rms=value[0],
                    rms_se=se(value),
                    change=delta[0],
                    change_se=se(delta),
                    shift=energy[0, j, i],
                    shift_se=se(energy[:, j, i]),
                    sigma=sigma[0, j, i],
                    overlap=overlap[0, j, i],
                )
            )
    return rows


def verify(tag: str, model: Archive, test: Archive) -> int:
    """Return the tuning choice after replaying the small complex systems."""
    for key in ("tag", "seed", "zero", "z", "methods", "choice"):
        np.testing.assert_equal(test[key], model[key])
    np.testing.assert_equal(test["methods"], METHODS)
    np.testing.assert_equal(test["count"], 16384)
    np.testing.assert_allclose(test["boundary"], 50.0)
    z = model["z"]
    np.testing.assert_allclose(z.imag, 0.003)
    np.testing.assert_equal(model["pivots"] % 2, 0)
    np.testing.assert_((z.real[model["pivots"]] >= model["threshold"]).all())
    with (
        np.load(DATA / f"{tag}_resonant_test.npz") as train,
        np.load(DATA / f"{tag}_resonant.npz") as parent,
    ):
        np.testing.assert_equal(
            model["digests"], np.r_[train["digests"], parent["digests"][1]]
        )
        np.testing.assert_equal(z, parent["z"])
        hashes = np.r_[model["digests"], parent["digests"][0], test["digests"]]
        np.testing.assert_equal(len(set(hashes)), 32)
    changes = coefficients(model)
    fit = ReducedDefect(model["grams"], model["rhs"], model["baseline"])
    np.testing.assert_allclose(fit.baseline, model["metrics"][0, 0, 1], rtol=1e-6)
    for i, delta in enumerate(changes[1:], 1):
        cols = np.flatnonzero(np.any(delta != 0, axis=1))
        gain = fit.gain(z, np.arange(len(z)), cols, delta[cols])
        np.testing.assert_allclose(
            gain, (1 - model["metrics"][0, i, 1] / fit.baseline).mean(), atol=1e-6
        )
    scores, choice = select(z, float(model["threshold"]), model["metrics"])
    np.testing.assert_allclose(scores, model["scores"])
    np.testing.assert_equal(choice, model["choice"])
    return choice


def rounds(tag: str, model: Archive) -> list[Row]:
    """Return nested updates and their gains on both tuning pools."""
    z = model["z"]
    above = z.real >= model["threshold"]
    grid = np.arange(len(z))
    fit = ReducedDefect(model["grams"], model["rhs"], model["baseline"])
    base = model["metrics"][:, 0, 1]
    rows = []
    for j, name in enumerate(BLOCKS):
        final = METHODS.index(name if name != "all" else "free")
        np.testing.assert_allclose(
            model["trace"][j, -1], model["metrics"][:, final, 1], rtol=1e-6
        )
        indices = np.flatnonzero(model["labels"] == j)
        for r, squared in enumerate(model["trace"][j]):
            cols = indices[: 12 * (r + 1)]
            a = fit.solve(z, grid, cols, PENALTY)
            gain = 100 * (1 - squared / base)
            np.testing.assert_allclose(
                100 * fit.gain(z, grid, cols, a), gain[0].mean(), atol=1e-5
            )
            extra = 100 * model["bounds"][j, r] / fit.baseline
            rows.append(
                dict(
                    tag=tag,
                    block=name,
                    rank=model["ranks"][j],
                    directions=len(cols),
                    fit_pct=gain[0].mean(),
                    above_fit_pct=gain[0, above].mean(),
                    above_tune_a_pct=gain[1, above].mean(),
                    above_tune_b_pct=gain[2, above].mean(),
                    above_bound_pct=extra[above].mean(),
                )
            )
    return rows


def spectrum(
    tag: str, model: Archive, test: Archive, choice: int
) -> tuple[list[Row], list[Row], np.ndarray]:
    """Return full, interior and exterior diagnostics for all responses."""
    z = model["z"]
    x = z.real
    above = x >= model["threshold"]
    with np.load(DATA / f"{tag}_resonant.npz") as prior:
        centers = prior["energy"][0]
    ground = means(test["mass"][:, 0, 1])
    bands = []
    curves = []
    whole = np.empty((len(test["methods"]), len(z)))
    for p, projection in enumerate(("ordinary", "projected")):
        g = means(test["history"][:, p])
        ext = means(test["exterior"][:, p])
        mass = means(test["mass"][:, p, 0])
        norm = g[:, :, 0] / ground[:, None, None]
        sq = g[:, :, 1]
        np.testing.assert_((sq > 0).all() and (norm > 0).all())
        rho = np.sqrt(sq / mass[:, None, None])
        exterior = ext[:, :, 1][:, :, above].sum(2)
        interior = sq[:, :, above].sum(2) - exterior
        for i, method in enumerate(test["methods"]):
            y = norm[0, i]
            gain = 100 * (1 - sq[:, i] / sq[:, 0])
            change = rho[:, i] - rho[:, 0]
            outer = 100 * (1 - exterior[:, i] / exterior[:, 0])
            inner = 100 * (1 - interior[:, i] / interior[:, 0])
            stat = g[0, i, 3] / ground[0]
            variation = stat - g[0, 0, 3] / ground[0]
            row: Row = dict(
                tag=tag,
                projection=projection,
                method=method,
                selected=i == choice,
                score=model["scores"][1:, i].min(),
                gain_pct=gain[0].mean(),
                gain_se=se(gain.mean(1)),
                above_gain_pct=gain[0, above].mean(),
                above_gain_se=se(gain[:, above].mean(1)),
                above_odd_gain_pct=gain[0, above & (np.arange(len(z)) % 2 == 1)].mean(),
                above_better=int((gain[0, above] > 0).sum()),
                above_count=int(above.sum()),
                better=int((gain[0] > 0).sum()),
                rho=rho[0, i].mean(),
                above_rho=rho[0, i, above].mean(),
                above_change_se=se(change[:, above].mean(1)),
                outside_gain_pct=outer[0],
                outside_gain_se=se(outer),
                inside_gain_pct=inner[0],
                inside_gain_se=se(inner),
                outside_pct=100 * exterior[0, i] / (exterior[0, i] + interior[0, i]),
                outside_lit_pct=100
                * ext[0, i, 0, above].sum()
                / g[0, i, 0, above].sum(),
                shape_pct=distance(y, norm[0, 0]),
                above_shape_pct=distance(y[above], norm[0, 0, above]),
                above_optical_pct=distance(g[0, i, 2, above] / ground[0], y[above]),
                above_stationary_pct=distance(stat[above], y[above]),
                stationary_change_pct=100
                * np.linalg.norm(variation[above])
                / np.linalg.norm(norm[0, 0, above]),
                above_area=np.trapezoid(y[above], x[above]),
                above_factor=np.sqrt(sq[0, i, above].sum() / g[0, i, 0, above].sum())
                / z.imag[0],
                negative_points=int((test["history"][:, p, i, 1] < 0).sum()),
            )
            if i in (0, choice):
                row.update(band_errors(z, y, above, tag))
            for j, key in enumerate(("first", "second", "above")):
                mask = above if j == 2 else abs(x - centers[j]) <= 0.009
                at = np.argmax(np.where(mask, y, -np.inf))
                row.update(
                    {
                        key + "_ha": x[at],
                        key + "_height": y[at],
                        key + "_height_se": se(norm[:, i, at]),
                        key + "_peak_rho": rho[0, i, at],
                        key + "_peak_change": change[0, at],
                        key + "_peak_change_se": se(change[:, at]),
                    }
                )
            bands.append(row)
        if p == 0:
            ordinary = rho[0, [0, choice]]
        else:
            whole = norm[0]
            errors = se(norm[:, choice])
            uncertainty = se(rho[:, choice] - rho[:, 0])
            curves = [
                dict(
                    tag=tag,
                    omega_ha=w,
                    prior_lit=whole[0, j],
                    lit=whole[choice, j],
                    lit_se=errors[j],
                    prior_rho=rho[0, 0, j],
                    rho=rho[0, choice, j],
                    change_se=uncertainty[j],
                    prior_ordinary_rho=ordinary[0, j],
                    ordinary_rho=ordinary[1, j],
                    optical=g[0, choice, 2, j] / ground[0],
                    stationary=g[0, choice, 3, j] / ground[0],
                )
                for j, w in enumerate(x)
            ]
    return bands, curves, whole


def estimates(
    tag: str, test: Archive, choice: int, above: np.ndarray
) -> tuple[list[Row], np.ndarray]:
    """Return three equivalent intensity estimators and their integration noise."""
    g = means(test["history"][:, 1, choice])
    ground = means(test["mass"][:, 0, 1])
    y = g[:, [0, 2, 3]] / ground[:, None, None]
    x = test["z"].real[above]
    rows = []
    for i, name in enumerate(("norm", "optical", "stationary")):
        values = y[:, i, above]
        imax = values[0].argmax()
        maxima = x[values[1:].argmax(1)]
        noise = 100 * np.linalg.norm(se(values)) / np.linalg.norm(values[0])
        rows.append(
            dict(
                tag=tag,
                observable=name,
                above_max_ha=x[imax],
                above_max_height=values[0, imax],
                omit_min_ha=maxima.min(),
                omit_max_ha=maxima.max(),
                above_se_pct=noise,
                above_diff_pct=distance(values[0], y[0, 0, above]),
            )
        )
    return rows, y[0]


def audit(folder: Path, out: Path) -> None:
    """Verify the two stages independently before comparing seeds."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    neutral: set[str] = set()
    ions: set[str] = set()
    for tag in TAGS:
        results = []
        for suffix in ("_train", "_fit", "_held", "", "_test"):
            with np.load(folder / f"{tag}_scatter{suffix}.npz") as archive:
                np.testing.assert_equal(archive["tag"], tag)
                results.append(dict(archive))
        training, fit, held, model, test = results
        for data in (training, fit, held):
            np.testing.assert_equal(data["seed"], model["seed"])
            np.testing.assert_equal(data["zero"], fit["zero"])
        np.testing.assert_equal(fit["choice"], model["ion"])
        tables["ions"].extend(ion_results(tag, training, fit, held))
        ions.update(np.r_[fit["digests"], held["digests"]])
        neutral.update(np.r_[model["digests"], test["digests"]])
        choice = verify(tag, model, test)
        tables["rounds"].extend(rounds(tag, model))
        rows, spectra, y = spectrum(tag, model, test, choice)
        tables["bands"].extend(rows)
        tables["spectra"].extend(spectra)
        tables["peaks"].extend(peaks(tag, model["z"], y[choice]))
        tables["cost"].append(
            dict(
                tag=tag,
                seed=model["seed"],
                units=training["initial"].shape[1],
                evaluations=len(training["history"]),
                ionic_columns=fit["coeff"].shape[1],
                train_s=training["seconds"],
                fit_s=fit["seconds"],
                held_s=held["seconds"],
                frequencies=len(model["z"]),
                raw=len(model["directions"]),
                base=model["base"],
                measure_s=model["measurement_seconds"],
                solve_s=model["seconds"],
                pairs_s=test["sample_seconds"],
                fields_s=test["ionic_seconds"],
                test_s=test["seconds"],
            )
        )
        above = model["z"].real >= model["threshold"]
        checks, signals = estimates(tag, test, choice, above)
        np.testing.assert_equal(signals[0], y[choice])
        tables["estimates"].extend(checks)
        curves[tag] = np.vstack((y, signals))
        if tag.endswith("_repeat"):
            first = curves[tag.removesuffix("_repeat")]
            mid = (first + curves[tag]) / 2
            diff = first - curves[tag]
            for i, method in enumerate((*METHODS, "selected", "optical", "stationary")):
                tables["seeds"].append(
                    dict(
                        system=tag.split("_")[0],
                        method=method,
                        all_pct=100 * np.linalg.norm(diff[i]) / np.linalg.norm(mid[i]),
                        above_pct=100
                        * np.linalg.norm(diff[i, above])
                        / np.linalg.norm(mid[i, above]),
                    )
                )
        print(
            tag,
            METHODS[choice],
            rows[len(METHODS) + choice]["above_gain_pct"],
            flush=True,
        )
    np.testing.assert_equal(len(ions), 20 * len(TAGS))
    np.testing.assert_equal(len(neutral), 24 * len(TAGS))
    out.mkdir(exist_ok=True, parents=True)
    for key, table in tables.items():
        with (out / f"scatter_{key}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for item in table for k in item)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.out)
