# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Recheck ionic fits, nested continuum solves and held-out spatial error budgets."""

import argparse
import csv
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
from absorption import PAIRS
from audit import DATA
from audit_local import TAGS, means, se
from audit_match import peak_checks
from audit_modes import distance
from audit_partition import band_errors, partial
from audit_scatter import Row, estimates
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from tail_fields import Model
from tail_ion import RIDGES
from tail_relax import VARIANTS
from tail_solve import BLOCKS, METHODS, ROUNDS, WIDTH, increments
from tail_validate import REGIONS


def ionic(tag: str, ion: Model, aligned: Model, stress: Model) -> list[Row]:
    """Return neural controls, products and a paired comparison on the old proposal."""
    np.testing.assert_equal(ion["ridges"], RIDGES)
    hashes = np.r_[ion["digests"], aligned["digests"], stress["digests"]]
    np.testing.assert_equal(len(set(hashes)), 44)
    train = ion["moments"][:4].mean(0)
    tune = np.sqrt(train[2] / train[0])
    choice = int(tune.argmin())
    np.testing.assert_equal(ion["choice"], choice)
    np.testing.assert_equal(aligned["choice"], choice)
    np.testing.assert_equal(stress["choice"], choice)
    s, t, k, _ = means(ion["moments"][4:]).transpose(1, 0, 2)
    rms = 1000 * np.sqrt(k / s)
    rows = []
    broad_s, broad_t, broad_k = means(stress["moments"]).transpose(1, 0, 2)
    broad = 1000 * np.sqrt(broad_k / broad_s)
    shares = 100 * stress["splits"].sum(0) / stress["moments"][:, 2, choice].sum()
    for i, u in enumerate(rms.T):
        rows.append(
            dict(
                tag=tag,
                proposal="contacts",
                basis="old_neural"
                if not i
                else "neural"
                if i <= len(RIDGES)
                else "products",
                ridge=RIDGES[(i - 1) % len(RIDGES)] if i else None,
                selected=i == choice,
                train_mha=1000 * ion["rms"][i],
                tune_mha=1000 * tune[i],
                rms_mha=u[0],
                rms_se=se(u),
                shift_mha=1000 * t[0, i] / s[0, i],
                broad_mha=broad[0, i],
                broad_se=se(broad[:, i]),
                broad_shift_mha=1000 * broad_t[0, i] / broad_s[0, i],
                two_far_pct=shares[0] if i == choice else None,
                top_ten_pct=shares[1] if i == choice else None,
            )
        )
    grams = aligned["grams"]
    mass = grams[:8, 0].mean(0)
    np.testing.assert_allclose(mass[0, 1] / mass[1, 1], aligned["scale"])
    g = means(grams[8:])
    s, t, k = g.diagonal(axis1=-2, axis2=-1).transpose(1, 0, 2)
    overlap = g[:, 0, 0, 1] / np.sqrt(s[:, 0] * s[:, 1])
    rms = 1000 * np.sqrt(k / s)
    with (
        np.load(DATA / f"{tag}_scatter_held.npz") as held,
        np.load(DATA / f"{tag}_scatter_fit.npz") as old,
    ):
        np.testing.assert_equal(
            aligned["digests"], np.r_[old["digests"][:8], held["digests"]]
        )
        a, b = old["choice"]
        np.testing.assert_allclose(
            grams[8:, :, 0, 0], held["moments"][:, a, :3, b], rtol=2e-7, atol=1e-8
        )
    for j, name in enumerate(("old_ion", "selected")):
        rows.append(
            dict(
                tag=tag,
                proposal="original",
                basis=name,
                rms_mha=rms[0, j],
                rms_se=se(rms[:, j]),
                shift_mha=1000 * t[0, j] / s[0, j],
                overlap=overlap[0],
                change_se=se(rms[:, j] - rms[:, 0]),
            )
        )
    return rows


def replay(tag: str, fit: Model, test: Model) -> None:
    """Check sample separation and recompute every squared training residual."""
    with (
        np.load(DATA / f"{tag}_drive_read_test.npz") as ref,
        np.load(DATA / f"{tag}_drive.npz") as initial,
        np.load(DATA / f"{tag}_drive_read.npz") as read,
    ):
        np.testing.assert_equal(ref["digests"], fit["digests"])
        hashes = np.r_[
            fit["digests"], test["digests"], initial["digests"], read["readout_digests"]
        ]
        np.testing.assert_equal(len(set(hashes)), 32)
        at = list(ref["methods"]).index("trained")
        ref_data = ref["history"][:, 0, at, :2].mean(0) / ref["mass"][:, 0, 1].mean()
        np.testing.assert_allclose(ref_data, fit["metrics"][0], rtol=1e-6, atol=1e-7)
    z = fit["z"]
    np.testing.assert_equal(z, test["z"])
    np.testing.assert_equal(fit["threshold"], test["threshold"])
    np.testing.assert_allclose(z.imag, 0.003)
    np.testing.assert_equal(fit["pivots"] % 2, 0)
    np.testing.assert_((z[fit["pivots"]].real >= fit["threshold"]).all())
    np.testing.assert_equal(
        fit["labels"], np.repeat(np.arange(len(BLOCKS)), ROUNDS * WIDTH)
    )
    for item in (fit, test):
        np.testing.assert_equal(item["methods"], METHODS)
    problem = ReducedDefect(fit["grams"], fit["rhs"], fit["baseline"])
    for j, a in enumerate(increments(fit)):
        cols = np.flatnonzero(np.any(a != 0, axis=1))
        if len(cols):
            normal = problem.normal(z, cols, 0)
            diff = 2 * problem.rhs[cols] - (normal @ a[cols].T[..., None])[:, :, 0].T
            decrease = (a[cols].conj() * diff).sum(0).real
            np.testing.assert_allclose(
                problem.baseline - decrease, fit["metrics"][j, 1], rtol=1e-6, atol=1e-7
            )


def regions(
    tag: str, test: Model, above: np.ndarray, controls: tuple[str, ...]
) -> list[Row]:
    """Return paired changes in each spatial region and check the total."""
    np.testing.assert_equal(test["regions"], REGIONS)
    parts = test["splits"]
    data = test["history"][:, :, :, :2]
    np.testing.assert_allclose(
        parts.sum(1),
        np.concatenate(
            (
                data[..., test["low"]],
                data[..., above].mean(-1, keepdims=True),
                data.mean(-1, keepdims=True),
            ),
            axis=-1,
        ),
        rtol=3e-6,
        atol=1e-6,
    )
    rows = []
    for i, name in enumerate(("ordinary", "projected")):
        for j, band in enumerate(("first", "second", "above", "all")):
            x = means(parts[:, :, i, :, 1, j])
            for k, r in enumerate(REGIONS):
                for method in controls:
                    at = list(test["methods"]).index(method)
                    gain = 100 * (1 - x[:, k, at] / x[:, k, 0])
                    rows.append(
                        dict(
                            tag=tag,
                            projection=name,
                            band=band,
                            region=r,
                            method=method,
                            parent_share=100 * x[0, k, 0] / x[0, :, 0].sum(),
                            share=100 * x[0, k, at] / x[0, :, at].sum(),
                            gain_pct=gain[0],
                            gain_se=se(gain),
                        )
                    )
    return rows


def bands(tag: str, fit: Model, test: Model, above: np.ndarray) -> list[Row]:
    """Return improvements in the full equation and changes in the measured norm."""
    z = test["z"]
    rows = []
    first, second = test["low"]
    for i, label in enumerate(("ordinary", "projected")):
        obs = means(test["history"][:, i])
        mass = means(test["mass"][:, i, 0])
        sq = obs[:, :, 1]
        norm = obs[:, :, 0] / means(test["mass"][:, 0, 1])[:, None, None]
        np.testing.assert_((sq > 0).all() and (norm > 0).all())
        rho = np.sqrt(sq / mass[:, None, None])
        for j, method in enumerate(test["methods"]):
            gain = 100 * (1 - sq[:, j] / sq[:, 0])
            high = gain[:, above].mean(1)
            change = norm[0, j]
            aggregate = 100 * (1 - sq[:, j, above].sum(1) / sq[:, 0, above].sum(1))
            row: Row = dict(
                tag=tag,
                projection=label,
                method=method,
                fit_above_gain=100
                * (1 - fit["metrics"][j, 1, above] / fit["baseline"][above]).mean(),
                gain_pct=gain[0].mean(),
                gain_se=se(gain.mean(1)),
                first_rho=rho[0, j, first],
                first_se=se(rho[:, j, first]),
                second_rho=rho[0, j, second],
                above_rho=rho[0, j, above].mean(),
                above_gain_pct=high[0],
                above_se=se(high),
                above_sum_gain=aggregate[0],
                above_sum_se=se(aggregate),
                above_odd_pct=gain[0, above & (np.arange(len(z)) % 2 == 1)].mean(),
                above_better=(gain[0, above] > 0).sum(),
                above_count=above.sum(),
                curve_change_pct=distance(change, norm[0, 0]),
                above_change_pct=distance(change[above], norm[0, 0, above]),
                above_error_bound=np.sqrt(
                    sq[0, j, above].sum() / obs[0, j, 0, above].sum()
                )
                / z.imag[0],
            )
            if i:
                cross = abs(means(test["closure"][:, j])) / np.sqrt(
                    obs[:, j, 0, :-12] * obs[:, j, 0, 12:]
                )
                rms = 100 * np.sqrt(np.mean(cross[:, above[:-12]] ** 2, axis=1))
                row.update(
                    above_cross_pct=rms[0],
                    above_cross_se=se(rms),
                    **band_errors(z, change, above, tag),
                )
            rows.append(row)
    return rows


def relaxation(tag: str, fit: Model, test: Model, probe: Model) -> list[Row]:
    """Return intensity and residual changes after relaxing the joint fit."""
    np.testing.assert_equal(probe["methods"], VARIANTS)
    np.testing.assert_equal(probe["digests"], test["digests"])
    idx = probe["chosen"]
    np.testing.assert_equal(idx[:2], test["low"])
    np.testing.assert_((test["z"].real[idx[2:]] >= fit["threshold"]).all())
    np.testing.assert_equal(len(set(idx)), 15)
    control = [METHODS.index(v) for v in VARIANTS[:2]]
    np.testing.assert_allclose(
        probe["history"][:, :, :2],
        test["history"][:, :, control][..., idx],
        rtol=2e-6,
        atol=1e-6,
    )
    training = probe["fit"]
    np.testing.assert_allclose(
        training[:2], fit["metrics"][control][..., idx], rtol=2e-6
    )
    np.testing.assert_(np.all(np.diff(training[:, 1], axis=0) <= 1e-7 * training[0, 1]))
    rows = []
    for i, projection in enumerate(("ordinary", "projected")):
        data = means(probe["history"][:, i])
        mass = means(test["mass"][:, i, 0])
        for band, sl in (
            ("first", slice(0, 1)),
            ("second", slice(1, 2)),
            ("above", slice(2, None)),
        ):
            for j, method in enumerate(VARIANTS):
                norm, sq, optical, _ = data[:, j, :, sl].transpose(1, 0, 2)
                gain = 100 * (1 - sq / data[:, 0, 1, sl]).mean(1)
                change = 100 * (norm / data[:, 0, 0, sl] - 1).mean(1)
                discrepancy = (
                    100
                    * np.linalg.norm(optical - norm, axis=1)
                    / np.linalg.norm(norm, axis=1)
                )
                rows.append(
                    dict(
                        tag=tag,
                        projection=projection,
                        band=band,
                        method=method,
                        fit_gain_pct=100
                        * (1 - training[j, 1, sl] / training[0, 1, sl]).mean(),
                        gain_pct=gain[0],
                        gain_se=se(gain),
                        rho=np.sqrt(sq[0] / mass[0]).mean(),
                        height_change_pct=change[0],
                        height_change_se=se(change),
                        optical_gap_pct=discrepancy[0],
                        optical_gap_se=se(discrepancy),
                    )
                )
    return rows


def analyze(
    tag: str, folder: Path, tables: dict[str, list[Row]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return each projected curve and collect its paired diagnostics."""
    records = []
    for suffix in ("_ion", "_align", "_stress", "", "_test", "_relax"):
        with np.load(folder / f"{tag}_tail{suffix}.npz") as d:
            np.testing.assert_equal(d["tag"], tag)
            records.append(dict(d))
    ion, aligned, stress, fit, test, probe = records
    for f in records:
        np.testing.assert_equal(f["seed"], fit["seed"])
    tables["ions"].extend(ionic(tag, ion, aligned, stress))
    replay(tag, fit, test)
    tables["relax"].extend(relaxation(tag, fit, test, probe))
    cost = dict(
        ion_degree=ion["degree"],
        ion_size=len(ion["coeff"]),
        ion_s=ion["seconds"],
        align_s=aligned["seconds"],
        stress_s=stress["seconds"],
        radial_columns=len(fit["directions"]) // 2,
        rank=fit["ranks"][1],
        shared=WIDTH * ROUNDS,
        measure_s=fit["measurement_seconds"],
        solve_s=fit["seconds"],
        cache_s=test["cache_s"],
        validation_s=test["seconds"],
        relaxation_s=probe["seconds"],
    )
    return grid_tables(tag, fit, test, ("radial", "joint", "ion"), cost, tables)


def grid_tables(
    tag: str,
    fit: Model,
    test: Model,
    controls: tuple[str, ...],
    cost: Row,
    tables: dict[str, list[Row]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return projected spectra and collect common full-equation diagnostics."""
    methods = list(test["methods"])
    z = test["z"]
    x = z.real
    above = x >= fit["threshold"]
    np.testing.assert_allclose(z[12:] - z[:-12], z.imag[0], atol=1e-12)
    tables["regions"].extend(regions(tag, test, above, controls))
    band = bands(tag, fit, test, above)
    tables["bands"].extend(band)
    checks, _ = estimates(tag, test, len(methods) - 1, above)
    tables["estimates"].extend(checks)
    tables["peaks"].extend(peak_checks(tag, test, method=methods[-1]))
    projected = means(test["history"][:, 1])
    ground = means(test["mass"][:, 0, 1])
    norm = projected[:, :, 0] / ground[:, None, None]
    raw = projected[:, :, 1]
    rho = np.sqrt(raw / means(test["mass"][:, 1, 0])[:, None, None])
    delta = means(test["delta"]) / ground[:, None]
    ratio = np.sqrt(delta[:, above].sum(1) / norm[:, 0, above].sum(1))
    tables["cost"].append(
        dict(
            tag=tag,
            seed=fit["seed"],
            **cost,
            above_displacement_pct=100 * ratio[0],
            above_displacement_se=100 * se(ratio),
        )
    )
    if tag.startswith("be"):
        for j, (peak, dip) in enumerate(PAIRS[:2]):
            mask = (x >= (fit["threshold"] if not j else PAIRS[j - 1, 1])) & (x <= dip)
            for method in ("parent", methods[-1]):
                y = norm[0, methods.index(method), mask]
                ha = x[mask][y.argmax()]
                tables["markers"].append(
                    dict(
                        tag=tag,
                        method=method,
                        absorption=peak,
                        maximum=ha,
                        delta_mha=1000 * (ha - peak),
                        height=y.max(),
                    )
                )
        ref = partial(z)
    else:
        ref = np.full(len(z), np.nan)
    errors = se(norm[:, -1])
    change = 100 * (1 - raw[:, -1] / raw[:, 0])
    noise = se(change)
    for j, omega in enumerate(x):
        tables["spectra"].append(
            dict(
                tag=tag,
                ha=omega,
                previous=norm[0, 0, j],
                height=norm[0, -1, j],
                height_se=errors[j],
                partial_be=ref[j],
                previous_rho=rho[0, 0, j],
                rho=rho[0, -1, j],
                gain_pct=change[0, j],
                gain_se=noise[j],
                displacement_sq=delta[0, j],
                optical=projected[0, -1, 2, j] / ground[0],
                stationary=projected[0, -1, 3, j] / ground[0],
            )
        )
    print(
        tag,
        band[-1]["gain_pct"],
        band[-1]["above_gain_pct"],
        band[-1]["above_rho"],
        flush=True,
    )
    return norm[0], above


def compare_peaks(rows: list[Row], first: str, second: str, eta: float) -> None:
    """Match mutual nearest maxima within one half-width across response seeds."""
    left = [r for r in rows if r["tag"] == first]
    right = [r for r in rows if r["tag"] == second]
    if not left or not right:
        return
    gap = np.abs(np.subtract.outer([a["ha"] for a in left], [b["ha"] for b in right]))
    for i, j in enumerate(gap.argmin(axis=1)):
        if gap[i, j] > eta + 1e-12 or gap[:, j].argmin() != i:
            continue
        a, b = left[i], right[j]
        difference = 200 * abs(a["height"] - b["height"]) / (a["height"] + b["height"])
        for peak, other in ((a, b), (b, a)):
            peak.update(
                other_seed_ha=other["ha"],
                separation_mha=1000 * gap[i, j],
                height_difference_pct=difference,
            )


def audit(folder: Path, out: Path) -> None:
    """Replay both stages and write tables including seed reproducibility."""
    write_grid(folder, out, "tail", METHODS, analyze)


def write_grid(
    folder: Path,
    out: Path,
    study: str,
    methods: tuple[str, ...],
    assemble: Callable[
        [str, Path, dict[str, list[Row]]], tuple[np.ndarray, np.ndarray]
    ],
) -> None:
    """Write study tables with comparisons across both independent response seeds."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    for tag in TAGS:
        y, above = assemble(tag, folder, tables)
        curves[tag] = y
        if tag.endswith("_repeat"):
            first = tag.removesuffix("_repeat")
            previous = curves[first]
            compare_peaks(tables["peaks"], first, tag, 0.003)
            for j, method in enumerate(methods):
                row: Row = dict(system=tag.split("_")[0], method=method)
                for label, mask in (("all", np.ones_like(above)), ("above", above)):
                    a, b = previous[j, mask], y[j, mask]
                    row[label + "_pct"] = (
                        200 * np.linalg.norm(a - b) / np.linalg.norm(a + b)
                    )
                    relative = 200 * np.abs(a - b) / (a + b)
                    row[label + "_point_rms_pct"] = np.sqrt(np.mean(relative**2))
                    row[label + "_point_p90_pct"] = np.percentile(relative, 90)
                tables["seeds"].append(row)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (out / f"{study}_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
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
