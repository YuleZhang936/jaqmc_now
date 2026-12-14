# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay driven neural expansions, spectral feedback and independent full residuals."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from absorption import PAIRS
from atomic_lines import BE_STRENGTH, LEVELS
from audit import DATA
from audit_local import TAGS, means, se
from audit_match import peak_checks
from audit_modes import LIH_DIPOLE, LIH_GAP, distance
from audit_partition import band_errors, partial
from audit_scatter import Archive, Row, estimates
from drive_parent import compact
from drive_solve import METHODS, PENALTY, ROUNDS, WIDTH
from drive_validate import REGIONS, reconstruct
from jaqmc_contrib_lit.adaptive_defect import ReducedDefect
from match_solve import correction_system


def verify(tag: str, train: Archive, fit: Archive, test: Archive) -> list[Row]:
    """Return gains along both paths after checking the parent and data splits."""
    model, _, c = compact(tag)
    for data in (train, fit, test):
        for k in ("tag", "seed"):
            np.testing.assert_equal(data[k], model[k])
    for data in (fit, test):
        np.testing.assert_equal(data["z"], model["z"])
        np.testing.assert_equal(data["methods"], METHODS)
    np.testing.assert_equal(test["regions"], REGIONS)
    np.testing.assert_equal(fit["digests"], train["digests"])
    with (
        np.load(DATA / f"{tag}_complement_test.npz") as old,
        np.load(DATA / f"{tag}_scatter_test.npz") as prev,
    ):
        np.testing.assert_equal(old["digests"], fit["digests"])
        np.testing.assert_equal(
            len(
                set(
                    np.r_[
                        old["digests"],
                        prev["digests"],
                        model["digests"],
                        test["digests"],
                    ]
                )
            ),
            40,
        )
    coeff, poles, _ = reconstruct(tag, fit, c)
    for key, record in poles.items():
        np.testing.assert_allclose(test[key][0], record[0], atol=1e-9)
        np.testing.assert_allclose(test[key][1] ** 2, record[1] ** 2, atol=1e-9)
    np.testing.assert_(all(np.isfinite(a).all() for a in coeff))
    z = fit["z"]
    np.testing.assert_allclose(z.imag, 0.003)
    np.testing.assert_equal(train["indices"] % 2, 0)
    above = z.real >= fit["threshold"]
    rows = []
    for method, label in enumerate(("initial", "trained"), start=1):
        np.testing.assert_equal(fit[label + "_weights"], train[label])
        np.testing.assert_equal(fit[label + "_pivots"] % 2, 0)
        gram = fit[label + "_grams"]
        eye = np.eye(len(gram[0]))
        directions = eye[:, len(c) :]
        ref = np.pad(c, ((0, len(directions) - len(c)), (0, 0)))
        g, rhs = correction_system(gram, ref, directions, z)
        base = fit[label + "_metrics"][0, 1]
        problem = ReducedDefect(g, rhs, base)
        parent = means(test["history"][:, 1, 0, 1])
        earlier = test["intermediate"][:, 1, method - 1]
        last = test["history"][:, 1, method, 1]
        held = np.concatenate((earlier, last[:, None, :]), axis=1)
        for j in range(1, ROUNDS + 1):
            cols = np.r_[0 : j * WIDTH, ROUNDS * WIDTH]
            amp = problem.solve(z, np.arange(len(z)), cols, PENALTY)
            diff = (
                2 * rhs[cols]
                - (problem.normal(z, cols, 0) @ amp.T[..., None])[:, :, 0].T
            )
            gain = (amp.conj() * diff).sum(0).real / base
            held_sq = means(held[:, j - 1])
            np.testing.assert_((held_sq > 0).all())
            reduction = 100 * (1 - held_sq / parent)
            change = (
                100 * (means(held[:, j - 2]) - held_sq) / parent if j > 1 else reduction
            )
            rows.append(
                dict(
                    tag=tag,
                    network=label,
                    directions=len(cols),
                    gain_pct=100 * gain.mean(),
                    above_gain_pct=100 * gain[above].mean(),
                    test_gain_pct=reduction[0].mean(),
                    test_gain_se=se(reduction.mean(1)),
                    test_above_pct=reduction[0, above].mean(),
                    test_above_se=se(reduction[:, above].mean(1)),
                    step_pct=change[0].mean(),
                    step_se=se(change.mean(1)),
                    step_above_pct=change[0, above].mean(),
                    step_above_se=se(change[:, above].mean(1)),
                )
            )
        np.testing.assert_allclose(
            base * (1 - gain), fit[label + "_metrics"][1, 1], rtol=1e-6
        )
    return rows


def lines(tag: str, fit: Archive, test: Archive) -> list[Row]:
    """Return calculated poles, external comparisons and measured widths."""
    rows = []
    s, t, k, b = means(test["moments"]).transpose(1, 0, 2)
    energy = t / s
    width = np.sqrt(k / s - energy**2)
    for i, name in enumerate(("parent", *METHODS[3:])):
        e, d = (fit["energy"], fit["dipole"]) if not i else test[name][:, :2]
        for j in range(2):
            f = 2 * e[j] * d[j] ** 2
            idx = 2 * i + j
            row: Row = dict(
                tag=tag,
                method=name,
                line=j + 1,
                ha=e[j],
                axial_f=f,
                held_energy=energy[0, idx],
                held_energy_se=se(energy[:, idx]),
                width_mha=1000 * width[0, idx],
                width_se_mha=1000 * se(width[:, idx]),
                held_dipole=abs(b[0, idx])
                / np.sqrt(s[0, idx] * test["mass"][:, 0, 1].mean()),
            )
            if tag.startswith("be") or j == 0:
                ref, strength = (
                    (LEVELS["be"][j], BE_STRENGTH[j])
                    if tag.startswith("be")
                    else (LIH_GAP, 2 * LIH_GAP * LIH_DIPOLE**2)
                )
                row.update(
                    error_mha=1000 * (e[j] - ref), f_error_pct=100 * (f / strength - 1)
                )
            rows.append(row)
    return rows


def regional_errors(tag: str, test: Archive, above: np.ndarray) -> list[Row]:
    """Return the ordinary residual budget after checking each spatial partition."""
    first, second = test["low"]
    rows: list[Row] = []
    parts = test["splits"]
    raw = test["history"][:, 0, :, 1]
    np.testing.assert_allclose(
        parts.sum(1),
        np.stack(
            (
                raw[:, :, first],
                raw[:, :, second],
                raw[:, :, above].mean(2),
                raw.mean(2),
            ),
            axis=2,
        ),
        atol=1e-6,
        rtol=1e-6,
    )
    for i, band in enumerate(("first", "second", "above", "all")):
        p = parts[:, :, :, i].mean(0)
        for j, r in enumerate(REGIONS):
            rows.append(
                dict(
                    tag=tag,
                    band=band,
                    region=r,
                    original_pct=100 * p[j, 0] / p[:, 0].sum(),
                    final_pct=100 * p[j, -1] / p[:, -1].sum(),
                    gain_pct=100 * (1 - p[j, -1] / p[j, 0]),
                )
            )
    return rows


def analyze(
    tag: str, folder: Path, tables: dict[str, list[Row]], *, readout: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return spectra and record paired changes on all original shifts."""
    suffix = "_read" if readout else ""
    with (
        np.load(folder / f"{tag}_drive_train.npz") as a,
        np.load(folder / f"{tag}_drive.npz") as b,
        np.load(folder / f"{tag}_drive{suffix}_test.npz") as d,
    ):
        train, fit, test = dict(a), dict(b), dict(d)
    if readout:
        with (
            np.load(folder / f"{tag}_drive_read.npz") as refit,
            np.load(folder / f"{tag}_drive_test.npz") as original,
            np.load(DATA / f"{tag}_scatter_test.npz") as prior,
        ):
            np.testing.assert_equal(refit["readout_digests"], prior["digests"])
            np.testing.assert_equal(test["digests"], original["digests"])
            np.testing.assert_allclose(
                test["history"][:, :, 0],
                original["history"][:, :, 0],
                rtol=1e-6,
                atol=2e-6,
            )
            fit.update(dict(refit))
    tables["rounds"].extend(verify(tag, train, fit, test))
    tables["lines"].extend(lines(tag, fit, test))
    z = test["z"]
    x = z.real
    above = x >= fit["threshold"]
    first, second = test["low"]
    ground = means(test["mass"][:, 0, 1])
    checks, _ = estimates(tag, test, len(METHODS) - 1, above)
    tables["estimates"].extend(checks)
    tables["peaks"].extend(peak_checks(tag, test, method="coupled"))
    tables["regions"].extend(regional_errors(tag, test, above))
    for i, label in enumerate(("ordinary", "projected")):
        obs = means(test["history"][:, i])
        sq = obs[:, :, 1]
        norm = obs[:, :, 0] / ground[:, None, None]
        np.testing.assert_((sq > 0).all() and (norm > 0).all())
        rho = np.sqrt(sq / means(test["mass"][:, i, 0])[:, None, None])
        for j, method in enumerate(METHODS):
            y = norm[0, j]
            gain = 100 * (1 - sq[:, j] / sq[:, 0])
            cont = gain[:, above].mean(1)
            row: Row = dict(
                tag=tag,
                projection=label,
                method=method,
                gain_pct=gain[0].mean(),
                gain_se=se(gain.mean(1)),
                better=(gain[0] > 0).sum(),
                count=len(z),
                first_rho=rho[0, j, first],
                first_se=se(rho[:, j, first]),
                second_rho=rho[0, j, second],
                above_rho=rho[0, j, above].mean(),
                above_gain_pct=cont[0],
                above_se=se(cont),
                above_odd_pct=gain[0, above & (np.arange(len(z)) % 2 == 1)].mean(),
                above_better=(gain[0, above] > 0).sum(),
                above_count=above.sum(),
                curve_change_pct=distance(y, norm[0, 0]),
                above_change_pct=distance(y[above], norm[0, 0, above]),
                above_error_bound=np.sqrt(
                    sq[0, j, above].sum() / obs[0, j, 0, above].sum()
                )
                / z.imag[0],
            )
            if i:
                np.testing.assert_allclose(z[12:] - z[:-12], z.imag[0], atol=1e-12)
                cross = abs(means(test["closure"][:, j])) / np.sqrt(
                    obs[:, j, 0, :-12] * obs[:, j, 0, 12:]
                )
                rms = 100 * np.sqrt(np.mean(cross[:, above[:-12]] ** 2, axis=1))
                row.update(
                    above_cross_pct=rms[0],
                    above_cross_se=se(rms),
                    **band_errors(z, y, above, tag),
                )
            tables["bands"].append(row)
    if tag.startswith("be"):
        for i, (peak, dip) in enumerate(PAIRS[:2]):
            mask = (x >= (fit["threshold"] if not i else PAIRS[i - 1, 1])) & (x <= dip)
            for j in (0, -1):
                at = norm[0, j, mask].argmax()
                ha = x[mask][at]
                tables["markers"].append(
                    dict(
                        tag=tag,
                        method=METHODS[j],
                        absorption=peak,
                        maximum=ha,
                        delta_mha=1000 * (ha - peak),
                        height=norm[0, j, mask][at],
                    )
                )
        ref = partial(z)
    else:
        ref = np.full(len(x), np.nan)
    delta = 100 * (1 - sq[:, -1] / sq[:, 0])
    noise = se(norm[:, -1])
    for j, omega in enumerate(x):
        tables["spectra"].append(
            dict(
                tag=tag,
                ha=omega,
                previous=norm[0, 0, j],
                height=norm[0, -1, j],
                height_se=noise[j],
                partial_be=ref[j],
                previous_rho=rho[0, 0, j],
                rho=rho[0, -1, j],
                gain_pct=delta[0, j],
                optical=obs[0, -1, 2, j] / ground[0],
                stationary=obs[0, -1, 3, j] / ground[0],
            )
        )
    tables["cost"].append(
        dict(
            tag=tag,
            seed=fit["seed"],
            units=train["trained"].shape[1],
            start=train["history"][0],
            final=train["history"][-1],
            unique=len(np.unique(train["idx"])),
            raw=len(fit["trained_directions"]),
            rank=fit["trained_rank"],
            cache_s=fit["cache_s"],
            train_s=train["seconds"],
            grams_s=fit["initial_grams_s"],
            solve_s=fit["seconds"],
            test_cache_s=test["cache_s"],
            test_s=test["seconds"],
            readout_cache_s=fit.get("readout_cache_s"),
            readout_s=fit.get("readout_s"),
        )
    )
    print(
        tag,
        tables["bands"][-1]["gain_pct"],
        tables["bands"][-1]["above_gain_pct"],
        flush=True,
    )
    return norm[0], above


def audit(folder: Path, out: Path, *, readout: bool = False) -> None:
    """Replay both seeds and save all observable tables."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    for tag in TAGS:
        y, above = analyze(tag, folder, tables, readout=readout)
        curves[tag] = y
        if tag.endswith("_repeat"):
            prev = curves[tag.removesuffix("_repeat")]
            for j, name in enumerate(METHODS):
                row: Row = dict(system=tag.split("_")[0], method=name)
                for label, mask in (("all", np.ones_like(above)), ("above", above)):
                    a, b = prev[j, mask], y[j, mask]
                    row[label + "_pct"] = (
                        200 * np.linalg.norm(a - b) / np.linalg.norm(a + b)
                    )
                tables["seeds"].append(row)
    out.mkdir(exist_ok=True, parents=True)
    prefix = "drive_read" if readout else "drive"
    for name, rows in tables.items():
        with (out / f"{prefix}_{name}.csv").open("w", newline="") as f:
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
    parser.add_argument("--readout", action="store_true")
    args = parser.parse_args()
    audit(args.source, args.out, readout=args.readout)
