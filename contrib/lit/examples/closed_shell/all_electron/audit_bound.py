# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compare subthreshold full residuals, spectra, matched peaks and missed peaks."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit import DATA
from audit_channels import lih_curves
from audit_local import TAGS, means, se
from audit_match import peak_checks
from audit_modes import LIH_DIPOLE, LIH_GAP, distance
from audit_partition import be_lines, partial, peaks
from audit_scatter import Row
from audit_tail import compare_peaks
from balance_solve import statistics
from bound_response import METHODS, below, constrained
from tail_fields import Model


def poles(tag: str, tables: dict[str, list[Row]]) -> None:
    """Compare the earlier Hermitian model and isolate broadening effects."""
    with np.load(DATA / f"{tag}_match.npz") as d:
        energy = np.r_[d["pole_energy"], d["energy"]]
        dipole = np.r_[d["pole_dipole"], d["dipole"]]
        mask = energy < d["threshold"]
        x = d["z"].real
        x = x[x < d["threshold"]]
    np.testing.assert_((np.diff(energy) > 0).all())
    energy = energy[mask]
    f = 2 * energy * dipole[mask] ** 2
    be = tag.startswith("be")
    if be:
        ref, strength = be_lines()
    else:
        ref = np.array([LIH_GAP])
        strength = 2 * ref * LIH_DIPOLE**2
    for j, e in enumerate(energy):
        row: Row = dict(tag=tag, index=j + 1, ha=e, axial_f=f[j])
        if j < len(ref):
            row.update(
                reference_ha=ref[j],
                reference_f=strength[j],
                error_mha=1000 * (e - ref[j]),
                f_error_pct=100 * (f[j] / strength[j] - 1),
            )
        tables["lines"].append(row)
    if not be:
        return
    # Change only the width or the number of terms in the analytical pole sum.
    n = len(ref)
    for width in (0.003, 0.0015):
        z = x + 1j * width
        terms = (f / (2 * energy))[:, None] / abs(energy[:, None] - z) ** 2
        for name, y in (
            ("reference", partial(z)),
            ("first_eight", terms[:n].sum(0)),
            ("subthreshold", terms.sum(0)),
        ):
            for peak in peaks(tag, z, y):
                peak.update(eta=width, model=name)
                tables["resolution"].append(peak)


def replay(tag: str, source: Path) -> Model:
    """Return new measurements after independently reconstructing each bound fit."""
    with (
        np.load(source / f"{tag}_balance.npz") as fit,
        np.load(source / f"{tag}_balance_test.npz") as previous,
        np.load(source / f"{tag}_bound_test.npz") as held,
    ):
        for key in ("tag", "seed", "digests"):
            np.testing.assert_equal(held[key], previous[key])
        np.testing.assert_equal(held["tag"], tag)
        np.testing.assert_equal(held["methods"], METHODS)
        np.testing.assert_equal(fit["z"], previous["z"])
        np.testing.assert_equal(fit["seed"], held["seed"])
        np.testing.assert_equal(
            len(set(np.r_[held["digests"], fit["digests"], fit["selection_digests"]])),
            24,
        )
        model = below(dict(fit))
        np.testing.assert_equal(held["z"], model["z"])
        np.testing.assert_allclose(held["z"].imag, 0.003)
        np.testing.assert_allclose(held["mass"], previous["mass"], rtol=1e-8)
        np.testing.assert_allclose(
            held["history"][:, :, :2],
            previous["history"][:, :, [0, -1], :, : len(held["z"])],
            rtol=3e-6,
            atol=1e-6,
        )
        metrics = np.stack([statistics(model, u) for u in constrained(model)])
        np.testing.assert_allclose(held["metrics"], metrics, rtol=2e-6, atol=1e-7)
        return dict(held)


def summaries(
    tag: str,
    test: Model,
    tables: dict[str, list[Row]],
    *,
    report: tuple[str, ...] = ("parent", "balanced", "fixed49"),
) -> np.ndarray:
    """Return the projected curves and record checks on every bound frequency."""
    methods = tuple(test["methods"].tolist())
    cols = [methods.index(k) for k in report]
    z = test["z"]
    refs = (
        {"eight_lines": partial(z)}
        if tag.startswith("be")
        else {k: v for k, v in lih_curves(z.real).items() if k in ("t5", "q5")}
    )
    ground = means(test["mass"][:, 0, 1])
    for i, label in enumerate(("ordinary", "projected")):
        obs = means(test["history"][:, i])
        mass = means(test["mass"][:, i, 0])
        norm = obs[:, :, 0] / ground[:, None, None]
        rho = np.sqrt(obs[:, :, 1] / mass[:, None, None])
        np.testing.assert_((norm > 0).all() and (rho > 0).all())
        for j, name in enumerate(methods):
            y = norm[0, j]
            gains = 100 * (1 - (rho[:, j] / rho[:, 0]) ** 2)
            gap = distance(obs[0, j, 2], obs[0, j, 0])
            train = test["metrics"]
            row: Row = dict(
                tag=tag,
                projection=label,
                method=name,
                train_gain_pct=100 * (1 - train[j, 1] / train[0, 1]).mean(),
                gain_pct=gains[0].mean(),
                gain_se=se(gains.mean(1)),
                summed_gain_pct=100
                * (1 - (rho[0, j] ** 2).sum() / (rho[0, 0] ** 2).sum()),
                better=(gains[0] > 0).sum(),
                total=len(z),
                mean_rho=rho[0, j].mean(),
                curve_change_pct=distance(y, norm[0, 0]),
                largest_change_pct=100 * np.max(abs(y / norm[0, 0] - 1)),
                optical_gap_pct=gap,
                stationary_gap_pct=distance(obs[0, j, 3], obs[0, j, 0]),
                seconds=test["seconds"],
            )
            row.update({k + "_pct": distance(y, v) for k, v in refs.items()})
            tables["bands"].append(row)
            if i == 0 or name not in report:
                continue
            # Detect peaks before using any reference frequencies.
            candidates = peak_checks(tag, test, method=name)
            for peak in candidates:
                at = np.argmin(abs(z.real - peak["ha"]))
                peak.update(method=name, rho=rho[0, j, at], rho_se=se(rho[:, j, at]))
            tables["peaks"].extend(candidates)
            for key, curve in refs.items():
                targets = peaks(key, z, curve)
                compare_peaks(
                    targets + [p.copy() for p in candidates], key, tag, z.imag[0]
                )
                for p in targets:
                    record: Row = dict(
                        tag=tag,
                        method=name,
                        reference=key,
                        reference_ha=p["ha"],
                        reference_height=p["height"],
                        matched="other_seed_ha" in p,
                    )
                    if "other_seed_ha" in p:
                        ha = p["other_seed_ha"]
                        at = np.argmin(abs(z.real - ha))
                        record.update(
                            ha=ha,
                            delta_mha=1000 * (ha - p["ha"]),
                            height=y[at],
                            height_error_pct=100 * (y[at] / p["height"] - 1),
                        )
                    tables["references"].append(record)
    errors = se(norm[:, cols[-1]])
    for k, energy in enumerate(z.real):
        tables["spectra"].append(
            dict(
                tag=tag,
                ha=energy,
                **{name: norm[0, j, k] for name, j in zip(report, cols, strict=True)},
                **{report[-1] + "_se": errors[k]},
                **{
                    name + "_rho": rho[0, j, k]
                    for name, j in zip(report, cols, strict=True)
                },
                **{key: v[k] for key, v in refs.items()},
            )
        )
    return norm[0]


def compare_seeds(
    tag: str, test: Model, curves: dict[str, np.ndarray], tables: dict[str, list[Row]]
) -> None:
    """Match independently detected peaks and measure seed differences."""
    methods = test["methods"]
    if tag.endswith("_repeat"):
        first = tag.removesuffix("_repeat")
        for j, name in enumerate(methods):
            a, b = curves[first][j], curves[tag][j]
            relative = 200 * abs(a - b) / (a + b)
            matches = [p for p in tables["peaks"] if p["method"] == name]
            compare_peaks(matches, first, tag, test["z"].imag[0])
            tables["seeds"].append(
                dict(
                    system=first,
                    method=name,
                    difference_pct=200 * np.linalg.norm(a - b) / np.linalg.norm(a + b),
                    point_rms_pct=np.sqrt(np.mean(relative**2)),
                    point_p90_pct=np.percentile(relative, 90),
                )
            )


def write_tables(out: Path, prefix: str, tables: dict[str, list[Row]]) -> None:
    """Write one CSV per table with optional columns in first occurrence order."""
    out.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        with (out / f"{prefix}_{key}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)


def audit(source: Path, out: Path) -> None:
    """Write matched subthreshold spectra and conditional seed differences."""
    tables: dict[str, list[Row]] = defaultdict(list)
    curves = {}
    for tag in TAGS:
        test = replay(tag, source)
        curves[tag] = summaries(tag, test, tables)
        poles(tag, tables)
        compare_seeds(tag, test, curves, tables)
        print(tag, "checked", flush=True)
    write_tables(out, "bound", tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.out)
