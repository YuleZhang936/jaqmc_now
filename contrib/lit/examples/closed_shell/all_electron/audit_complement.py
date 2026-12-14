# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Replay source corrections and compare total moments to in-band errors."""

import argparse
import csv
from pathlib import Path

import numpy as np
from audit import DATA
from audit_local import TAGS, means, se
from audit_scatter import Row
from source_complement import METHODS, responses


def compare(tag: str, folder: Path) -> tuple[Row, list[Row]]:
    """Return the source moments and changes from the common reference."""
    with (
        np.load(DATA / f"{tag}_match.npz") as model,
        np.load(DATA / f"{tag}_match_test.npz") as ref,
        np.load(folder / f"{tag}_complement.npz") as fit,
        np.load(folder / f"{tag}_complement_test.npz") as test,
    ):
        for key in ("tag", "seed", "z", "digests"):
            np.testing.assert_equal(test[key], ref[key])
        for data in (test, fit):
            np.testing.assert_equal(data["methods"], METHODS)
        np.testing.assert_equal(len(set(np.r_[test["digests"], fit["digests"]])), 24)
        for response in responses(dict(model), dict(fit)):
            np.testing.assert_(np.isfinite(response).all())
        history = np.concatenate((ref["history"][:, :, -1:], test["history"]), axis=2)
        closure = np.concatenate((ref["closure"][:, -1:], test["closure"]), axis=1)
        mass = ref["mass"]
        moments = test["moments"]
        np.testing.assert_allclose(moments[:, :, 2, 2], mass[:, :, 0])
        ground = means(mass[:, 0, 1])
        s = means(moments[:, 0]) / ground[:, None, None]
        energy = s[:, 0, 1] / s[:, 0, 0]
        width = np.sqrt(s[:, 1, 1] / s[:, 0, 0] - energy**2)
        strength = 2 * s[:, 0, 1]
        base = 2 * (
            model["pole_energy"] @ model["pole_dipole"] ** 2
            + model["energy"] @ model["dipole"] ** 2
        )
        extra = 2 * fit["mass"] * fit["energy"]
        z = test["z"]
        above = z.real >= model["threshold"]
        lag = int(ref["lag"])
        first = np.argmin(abs(z.real - model["pole_energy"][0]))
        source = dict(
            tag=tag,
            base_f=base,
            added_f=extra,
            pole_total=base + extra,
            fit_energy=float(fit["energy"]),
            fit_width=np.sqrt(fit["variance"]),
            test_energy=energy[0],
            test_energy_se=se(energy),
            test_width=width[0],
            test_width_se=se(width),
            test_f=strength[0],
            test_f_se=se(strength),
            fit_s=float(fit["seconds"]),
            test_s=float(test["seconds"]),
        )
    rows = []
    for i, projection in enumerate(("ordinary", "projected")):
        data = means(history[:, i])
        norm = data[:, :, 0]
        sq = data[:, :, 1]
        np.testing.assert_((norm > 0).all() and (sq > 0).all())
        rho = np.sqrt(sq / means(mass[:, i, 0])[:, None, None])
        gain = 100 * (1 - sq / sq[:, :1])
        for j, method in enumerate(METHODS):
            delta = norm[:, j] - norm[:, 0]
            all_gain = gain[:, j].mean(1)
            above_gain = gain[:, j, above].mean(1)
            change = (
                100
                * np.linalg.norm(delta[:, above], axis=1)
                / np.linalg.norm(norm[:, 0, above], axis=1)
            )
            row: Row = dict(
                tag=tag,
                projection=projection,
                method=method,
                gain_pct=all_gain[0],
                gain_se=se(all_gain),
                above_gain_pct=above_gain[0],
                above_gain_se=se(above_gain),
                above_improved=(gain[0, j, above] > 0).sum(),
                above_change_pct=change[0],
                above_max_ha=z.real[above][norm[0, j, above].argmax()],
                first_rho=rho[0, j, first],
                first_height=norm[0, j, first] / ground[0],
                max_change_pct=100 * np.max(abs(delta[0]) / norm[0, 0]),
            )
            if i:
                scale = np.sqrt(norm[:, j, :-lag] * norm[:, j, lag:])
                error = abs(means(closure[:, j])) / scale
                rms = 100 * np.sqrt(np.mean(error[:, above[:-lag]] ** 2, axis=1))
                row.update(above_cross_pct=rms[0], above_cross_se=se(rms))
            rows.append(row)
    return source, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sources = []
    bands = []
    for name in TAGS:
        record, comparisons = compare(name, args.source)
        sources.append(record)
        bands.extend(comparisons)
    for suffix, table in (("moments", sources), ("bands", bands)):
        with (args.out / f"complement_{suffix}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(
                file, fieldnames=list(table[-1]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(table)
